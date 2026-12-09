"""Offline tools for the learned acceleration estimator (NF basis + RLS readout; omni_drones/utils/opponent_adapt.py).

Copied unchanged from the archived A1a / A2a / F5 drivers (exps/archive/a_adapt.py, a2_nfacc.py, f5_acc_sp.py) so the
active tree does not import archived code. Trajectories are run_stage recordings (`eval_traj_out`).
"""

import importlib.util
import os

import torch

from common import REPO

HISTORY = 10
STEP_DT = 0.02
DELTAS = [0.01, 0.1, 1.0, 10.0]
LAMBDAS = [0.98, 0.995, 0.999]


def _adapt_module():
    spec = importlib.util.spec_from_file_location("opponent_adapt", os.path.join(REPO, "omni_drones/utils/opponent_adapt.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def merge_traj(paths, out):
    """Concatenate recorded trajectories along the env axis, truncated to the shortest recording."""
    ds = [torch.load(p) for p in paths]
    T1 = min(d["z"].shape[0] for d in ds)
    torch.save({"z": torch.cat([d["z"][:T1] for d in ds], 1), "own_pos": torch.cat([d["own_pos"][:T1] for d in ds], 1),
                "done": torch.cat([d["done"][:T1 - 1] for d in ds], 1), "envs": torch.cat([d["envs"] for d in ds]),
                "opponent": [o for d in ds for o in d["opponent"]], "step_dt": ds[0]["step_dt"],
                "lengths": [d["z"].shape[0] for d in ds]}, out)
    return out


def windows(z, done, H, K, z_mean, z_std, target="disp"):
    """z [T1, M, 9] (float), done [T, M] -> X [n, K*9] (normalised history, zero-padded), Y [n, 3], col [n]."""
    T1, M, _ = z.shape
    ep = torch.zeros(T1, M, dtype=torch.long)
    ep[1:] = torch.cumsum(done.long(), 0)
    zn = (z - z_mean) / z_std
    Xs = []
    for j in range(K - 1, -1, -1):           # oldest ... newest
        idx = torch.arange(T1) - j
        ok = (idx >= 0).unsqueeze(1) & (ep[idx.clamp(min=0)] == ep)
        Xs.append(torch.where(ok.unsqueeze(-1), zn[idx.clamp(min=0)], torch.zeros_like(zn)))
    X = torch.stack(Xs, dim=2)               # [T1, M, K, 9]
    tgt = torch.arange(T1) + H
    valid = (tgt < T1).unsqueeze(1) & (ep[tgt.clamp(max=T1 - 1)] == ep)
    oa = _adapt_module()
    sig = oa.target_signal(z, target)
    Y = sig[tgt.clamp(max=T1 - 1)] - sig
    col = torch.arange(M).expand(T1, M)
    return X[valid].flatten(1), Y[valid], col[valid]


def train_basis(traj_path, H, out_path, d=32, hidden=128, epochs=8, max_samples=1_500_000, seed=0, target="disp"):
    if os.path.isfile(out_path):
        return torch.load(out_path)
    oa = _adapt_module()
    torch.manual_seed(seed)
    data = torch.load(traj_path)
    z, done = data["z"].float(), data["done"]
    flat = z.reshape(-1, 9)
    z_mean, z_std = flat.mean(0), flat.std(0).clamp(min=1e-3)
    X, Y, col = windows(z, done, H, HISTORY, z_mean, z_std, target)
    opp_names = sorted(set(data["opponent"]))
    opp_of_col = torch.tensor([opp_names.index(o) for o in data["opponent"]])
    head_idx = opp_of_col[col]
    # Hold out 20 % of envs (columns) for validation.
    g = torch.Generator().manual_seed(seed)
    val_cols = torch.randperm(z.shape[1], generator=g)[: z.shape[1] // 5]
    is_val = torch.isin(col, val_cols)
    tr = (~is_val).nonzero().squeeze(-1)
    if len(tr) > max_samples:
        tr = tr[torch.randperm(len(tr), generator=g)[:max_samples]]
    va = is_val.nonzero().squeeze(-1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    phi = oa.BasisNet(X.shape[1], d, hidden).to(dev)
    heads = torch.nn.Parameter(torch.zeros(len(opp_names), 3, d + 1, device=dev))
    shared = torch.nn.Parameter(torch.zeros(3, d + 1, device=dev))
    opt = torch.optim.Adam(list(phi.parameters()) + [heads, shared], lr=1e-3)
    Xd, Yd, Hd = X.to(dev), Y.to(dev), head_idx.to(dev)

    def loss_on(idx):
        f = phi(Xd[idx])
        f = torch.cat([f, torch.ones_like(f[:, :1])], -1)
        y_task = torch.einsum("nij,nj->ni", heads[Hd[idx]], f)
        y_sh = f @ shared.T
        return ((y_task - Yd[idx]) ** 2).sum(-1).mean(), ((y_sh - Yd[idx]) ** 2).sum(-1).mean()

    log = []
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr))]
        for b in range(0, len(perm), 4096):
            lt, ls = loss_on(perm[b:b + 4096].to(dev))
            opt.zero_grad()
            (lt + ls).backward()
            opt.step()
        with torch.no_grad():
            vt, vs = loss_on(va[:200_000].to(dev))
        log.append({"epoch": ep, "val_task_mse": vt.item(), "val_shared_mse": vs.item()})
    model = {"phi": {k: v.cpu() for k, v in phi.state_dict().items()}, "theta0": shared.detach().cpu(),
             "z_mean": z_mean, "z_std": z_std, "in_dim": X.shape[1], "d": d, "hidden": hidden,
             "horizon": H, "history": HISTORY, "train_log": log, "opponents": opp_names, "target": target,
             "heads": heads.detach().cpu()}                     # per-evader heads (F40 multiple-model readout)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model, out_path)
    return model


def val_columns(traj_path, seed=0):
    """The 20 % of recorded envs held out from basis training (same draw as train_basis)."""
    M = torch.load(traj_path)["z"].shape[1]
    return torch.randperm(M, generator=torch.Generator().manual_seed(seed))[: M // 5]


@torch.no_grad()
def replay(traj_path, H, cols=None, **kw):
    """Run OpponentAdapter over recorded trajectories. Returns per-step err [T1, M], valid, t-in-episode, episode idx."""
    oa = _adapt_module()
    data = torch.load(traj_path)
    z, done = data["z"].float(), data["done"]
    if cols is not None:
        z, done = z[:, cols], done[:, cols]
        data = {**data, "opponent": [data["opponent"][i] for i in cols.tolist()]}
    T1, M, _ = z.shape
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ad = oa.OpponentAdapter(M, horizon=H, history=HISTORY, device=dev, **kw)
    err = torch.zeros(T1, M)
    valid = torch.zeros(T1, M, dtype=torch.bool)
    tin = torch.zeros(T1, M, dtype=torch.long)
    epi = torch.zeros(T1, M, dtype=torch.long)
    for k in range(T1):
        if k > 0 and bool(done[k - 1].any()):
            ad.reset(done[k - 1].nonzero().squeeze(-1).to(dev))
        tin[k] = ad.t.cpu()
        ad.step(z[k].to(dev))
        err[k], valid[k] = ad.err.cpu(), ad.err_valid.cpu()
    epi[1:] = torch.cumsum(done.long(), 0)
    return err, valid, tin, epi, data["opponent"]


def summarise(err, valid, tin, epi, opponents):
    out = {"mean": float(err[valid].mean()), "n": int(valid.sum())}
    bins = [(0, 25), (25, 50), (50, 100), (100, 10_000)]
    out["by_time_in_episode"] = {f"{a}-{b}": float(err[valid & (tin >= a) & (tin < b)].mean())
                                 for a, b in bins if bool((valid & (tin >= a) & (tin < b)).any())}
    out["by_episode_index"] = {str(i): float(err[valid & (epi == i)].mean()) for i in range(0, 12)
                               if bool((valid & (epi == i)).any())}
    per_opp = {}
    for j, o in enumerate(opponents):
        per_opp.setdefault(o, []).append(j)
    out["by_opponent"] = {o: float(err[:, cols][valid[:, cols]].mean()) for o, cols in per_opp.items()
                          if bool(valid[:, cols].any())}
    return out


def tune(train_path, H, base_kw):
    """Grid over (delta, forgetting) on the validation envs of the training trajectories (reset each episode)."""
    cols = val_columns(train_path)
    grid = {}
    for d in DELTAS:
        for lam in LAMBDAS:
            err, valid, *_ = replay(train_path, H, cols=cols, delta=d, forgetting=lam, **base_kw)
            grid[f"{d}/{lam}"] = float(err[valid].mean())
    best = min(grid, key=grid.get)
    d, lam = best.split("/")
    return {"delta": float(d), "forgetting": float(lam)}, grid


def baseline_errors(traj_path, H, cols=None):
    """Errors of the zero (constant-velocity) and finite-difference-persistence predictions of dvel over H."""
    oa = _adapt_module()
    data = torch.load(traj_path)
    z, done = data["z"].float(), data["done"]
    if cols is not None:
        z, done = z[:, cols], done[:, cols]
    T1 = z.shape[0]
    ep = torch.zeros(T1, z.shape[1], dtype=torch.long)
    ep[1:] = torch.cumsum(done.long(), 0)
    v = oa.target_signal(z, "dvel")
    t = torch.arange(T1)
    src, prev = t - H, t - H - 1                     # prediction made at src, using the step before it
    ok = (prev >= 0).unsqueeze(1) & (ep[src.clamp(min=0)] == ep) & (ep[prev.clamp(min=0)] == ep)
    y = v - v[src.clamp(min=0)]
    fd = (v[src.clamp(min=0)] - v[prev.clamp(min=0)]) * H
    return {"zero": (y.norm(dim=-1), ok), "FD_persistence": ((y - fd).norm(dim=-1), ok)}
