"""F41: offline comparison of OPEN's evader prediction network (Chen et al., RA-L 2025; github.com/thu-uav/
Multi-UAV-pursuit-evasion, commit c1041e8) with our estimators, on F34's recordings and F40's switch recordings.

EPN replica (``TP_net`` in their omni_drones/learning/mappo.py): 1-layer LSTM (64 hidden) over the last n = 10 frames
-> Linear(64, 3K) -> tanh = the evader's next K positions, normalised (x, y / half arena; z from [0, z_max] to
[-1, 1]). Frame = [raw step in episode, evader position, evader velocity, pursuer position] (world / env frame, raw,
as in their env). Adam 1e-4, MSE. Deviations: trained offline on recordings (they co-train online inside MAPPO);
history padded per episode with the episode's first frame (their deque is never cleared between episodes); training
uses the same 1.5M-sample cap as F34's MLP (user, 2026-12-04).

Scoring at the prediction time t, on a common mask (t + 11 in the same episode): evader position error 1, 5 and 10
steps ahead, and the error of the velocity change over H = 10 steps. Our estimators' positions come from constant-
acceleration extrapolation of their predicted mean acceleration; the EPN's velocity change from its positions.
"""

import json
import os

import torch

from common import OUT, _acquire_lock, log_progress, save_json
from estimator import HISTORY, _adapt_module, val_columns
import f34_estimator_v7 as f34
import f38_gru_estimator as f38
import f40_readout_rules as f40

ROOT = os.path.join(OUT, "F41_open_epn")
H, N_HIST, HALF_XY, Z_MAX = 10, 10, 2.0, 2.2
TRAIN, TEST = f34._traj("train"), f34._traj("test")
CAP = 1_500_000
EPOCHS, BATCH, LR, HIDDEN = 40, 4096, 1e-4, 64
VARIANTS = {"EPN_K5": (5, False), "EPN_K11": (11, False), "EPN_K11_norm": (11, True)}   # (K, normalised inputs)
EVAL_K = 11                                                  # common mask: t + 11 inside the episode
POS_STEPS = (1, 5, 10)


class EPN(torch.nn.Module):
    """OPEN's TP_net."""

    def __init__(self, input_dim, K, hidden=HIDDEN):
        super().__init__()
        self.K = K
        self.lstm = torch.nn.LSTM(input_dim, hidden, 1, batch_first=True)
        self.fc = torch.nn.Linear(hidden, 3 * K)

    def forward(self, x):
        out, _ = self.lstm(x)                 # zero initial state, as theirs
        return torch.tanh(self.fc(out[:, -1]))


def load(path, dev):
    """Frames [T1, M, 10], evader pos / vel [T1, M, 3], episode id, step in episode, episode start index."""
    d = torch.load(path)
    z, done = d["z"].float().to(dev), d["done"].to(dev)
    pp = d["own_pos"].float().to(dev)
    pe, ve = pp + z[..., :3], z[..., 3:6] + z[..., 6:9]
    T1, M, _ = z.shape
    ep = torch.zeros(T1, M, dtype=torch.long, device=dev)
    ep[1:] = torch.cumsum(done.long(), 0)
    start = torch.zeros(T1, M, dtype=torch.long, device=dev)
    t_idx = torch.arange(T1, device=dev)
    for k in range(1, T1):                    # start index of the episode each step belongs to
        start[k] = torch.where(ep[k] != ep[k - 1], t_idx[k], start[k - 1])
    tin = t_idx.unsqueeze(1) - start
    frames = torch.cat([tin.unsqueeze(-1).float(), pe, ve, pp], -1)
    return {"frames": frames, "pe": pe, "ve": ve, "ep": ep, "start": start, "tin": tin, "z": z, "done": done,
            "opponent": d["opponent"], "step_dt": d["step_dt"], "envs": d["envs"]}


def window(D, t, m):
    """[B, n, 10] history ending at t, padded with the episode's first frame (OPEN initialises with copies)."""
    xs = []
    for j in range(N_HIST - 1, -1, -1):
        src = t - j
        ok = (src >= 0) & (D["ep"][src.clamp(min=0), m] == D["ep"][t, m])
        src = torch.where(ok, src, D["start"][t, m])
        xs.append(D["frames"][src, m])
    return torch.stack(xs, 1)


def norm_pos(p):
    return torch.cat([p[..., :2] / HALF_XY, p[..., 2:] / Z_MAX * 2 - 1], -1)


def denorm_pos(p):
    return torch.cat([p[..., :2] * HALF_XY, (p[..., 2:] + 1) / 2 * Z_MAX], -1)


def valid_mask(D, K):
    T1 = D["ep"].shape[0]
    tgt = torch.arange(T1, device=D["ep"].device) + K
    return (tgt < T1).unsqueeze(1) & (D["ep"][tgt.clamp(max=T1 - 1)] == D["ep"])


def targets(D, t, m, K):
    return torch.stack([norm_pos(D["pe"][t + k, m]) for k in range(1, K + 1)], 1).flatten(1)


def train_epn(name, K, normalise, dev, D=None):
    path = os.path.join(ROOT, "models", f"{name}.pt")
    if os.path.isfile(path):
        return torch.load(path)
    torch.manual_seed(0)
    D = D or load(TRAIN, dev)
    M = D["ep"].shape[1]
    g = torch.Generator().manual_seed(0)
    val_cols = torch.randperm(M, generator=g)[: M // 5]             # = estimator.val_columns (F34's split)
    is_val = torch.zeros(M, dtype=torch.bool, device=dev)
    is_val[val_cols.to(dev)] = True
    t_all, m_all = valid_mask(D, K).nonzero(as_tuple=True)
    tr = (~is_val[m_all]).nonzero().squeeze(-1)
    tr = tr[torch.randperm(len(tr), generator=g).to(dev)[:CAP]]     # F34's cap: 1.5M windows from all train envs
    va = is_val[m_all].nonzero().squeeze(-1)[:200_000]
    flat = D["frames"].reshape(-1, D["frames"].shape[-1])
    mu, sd = (flat.mean(0), flat.std(0).clamp(min=1e-3)) if normalise else (torch.zeros_like(flat[0]),
                                                                          torch.ones_like(flat[0]))
    net = EPN(D["frames"].shape[-1], K).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    lossf = torch.nn.MSELoss()

    def loss_on(idx):
        t, m = t_all[idx], m_all[idx]
        return lossf(net((window(D, t, m) - mu) / sd), targets(D, t, m, K))

    log = []
    for e in range(EPOCHS):
        perm = tr[torch.randperm(len(tr), device=dev)]
        for b in range(0, len(perm), BATCH):
            loss = loss_on(perm[b:b + BATCH])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():                # chunked: one 200k-window LSTM call does not fit next to Isaac
            v = sum(loss_on(va[i:i + 20_000]).item() * len(va[i:i + 20_000]) for i in range(0, len(va), 20_000))
            log.append({"epoch": e, "val_mse": v / len(va)})
    model = {"state": net.state_dict(), "K": K, "normalise": normalise, "mu": mu.cpu(), "sd": sd.cpu(),
             "train_log": log, "n_train": len(tr)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model, path)
    log_progress(f"F41 {name}: {len(tr)} windows, val mse {log[0]['val_mse']:.5f} -> {log[-1]['val_mse']:.5f}")
    return model


@torch.no_grad()
def epn_predict(model, D, dev, chunk=20_000):
    """Predicted positions [T1, M, K, 3] (NaN where not computed)."""
    net = EPN(D["frames"].shape[-1], model["K"]).to(dev)
    net.load_state_dict(model["state"])
    mu, sd = model["mu"].to(dev), model["sd"].to(dev)
    T1, M = D["ep"].shape
    out = torch.full((T1, M, model["K"], 3), float("nan"), device=dev)
    t_all, m_all = valid_mask(D, EVAL_K).nonzero(as_tuple=True)
    for b in range(0, len(t_all), chunk):
        t, m = t_all[b:b + chunk], m_all[b:b + chunk]
        out[t, m] = denorm_pos(net((window(D, t, m) - mu) / sd).view(-1, model["K"], 3))
    return out


@torch.no_grad()
def adapter_predict(D, dev, **kw):
    """Our adapter's prediction of the velocity change over H, made at each step t (causal), [T1, M, 3]."""
    oa = _adapt_module()
    T1, M = D["ep"].shape
    ad = oa.OpponentAdapter(M, horizon=H, history=HISTORY, device=dev, **kw)
    out = torch.zeros(T1, M, 3, device=dev)
    for k in range(T1):
        if k > 0 and bool(D["done"][k - 1].any()):
            ad.reset(D["done"][k - 1].nonzero().squeeze(-1))
        out[k] = ad.step(D["z"][k])
    return out


def errors(D, pos_pred, dvel_pred, dt):
    """Per (t, m) errors on the common mask: position k steps ahead (m) and velocity change over H (m/s)."""
    T1, M = D["ep"].shape
    mask = valid_mask(D, EVAL_K)
    t = torch.arange(T1, device=mask.device).unsqueeze(1).expand(T1, M)
    e = {}
    for k in POS_STEPS:
        tk = (t + k).clamp(max=T1 - 1)
        true = D["pe"].gather(0, tk.unsqueeze(-1).expand(-1, -1, 3))
        e[f"pos_{k}"] = (pos_pred(k) - true).norm(dim=-1)
    th = (t + H).clamp(max=T1 - 1)
    dv_true = D["ve"].gather(0, th.unsqueeze(-1).expand(-1, -1, 3)) - D["ve"]
    if dvel_pred is not None:
        e["dvel"] = (dvel_pred - dv_true).norm(dim=-1)
    return e, mask


def predictors(D, dev, epns):
    """name -> (position(k) [T1, M, 3], velocity change over H [T1, M, 3] or None)."""
    dt = D["step_dt"]
    pe, ve = D["pe"], D["ve"]
    P = {"const_vel": (lambda k: pe + ve * k * dt, torch.zeros_like(ve))}
    for name, model in epns.items():
        pp = epn_predict(model, D, dev)
        dv = None
        if model["K"] >= H + 1:                # velocity at t + H from the predicted positions at t + H -/+ 1
            dv = (pp[:, :, H] - pp[:, :, H - 2]) / (2 * dt) - ve
        P[name] = (lambda k, pp=pp: pp[:, :, k - 1] if k <= pp.shape[2] else torch.full_like(pe, float("nan")), dv)
    with open(os.path.join(f40.ROOT, "tuned.json")) as f:
        bank = {k: v for k, v in json.load(f)["NF"]["bank"].items() if not k.startswith("_")}
    ours = {"NF_fixed": dict(kind="nf", model_path=f34.MODEL, freeze=True),
            "NF_RLS": dict(kind="nf", model_path=f34.MODEL, delta=0.01, forgetting=0.999),
            "GRU_cap_fixed": dict(kind="gru", model_path=f38.GRU_CAP, freeze=True),
            "GRU_cap_RLS": dict(kind="gru", model_path=f38.GRU_CAP, delta=0.01, forgetting=0.999),
            "NF_bank": dict(kind="nf", model_path=f40.BASES["NF"][1], update="bank", delta=0.01, **bank)}
    for name, kw in ours.items():
        dv = adapter_predict(D, dev, target="dvel", **kw)
        acc = dv / (H * dt)                    # predicted mean acceleration over the horizon
        P[name] = (lambda k, acc=acc: pe + ve * k * dt + 0.5 * acc * (k * dt) ** 2, dv)
    return P


def score(path, dev, epns, cols=None, switch=False):
    D = load(path, dev)
    if cols is not None:
        cols = cols.to(dev)
        D = {k: (v[:, cols] if torch.is_tensor(v) and v.dim() >= 2 else v) for k, v in D.items()}
        D["opponent"] = [D["opponent"][i] for i in cols.tolist()]
    P = predictors(D, dev, epns)
    f27 = torch.tensor(["F27" in o for o in D["opponent"]], device=dev)
    rel = D["tin"] - f40.switch_steps({"step_dt": D["step_dt"], "envs": D["envs"]}).to(dev).unsqueeze(0) if switch else None
    out = {}
    for name, (pos, dv) in P.items():
        e, mask = errors(D, pos, dv, D["step_dt"])
        r = {}
        for key, v in e.items():
            r[key] = float(v[mask].mean())
            if bool((mask & f27).any()) and not switch:
                r[f"{key}_F27"] = float(v[mask & f27].mean())
            if switch:
                for w, (a, b) in f40.WINDOWS.items():
                    mw = mask & (rel >= a) & (rel < b)
                    r[f"{key}_{w}"] = float(v[mw].mean()) if bool(mw.any()) else None
        out[name] = r
    return out


def run_f41(args):
    done = os.path.join(ROOT, "DONE")
    if os.path.isfile(done):
        return
    os.makedirs(ROOT, exist_ok=True)
    if not _acquire_lock(done + ".lock"):
        raise RuntimeError("F41 is running in another process")
    try:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        D = load(TRAIN, dev)
        epns = {name: train_epn(name, K, nrm, dev, D) for name, (K, nrm) in VARIANTS.items()}
        del D
        res = {"val": score(TRAIN, dev, epns, cols=val_columns(TRAIN)), "test": score(TEST, dev, epns)}
        for d in f40.DIRECTIONS:
            res[f"switch_{d}"] = score(f40._switch_traj(d), dev, epns, switch=True)
        save_json(os.path.join(ROOT, "results.json"), res)
        _summary(res, epns)
        open(done, "w").close()
        log_progress("F41 done (summary.md)")
    finally:
        os.remove(done + ".lock")


def _summary(res, epns):
    names = list(res["test"])
    cols = ["pos_1", "pos_5", "pos_10", "dvel", "pos_5_F27", "dvel_F27"]

    def f(x):
        return "—" if x is None else f"{x:.4f}"

    lines = ["# F41 OPEN evader prediction network vs our estimators (offline)", "",
             "Errors at the prediction time t on a common mask (t + 11 in the episode): evader position error k steps "
             "ahead (m) and velocity-change error over H = 10 steps (m/s). EPN = OPEN's TP_net replica trained on "
             "F34's recordings with F34's 1.5M-sample cap; ours = replayed OpponentAdapter, positions by constant-"
             "acceleration extrapolation.", ""]
    for part in ("val", "test"):
        lines += [f"## {part}", "", "| predictor | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for n in names:
            lines.append(f"| {n} | " + " | ".join(f(res[part][n].get(c)) for c in cols) + " |")
        lines.append("")
    for d in f40.DIRECTIONS:
        ws = list(f40.WINDOWS)
        lines += [f"## switch {d} (pos_5 / dvel by steps since the switch)", "",
                  "| predictor | " + " | ".join(ws) + " |", "|---" * (len(ws) + 1) + "|"]
        for n in names:
            r = res[f"switch_{d}"][n]
            lines.append(f"| {n} | " + " | ".join(f"{f(r.get(f'pos_5_{w}'))} / {f(r.get(f'dvel_{w}'))}" for w in ws) + " |")
        lines.append("")
    lines += ["EPN training (val MSE, normalised positions, first -> last of " + str(EPOCHS) + " epochs): " + "; ".join(
        f"{n} {m['train_log'][0]['val_mse']:.5f} -> {m['train_log'][-1]['val_mse']:.5f} ({m['n_train']} windows)"
        for n, m in epns.items())]
    with open(os.path.join(ROOT, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
