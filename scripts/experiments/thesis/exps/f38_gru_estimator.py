"""F38: offline comparison of a recurrent (GRU) estimator basis with F34's NF basis on F34's recordings, plus the F39 gate.

Models: NF (F34's, 1.5M-sample cap), NF_full (same recipe, no cap: data-amount control), GRU (recurrent basis).
Every error is measured by replaying through OpponentAdapter, the code that self-play training uses.
"""

import os
import time

import torch

from common import OUT, _acquire_lock, log_progress, save_json
from estimator import (DELTAS, HISTORY, LAMBDAS, _adapt_module, replay, summarise, train_basis, tune,
                       val_columns)
import f34_estimator_v7 as f34

ROOT = os.path.join(OUT, "F38_gru_estimator")
H = 10
TRAIN, TEST = f34._traj("train"), f34._traj("test")
NF_FULL = os.path.join(ROOT, "models", f"nf_dvel_H{H}_full.pt")
GRU = os.path.join(ROOT, "models", f"gru_dvel_H{H}.pt")
GRU_CAP = os.path.join(ROOT, "models", f"gru_dvel_H{H}_cap1.5M.pt")     # F38b: same data cap as F34's MLP
CAP_RLS = os.path.join(ROOT, "tuned_rls_cap.json")
CAP_DONE = os.path.join(ROOT, "DONE_cap")
CAP_SAMPLES = 1_500_000
STEP_MS = 4096 / 35_000 * 1000          # one vectorised 4096-env training step at ~35k fps per slot (3 slots, 12-02)
GATE_ACC, GATE_COST = 0.9, 0.15


def _targets(z, done, H, target):
    """Per-step episode id, regression target sig[t+H] - sig[t] and its validity (same rules as estimator.windows)."""
    T1 = z.shape[0]
    ep = torch.zeros(T1, z.shape[1], dtype=torch.long, device=z.device)
    ep[1:] = torch.cumsum(done.long(), 0)
    tgt = torch.arange(T1, device=z.device) + H
    valid = (tgt < T1).unsqueeze(1) & (ep[tgt.clamp(max=T1 - 1)] == ep)
    sig = _adapt_module().target_signal(z, target)
    return ep, sig[tgt.clamp(max=T1 - 1)] - sig, valid


def _split(data, M, seed):
    opp_names = sorted(set(data["opponent"]))
    opp_of_col = torch.tensor([opp_names.index(o) for o in data["opponent"]])
    g = torch.Generator().manual_seed(seed)
    val_cols = torch.randperm(M, generator=g)[: M // 5]          # = estimator.val_columns / train_basis
    is_val = torch.zeros(M, dtype=torch.bool)
    is_val[val_cols] = True
    return opp_names, opp_of_col, is_val, g


def lazy_windows(zn, ep, t, m, K):
    """History windows of (t, m) pairs gathered on the fly: same values as estimator.windows (oldest ... newest)."""
    xs = []
    for j in range(K - 1, -1, -1):
        tt = t - j
        ok = (tt >= 0) & (ep[tt.clamp(min=0), m] == ep[t, m])
        xs.append(torch.where(ok.unsqueeze(-1), zn[tt.clamp(min=0), m], torch.zeros_like(zn[t, m])))
    return torch.stack(xs, 1).flatten(1)


def train_nf_full(traj_path, H, out_path, d=32, hidden=128, epochs=8, seed=0, target="dvel", batch=4096):
    """train_basis without the sample cap; windows are gathered per batch on the GPU (the full window tensor would
    not fit in RAM next to three Isaac jobs)."""
    if os.path.isfile(out_path):
        return torch.load(out_path)
    oa = _adapt_module()
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(traj_path)
    z, done = data["z"].float(), data["done"]
    flat = z.reshape(-1, 9)
    z_mean, z_std = flat.mean(0), flat.std(0).clamp(min=1e-3)
    opp_names, opp_of_col, is_val, g = _split(data, z.shape[1], seed)
    z, done = z.to(dev), done.to(dev)
    zn = (z - z_mean.to(dev)) / z_std.to(dev)
    ep, Y, valid = _targets(z, done, H, target)
    t_idx, m_idx = valid.nonzero(as_tuple=True)                  # row-major, like X[valid] in windows()
    val_pair = is_val.to(dev)[m_idx]
    tr = (~val_pair).nonzero().squeeze(-1)
    va = val_pair.nonzero().squeeze(-1)[:200_000]
    heads_of = opp_of_col.to(dev)
    phi = oa.BasisNet(HISTORY * 9, d, hidden).to(dev)
    heads = torch.nn.Parameter(torch.zeros(len(opp_names), 3, d + 1, device=dev))
    shared = torch.nn.Parameter(torch.zeros(3, d + 1, device=dev))
    opt = torch.optim.Adam(list(phi.parameters()) + [heads, shared], lr=1e-3)

    def loss_on(idx):
        t, m = t_idx[idx], m_idx[idx]
        f = phi(lazy_windows(zn, ep, t, m, HISTORY))
        f = torch.cat([f, torch.ones_like(f[:, :1])], -1)
        y = Y[t, m]
        y_task = torch.einsum("nij,nj->ni", heads[heads_of[m]], f)
        return ((y_task - y) ** 2).sum(-1).mean(), ((f @ shared.T - y) ** 2).sum(-1).mean()

    log = []
    for e in range(epochs):
        perm = tr[torch.randperm(len(tr), device=dev)]
        for b in range(0, len(perm), batch):
            lt, ls = loss_on(perm[b:b + batch])
            opt.zero_grad()
            (lt + ls).backward()
            opt.step()
        with torch.no_grad():
            vt, vs = loss_on(va)
        log.append({"epoch": e, "val_task_mse": vt.item(), "val_shared_mse": vs.item()})
    model = {"phi": {k: v.cpu() for k, v in phi.state_dict().items()}, "theta0": shared.detach().cpu(),
             "z_mean": z_mean, "z_std": z_std, "in_dim": HISTORY * 9, "d": d, "hidden": hidden, "horizon": H,
             "history": HISTORY, "train_log": log, "opponents": opp_names, "target": target, "n_train": len(tr)}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model, out_path)
    return model


def _gru_features(phi, zn, ep, h=None):
    """Run the GRU basis over zn [T, B, 9], resetting the state where a new episode starts; returns f [T, B, d+1]."""
    T, B, _ = zn.shape
    if h is None:
        h = torch.zeros(B, phi.cell.hidden_size, device=zn.device)
    fs = []
    for k in range(T):
        if k > 0:
            h = torch.where((ep[k] != ep[k - 1]).unsqueeze(-1), torch.zeros_like(h), h)
        f, h = phi(zn[k], h)
        fs.append(f)
    f = torch.stack(fs)
    return torch.cat([f, torch.ones_like(f[..., :1])], -1), h


def train_gru(traj_path, H, out_path, d=32, hidden=128, epochs=12, chunk=100, env_batch=256, seed=0,
              target="dvel", max_samples=None):
    """max_samples: train on a random subset of whole training envs holding about that many valid targets (a recurrent
    model needs whole sequences, so the cap is applied to envs rather than to individual windows)."""
    if os.path.isfile(out_path):
        return torch.load(out_path)
    oa = _adapt_module()
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(traj_path)
    z, done = data["z"].float(), data["done"]
    flat = z.reshape(-1, 9)
    z_mean, z_std = flat.mean(0), flat.std(0).clamp(min=1e-3)
    T1, M, _ = z.shape
    opp_names, opp_of_col, is_val, g = _split(data, M, seed)
    z, done = z.to(dev), done.to(dev)
    zn = (z - z_mean.to(dev)) / z_std.to(dev)
    ep, Y, valid = _targets(z, done, H, target)
    tr_cols = (~is_val).nonzero().squeeze(-1).to(dev)
    va_cols = is_val.nonzero().squeeze(-1).to(dev)
    if max_samples is not None:
        tr_cols = tr_cols[torch.randperm(len(tr_cols), generator=g).to(dev)]
        n_valid = valid[:, tr_cols].sum(0).cumsum(0)
        tr_cols = tr_cols[: int((n_valid < max_samples).sum()) + 1]
    n_train = int(valid[:, tr_cols].sum())
    heads_of = opp_of_col.to(dev)
    phi = oa.GRUBasis(d, hidden).to(dev)
    heads = torch.nn.Parameter(torch.zeros(len(opp_names), 3, d + 1, device=dev))
    shared = torch.nn.Parameter(torch.zeros(3, d + 1, device=dev))
    params = list(phi.parameters()) + [heads, shared]
    opt = torch.optim.Adam(params, lr=1e-3)

    def losses(f, cols, ts):
        y, ok = Y[ts][:, cols], valid[ts][:, cols]
        y_task = torch.einsum("bij,tbj->tbi", heads[heads_of[cols]], f)
        y_sh = f @ shared.T
        n = ok.sum().clamp(min=1)
        return (((y_task - y) ** 2).sum(-1) * ok).sum() / n, (((y_sh - y) ** 2).sum(-1) * ok).sum() / n

    log = []
    for e in range(epochs):
        t0 = time.time()
        perm = tr_cols[torch.randperm(len(tr_cols), device=dev)]
        for b in range(0, len(perm), env_batch):
            cols = perm[b:b + env_batch]
            h = None
            for c in range(0, T1, chunk):
                ts = torch.arange(c, min(c + chunk, T1), device=dev)
                epc = ep[ts][:, cols]
                if h is not None:                                  # chunk boundary inside an episode keeps h
                    h = torch.where((epc[0] != ep[c - 1, cols]).unsqueeze(-1), torch.zeros_like(h), h)
                f, h = _gru_features(phi, zn[ts][:, cols], epc, h)
                lt, ls = losses(f, cols, ts)
                opt.zero_grad()
                (lt + ls).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                h = h.detach()
        with torch.no_grad():
            f, _ = _gru_features(phi, zn[:, va_cols], ep[:, va_cols])
            vt, vs = losses(f, va_cols, torch.arange(T1, device=dev))
        log.append({"epoch": e, "val_task_mse": vt.item(), "val_shared_mse": vs.item(), "sec": time.time() - t0})
        log_progress(f"F38 GRU epoch {e}: val shared mse {vs.item():.5f} ({time.time() - t0:.0f} s)")
    model = {"kind": "gru", "phi": {k: v.cpu() for k, v in phi.state_dict().items()}, "theta0": shared.detach().cpu(),
             "z_mean": z_mean, "z_std": z_std, "d": d, "hidden": hidden, "horizon": H, "history": HISTORY,
             "train_log": log, "opponents": opp_names, "target": target, "chunk": chunk, "env_batch": env_batch,
             "n_train": n_train, "n_train_envs": len(tr_cols), "heads": heads.detach().cpu()}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(model, out_path)
    return model


def _f27(s):
    v = [e for o, e in s["by_opponent"].items() if "F27" in o]
    return sum(v) / len(v) if v else None


@torch.no_grad()
def step_cost(n=4096, steps=300, warm=50):
    """ms per adapter step at n envs (CUDA), for nf / gru, readout fixed and RLS."""
    oa = _adapt_module()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = torch.randn(steps + warm, n, 9, device=dev)
    out = {}
    for kind, path in (("nf", f34.MODEL), ("gru", GRU)):
        for freeze in (True, False):
            ad = oa.OpponentAdapter(n, kind=kind, history=HISTORY, horizon=H, model_path=path, target="dvel",
                                    freeze=freeze, delta=0.01, forgetting=0.999, device=dev)
            for k in range(steps + warm):
                if k == warm:
                    torch.cuda.synchronize()
                    t0 = time.time()
                ad.step(z[k])
            torch.cuda.synchronize()
            out[f"{kind}_{'fixed' if freeze else 'rls'}"] = (time.time() - t0) / steps * 1000
    return out


def gate(res, cost, gru_variant):
    ref = min(("NF_RLS", "NF_full_RLS"), key=lambda n: res[f"test/{n}"]["mean"])
    e_ref, f27_ref = res[f"test/{ref}"]["mean"], _f27(res[f"test/{ref}"])
    g = res[f"test/{gru_variant}"]
    e_g, f27_g = g["mean"], _f27(g)
    acc = e_g <= GATE_ACC * e_ref or (f27_g <= GATE_ACC * f27_ref and e_g <= e_ref)
    mode = "rls" if gru_variant.endswith("RLS") else "fixed"
    slowdown = 2 * (cost[f"gru_{mode}"] - cost[f"nf_{mode}"]) / STEP_MS
    return {"gru_variant": gru_variant, "reference": ref, "E_ref": e_ref, "F27_ref": f27_ref, "E_gru": e_g,
            "F27_gru": f27_g, "E_ratio": e_g / e_ref, "F27_ratio": f27_g / f27_ref, "accuracy_pass": bool(acc),
            "slowdown_est": slowdown, "cost_pass": bool(slowdown <= GATE_COST),
            "pass": bool(acc and slowdown <= GATE_COST)}


def fit():
    os.makedirs(ROOT, exist_ok=True)
    nf_kw = dict(kind="nf", model_path=f34.MODEL, target="dvel")
    full_kw = dict(kind="nf", model_path=NF_FULL, target="dvel")
    gru_kw = dict(kind="gru", model_path=GRU, target="dvel")
    m = train_nf_full(TRAIN, H, NF_FULL)
    log_progress(f"F38 NF_full ({m['n_train']} samples): val shared mse {m['train_log'][-1]['val_shared_mse']:.5f}")
    m = train_gru(TRAIN, H, GRU)
    log_progress(f"F38 GRU: val shared mse {m['train_log'][-1]['val_shared_mse']:.5f}")
    cols = val_columns(TRAIN)
    tuned, res = {}, {}
    for name, kw in (("NF", nf_kw), ("NF_full", full_kw), ("GRU", gru_kw)):
        best, grid = tune(TRAIN, H, kw)
        tuned[name] = {"best": best, "grid": grid}
        for part, path, c in (("val", TRAIN, cols), ("test", TEST, None)):
            res[f"{part}/{name}_fixed"] = summarise(*replay(path, H, cols=c, **kw, freeze=True))
            res[f"{part}/{name}_RLS"] = summarise(*replay(path, H, cols=c, **kw, **best))
    save_json(os.path.join(ROOT, "tuned_rls.json"), {"H": H, "models": tuned,
                                                     "grid_axes": {"delta": DELTAS, "forgetting": LAMBDAS}})
    save_json(os.path.join(ROOT, "pred_err.json"), res)
    gru_variant = min(("GRU_fixed", "GRU_RLS"), key=lambda n: res[f"val/{n}"]["mean"])   # chosen on val
    cost = step_cost()
    gt = gate(res, cost, gru_variant)
    gt["step_ms"] = cost
    save_json(os.path.join(ROOT, "gate.json"), gt)
    names = ["NF_fixed", "NF_RLS", "NF_full_fixed", "NF_full_RLS", "GRU_fixed", "GRU_RLS"]
    lines = ["# F38 GRU estimator vs NF (offline)", "",
             f"Mean error |y - y_hat| (m/s) of the evader's velocity change over H = {H} steps, replayed through "
             "OpponentAdapter. val = F34's 20 % held-out seed-0/100 envs; test = seed-200 policies + F27 final "
             "evaders; F27 = test, mean of the three F27 evaders.", "",
             "| set | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for part in ("val", "test"):
        lines.append(f"| {part} | " + " | ".join(f"{res[f'{part}/{n}']['mean']:.4f}" for n in names) + " |")
    lines.append("| F27 | " + " | ".join(f"{_f27(res[f'test/{n}']):.4f}" for n in names) + " |")
    lines += ["", "Tuned RLS (val grid): " + ", ".join(f"{n} {t['best']}" for n, t in tuned.items()), "",
              "Step cost at 4096 envs (ms): " + ", ".join(f"{k} {v:.2f}" for k, v in cost.items()), "",
              f"**F39 gate: {'PASS' if gt['pass'] else 'FAIL'}.** GRU variant (val) {gru_variant}; reference "
              f"{gt['reference']}: test {gt['E_gru']:.4f} vs {gt['E_ref']:.4f} (ratio {gt['E_ratio']:.3f}), F27 "
              f"{gt['F27_gru']:.4f} vs {gt['F27_ref']:.4f} (ratio {gt['F27_ratio']:.3f}); accuracy "
              f"{'pass' if gt['accuracy_pass'] else 'fail'}; estimated slowdown {100 * gt['slowdown_est']:.1f} % "
              f"({'pass' if gt['cost_pass'] else 'fail'})."]
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return gt


def run_f38(args):
    done = os.path.join(ROOT, "DONE")
    if os.path.isfile(done):
        return
    if not os.path.isfile(os.path.join(f34.ROOT, "DONE")):
        raise RuntimeError("F38 needs F34's recordings (F34_estimator_v7/DONE missing)")
    os.makedirs(ROOT, exist_ok=True)
    if not _acquire_lock(done + ".lock"):
        raise RuntimeError("F38 is running in another process")
    try:
        gt = fit()
        open(done, "w").close()
        log_progress(f"F38 done: F39 gate {'PASS' if gt['pass'] else 'FAIL'} ({gt['gru_variant']}, test ratio "
                     f"{gt['E_ratio']:.3f}, F27 ratio {gt['F27_ratio']:.3f}, slowdown {100 * gt['slowdown_est']:.1f} %)")
    finally:
        os.remove(done + ".lock")


def run_f38b(args):
    """F38b (user, 2026-12-03 14:30): the GRU trained under F34's 1.5M-sample cap, so that F39 (V3) vs F35 (V1) compares
    the network type at equal data. Same recipe as F38's GRU otherwise; RLS tuned on F34's val grid; scored like F38."""
    if os.path.isfile(CAP_DONE):
        return
    if not _acquire_lock(CAP_DONE + ".lock"):
        raise RuntimeError("F38b is running in another process")
    try:
        m = train_gru(TRAIN, H, GRU_CAP, max_samples=CAP_SAMPLES)
        log_progress(f"F38b capped GRU ({m['n_train']} samples, {m['n_train_envs']} envs): val shared mse "
                     f"{m['train_log'][-1]['val_shared_mse']:.5f}")
        kw = dict(kind="gru", model_path=GRU_CAP, target="dvel")
        best, grid = tune(TRAIN, H, kw)
        save_json(CAP_RLS, {"H": H, "best": best, "grid": grid, "grid_axes": {"delta": DELTAS, "forgetting": LAMBDAS}})
        cols = val_columns(TRAIN)
        res = {}
        for part, path, c in (("val", TRAIN, cols), ("test", TEST, None)):
            res[f"{part}/GRU_cap_fixed"] = summarise(*replay(path, H, cols=c, **kw, freeze=True))
            res[f"{part}/GRU_cap_RLS"] = summarise(*replay(path, H, cols=c, **kw, **best))
        save_json(os.path.join(ROOT, "pred_err_cap.json"), res)
        names = ["GRU_cap_fixed", "GRU_cap_RLS"]
        lines = ["", "## F38b: GRU under F34's 1.5M-sample cap (user, 14:30)", "",
                 f"{m['n_train']} training samples from {m['n_train_envs']} whole envs (F34's MLP: 1.5M windows drawn "
                 "from all training envs). Tuned RLS " + str(best) + ".", "",
                 "| set | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for part in ("val", "test"):
            lines.append(f"| {part} | " + " | ".join(f"{res[f'{part}/{n}']['mean']:.4f}" for n in names) + " |")
        lines.append("| F27 | " + " | ".join(f"{_f27(res[f'test/{n}']):.4f}" for n in names) + " |")
        with open(os.path.join(ROOT, "summary.md"), "a") as f:
            f.write("\n".join(lines) + "\n")
        open(CAP_DONE, "w").close()
        log_progress(f"F38b done: test fixed {res['test/GRU_cap_fixed']['mean']:.4f}, RLS {res['test/GRU_cap_RLS']['mean']:.4f}")
    finally:
        os.remove(CAP_DONE + ".lock")
