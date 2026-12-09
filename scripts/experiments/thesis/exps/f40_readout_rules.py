"""F40: offline comparison of readout adaptation rules on the learned basis (user, 2026-12-03).

Rules (OpponentAdapter ``update``): fixed readout, RLS (the rule of F34-F39), Kalman filter (Neural-Fly's law without
the tracking term), Bayesian readout + online changepoint detection (ALPaCA / MOCA), and a multiple-model bank over
the per-evader heads (MMAE with fixed-share / IMM mixing). Bases: F34's MLP recipe and F38b's capped GRU, retrained
with their per-evader heads saved. Part A scores F34's recordings; part B scores two switch-test recordings made when
F36 starts (first free Isaac slot). Every rule's parameters are tuned on F34's val envs only.
"""

import itertools
import os
import time

import torch

from common import OUT, THESIS_TASK, _acquire_lock, evaluate, log_progress, save_json
from estimator import HISTORY, _adapt_module, replay, summarise, train_basis, val_columns
import f34_estimator_v7 as f34
import f38_gru_estimator as f38

ROOT = os.path.join(OUT, "F40_readout_rules")
H = 10
TRAIN, TEST = f34._traj("train"), f34._traj("test")
BASES = {"NF": ("nf", os.path.join(ROOT, "models", f"nf_dvel_H{H}_heads.pt")),
         "GRU_cap": ("gru", os.path.join(ROOT, "models", f"gru_dvel_H{H}_cap1.5M_heads.pt"))}
RLS = {"delta": 0.01, "forgetting": 0.999}                          # F34 / F38 / F38b tuned (identical for all)
GRIDS = {
    "kf": [{"kf_lambda": l, "kf_q": q} for l, q in itertools.product([0.0, 1e-3, 1e-2, 3e-2], [0.0, 1e-6, 1e-5, 1e-4])],
    "bocpd": [{"hazard": h, "noise_r": r, "n_runs": 5} for h, r in itertools.product([1 / 25, 1 / 100, 1 / 400],
                                                                                    [0.003, 0.01, 0.03])],
    "bank": [{"noise_r": r, "stay": s} for r, s in itertools.product([0.003, 0.01, 0.03], [0.9, 0.98, 0.995])],
}
# Switch-test recordings: F37's V1 seed-0 setting (F35 s0 stage-24 pursuer, readout fixed) against F27 s100 <-> F33 s100.
SWITCH_ENVS, SWITCH_SEED, SWITCH_TIMES = 1024, 401, [0.5, 1.0, 1.5, 2.0]
DIRECTIONS = ("f27_to_plain", "plain_to_f27")
WINDOWS = {"pre_-50_0": (-50, 0), "post_0_25": (0, 25), "post_25_50": (25, 50), "post_50_100": (50, 100)}


def _switch_traj(d):
    return os.path.join(ROOT, "rollouts", f"traj_switch_{d}.pt")


def record_switch():
    """Two switch-test recordings (called by F36's lanes before their smoke; lanes share them through eval locks)."""
    import f37_final_eval as f37
    camp, nxt = "thesis-F35-v7-est-fixed-s0", 0
    ck = f37._pursuer_ckpt(camp)
    f27_ev, plain_ev = f37._final_evader(f37._next(f37.F27, nxt)), f37._final_evader(f37._next(f37.f33.CAMPAIGNS, nxt))
    p_ov = f34.estimator_overrides(True)["pursuer"]
    for d, pair in zip(DIRECTIONS, ((f27_ev, plain_ev), (plain_ev, f27_ev))):
        if os.path.isfile(_switch_traj(d)):
            continue
        sw = {"first_id": pair[0]["id"], "second_id": pair[1]["id"], "times_s": SWITCH_TIMES,
              "group_id": f"switch:{d}:randomized", "seed": SWITCH_SEED}
        evaluate(os.path.join(ROOT, "evals", f"record_switch_{d}.json"), list(pair), policy_ckpt=ck, seed=40000,
                 num_envs=SWITCH_ENVS, save_episodes=False, switch=sw, task_config=THESIS_TASK,
                 extra=list(p_ov) + [f"eval_traj_out={_switch_traj(d)}", f"eval_traj_envs={SWITCH_ENVS}"])


def switch_steps(data):
    """Per recorded env, the in-episode step of the switch (opponents.OpponentBank.assign / update_switch)."""
    order = torch.randperm(SWITCH_ENVS, generator=torch.Generator().manual_seed(SWITCH_SEED))
    secs = torch.tensor(SWITCH_TIMES)[order % len(SWITCH_TIMES)]
    return torch.ceil(secs / data["step_dt"]).long()[data["envs"]]


def models():
    m = {}
    m["NF"] = train_basis(TRAIN, H, BASES["NF"][1], target="dvel")
    m["GRU_cap"] = f38.train_gru(TRAIN, H, BASES["GRU_cap"][1], max_samples=f38.CAP_SAMPLES)
    return m


def _kw(basis, method, params):
    kind, path = BASES[basis]
    kw = dict(kind=kind, model_path=path, target="dvel", delta=RLS["delta"])
    if method == "fixed":
        return {**kw, "freeze": True}
    if method == "rls":
        return {**kw, "forgetting": RLS["forgetting"]}
    return {**kw, "update": method, **params}


def _mean(path, cols, kw):
    err, valid, *_ = replay(path, H, cols=cols, **kw)
    return float(err[valid].mean())


def _f27(s):
    v = [e for o, e in s["by_opponent"].items() if "F27" in o]
    return sum(v) / len(v) if v else None


def tune_all():
    cols = val_columns(TRAIN)
    tuned = {}
    for basis in BASES:
        tuned[basis] = {"fixed": {}, "rls": dict(RLS)}
        for method, grid in GRIDS.items():
            scores = {json_key(p): _mean(TRAIN, cols, _kw(basis, method, p)) for p in grid}
            best = min(scores, key=scores.get)
            tuned[basis][method] = {**next(p for p in grid if json_key(p) == best), "_grid": scores}
            log_progress(f"F40 {basis} {method}: best {best} val {scores[best]:.4f}")
    return tuned


def json_key(p):
    return "/".join(f"{k}={v:g}" for k, v in sorted(p.items()))


def _params(t):
    return {k: v for k, v in t.items() if not k.startswith("_") and k not in RLS}


def part_a(tuned):
    cols = val_columns(TRAIN)
    res = {}
    for basis in BASES:
        for method in ("fixed", "rls", *GRIDS):
            kw = _kw(basis, method, _params(tuned[basis][method]))
            for part, path, c in (("val", TRAIN, cols), ("test", TEST, None)):
                res[f"{part}/{basis}/{method}"] = summarise(*replay(path, H, cols=c, **kw))
    return res


@torch.no_grad()
def step_cost(tuned, n=4096, steps=200, warm=30):
    oa = _adapt_module()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = torch.randn(steps + warm, n, 9, device=dev)
    out = {}
    for method in ("fixed", "rls", *GRIDS):
        ad = oa.OpponentAdapter(n, history=HISTORY, horizon=H, device=dev,
                                **_kw("NF", method, _params(tuned["NF"][method])))
        for k in range(steps + warm):
            if k == warm:
                torch.cuda.synchronize()
                t0 = time.time()
            ad.step(z[k])
        torch.cuda.synchronize()
        out[method] = (time.time() - t0) / steps * 1000
    return out


def _windows(path, kw):
    err, valid, tin, *_ = replay(path, H, **kw)
    data = torch.load(path)
    rel = tin - switch_steps(data).unsqueeze(0)                    # steps since the switch, per (step, env)
    out = {"all": float(err[valid].mean())}
    for name, (a, b) in WINDOWS.items():
        m = valid & (rel >= a) & (rel < b)
        out[name] = float(err[m].mean()) if bool(m.any()) else None
    return out


def part_b(tuned):
    res = {}
    for d in DIRECTIONS:
        for basis in BASES:
            for method in ("fixed", "rls", *GRIDS):
                res[f"{d}/{basis}/{method}"] = _windows(_switch_traj(d), _kw(basis, method, _params(tuned[basis][method])))
            for method, grid in GRIDS.items():                     # exploratory: whole grid on the switch data
                for p in grid:
                    res[f"grid/{d}/{basis}/{method}/{json_key(p)}"] = _windows(_switch_traj(d), _kw(basis, method, p))
    return res


def _summary(tuned, a, cost, b=None):
    methods = ("fixed", "rls", *GRIDS)
    lines = ["# F40 readout adaptation rules (offline)", "",
             f"Mean error |y - y_hat| (m/s) of the evader's velocity change over H = {H} steps, replayed through "
             "OpponentAdapter. Parameters tuned on F34's val envs (mean error). val / test as F34; F27 = test, mean of "
             "the three F27 evaders.", ""]
    for basis in BASES:
        lines += [f"## {basis}", "", "| set | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
        for part in ("val", "test"):
            lines.append(f"| {part} | " + " | ".join(f"{a[f'{part}/{basis}/{m}']['mean']:.4f}" for m in methods) + " |")
        lines.append("| F27 | " + " | ".join(f"{_f27(a[f'test/{basis}/{m}']):.4f}" for m in methods) + " |")
        for part_name, key in (("test 0-25 steps", "0-25"), ("test 100+ steps", "100-10000")):
            lines.append(f"| {part_name} | " + " | ".join(
                f"{a[f'test/{basis}/{m}']['by_time_in_episode'].get(key, float('nan')):.4f}" for m in methods) + " |")
        if b is not None:
            for d in DIRECTIONS:
                for w in ("pre_-50_0", "post_0_25", "post_25_50", "post_50_100"):
                    lines.append(f"| switch {d} {w} | " + " | ".join(
                        f"{b[f'{d}/{basis}/{m}'][w]:.4f}" for m in methods) + " |")
        lines += ["", "Tuned: " + "; ".join(f"{m} {json_key(_params(tuned[basis][m]))}" for m in GRIDS), ""]
    lines += ["Step cost at 4096 envs, NF basis (ms): " + ", ".join(f"{k} {v:.2f}" for k, v in cost.items())]
    if b is None:
        lines += ["", "Part B (switch test) pending: recordings are made when F36 starts."]
    else:
        lines += ["", "Switch windows: steps since the switch at which the H-step prediction resolves (pre = the 50 "
                  "steps before). Switch data are from F35 s0's pursuer vs F27 s100 <-> F33 s100 final evaders. The "
                  "full grid on the switch data is in part_b.json (exploratory)."]
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def run_f40(args):
    done = os.path.join(ROOT, "DONE")
    if os.path.isfile(done):
        return
    os.makedirs(ROOT, exist_ok=True)
    if not _acquire_lock(done + ".lock"):
        raise RuntimeError("F40 is running in another process")
    try:
        m = models()
        log_progress(f"F40 bases retrained with heads: NF {len(m['NF']['heads'])} heads, GRU_cap "
                     f"{len(m['GRU_cap']['heads'])} heads")
        tpath = os.path.join(ROOT, "tuned.json")
        if os.path.isfile(tpath):
            import json
            with open(tpath) as f:
                tuned = json.load(f)
        else:
            tuned = tune_all()
            save_json(tpath, tuned)
        a = part_a(tuned)
        save_json(os.path.join(ROOT, "part_a.json"), a)
        cost = step_cost(tuned)
        save_json(os.path.join(ROOT, "step_cost.json"), cost)
        _summary(tuned, a, cost)
        log_progress("F40 part A done (summary.md); waiting for the switch recordings (made when F36 starts)")
        while not all(os.path.isfile(_switch_traj(d)) for d in DIRECTIONS):
            time.sleep(300)
        b = part_b(tuned)
        save_json(os.path.join(ROOT, "part_b.json"), b)
        _summary(tuned, a, cost, b)
        open(done, "w").close()
        log_progress("F40 done (part A + switch test; summary.md)")
    finally:
        os.remove(done + ".lock")


# ------------------------------------------------------------------ post-hoc grid extension (user, 2026-12-03 19:05)
# Several registered optima sat on a grid edge (KF q max for NF; BOCPD hazard and noise max; bank noise and stay min).
# The grids are extended past those edges; the selection is the best over registered + extended points on val.
# Reported as post-hoc next to the registered selection, which stays the primary result.
GRIDS_EXT = {
    "kf": [{"kf_lambda": l, "kf_q": q} for l, q in itertools.product([3e-4, 1e-3, 3e-3], [3e-4, 1e-3, 3e-3])],
    "bocpd": [{"hazard": h, "noise_r": r, "n_runs": 5} for h, r in itertools.product([0.04, 0.1, 0.2, 0.4],
                                                                                    [0.03, 0.1, 0.3])],
    "bank": [{"noise_r": r, "stay": s} for r, s in itertools.product([3e-4, 1e-3, 3e-3], [0.5, 0.7, 0.9])],
}


def run_f40_ext(args):
    import json
    done = os.path.join(ROOT, "DONE_ext")
    if os.path.isfile(done):
        return
    with open(os.path.join(ROOT, "tuned.json")) as f:
        reg = json.load(f)
    if not _acquire_lock(done + ".lock"):
        raise RuntimeError("F40ext is running in another process")
    try:
        cols = val_columns(TRAIN)
        tuned = {}
        for basis in BASES:
            tuned[basis] = {"fixed": {}, "rls": dict(RLS)}
            for method, grid in GRIDS_EXT.items():
                scores = dict(reg[basis][method]["_grid"])
                params = {json_key(p): p for p in GRIDS[method]}
                for p in grid:
                    k = json_key(p)
                    params[k] = p
                    if k not in scores:
                        scores[k] = _mean(TRAIN, cols, _kw(basis, method, p))
                best = min(scores, key=scores.get)
                tuned[basis][method] = {**params[best], "_grid": scores}
                log_progress(f"F40ext {basis} {method}: best {best} val {scores[best]:.4f} "
                             f"(registered {json_key(_params(reg[basis][method]))})")
        save_json(os.path.join(ROOT, "tuned_ext.json"), tuned)
        a = part_a(tuned)
        save_json(os.path.join(ROOT, "part_a_ext.json"), a)
        _summary_ext(tuned, a)
        log_progress("F40ext part A done (summary_ext.md); waiting for the switch recordings")
        while not all(os.path.isfile(_switch_traj(d)) for d in DIRECTIONS):
            time.sleep(300)
        b = {}
        for d in DIRECTIONS:
            for basis in BASES:
                for method in ("fixed", "rls", *GRIDS_EXT):
                    b[f"{d}/{basis}/{method}"] = _windows(_switch_traj(d), _kw(basis, method, _params(tuned[basis][method])))
        save_json(os.path.join(ROOT, "part_b_ext.json"), b)
        _summary_ext(tuned, a, b)
        open(done, "w").close()
        log_progress("F40ext done (summary_ext.md)")
    finally:
        os.remove(done + ".lock")


def _summary_ext(tuned, a, b=None):
    methods = ("fixed", "rls", *GRIDS)
    lines = ["# F40 post-hoc grid extension (exploratory)", "",
             "Selections over the registered + extended grids on val; registered selections and results are in "
             "summary.md. Same measures as summary.md.", ""]
    for basis in BASES:
        lines += [f"## {basis}", "", "| set | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
        for part in ("val", "test"):
            lines.append(f"| {part} | " + " | ".join(f"{a[f'{part}/{basis}/{m}']['mean']:.4f}" for m in methods) + " |")
        lines.append("| F27 | " + " | ".join(f"{_f27(a[f'test/{basis}/{m}']):.4f}" for m in methods) + " |")
        for part_name, key in (("test 0-25 steps", "0-25"), ("test 100+ steps", "100-10000")):
            lines.append(f"| {part_name} | " + " | ".join(
                f"{a[f'test/{basis}/{m}']['by_time_in_episode'].get(key, float('nan')):.4f}" for m in methods) + " |")
        if b is not None:
            for d in DIRECTIONS:
                for w in WINDOWS:
                    lines.append(f"| switch {d} {w} | " + " | ".join(
                        f"{b[f'{d}/{basis}/{m}'][w]:.4f}" for m in methods) + " |")
        lines += ["", "Selected: " + "; ".join(f"{m} {json_key(_params(tuned[basis][m]))}" for m in GRIDS), ""]
    with open(os.path.join(ROOT, "summary_ext.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
