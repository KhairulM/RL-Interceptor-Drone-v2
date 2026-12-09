"""F34: retrain the learned acceleration estimator (H = 10) on V7-arena trajectories of B2 (F33) and AMSPBH (F25)."""

import json
import os
import time

import common
from common import OUT, THESIS_TASK, _acquire_lock, evaluate, log_progress, save_json
from estimator import (DELTAS, LAMBDAS, baseline_errors, merge_traj, replay, summarise, train_basis, tune,
                       val_columns)

ROOT = os.path.join(OUT, "F34_estimator_v7")
H = 10
FAMILIES = {"b2": "thesis-F33-v7-plain-s{}", "amspbh": "thesis-F25-roncero-z22-15s-s{}"}
TRAIN_SEEDS, TEST_SEED = (0, 100), 200
TRAIN_PURSUER_STAGES, TEST_PURSUER_STAGES = (6, 12, 18, 24), (12, 24)
TRAIN_EVADER_STAGES = (1, 5, 9, 13, 17, 21)          # 23 / 25 are F37 evaluation evaders
F27_FINAL = [f"thesis-F27-v4-hedge-acc-rls-s{s}" for s in (0, 100, 200)]
REC_ENVS = 256
SCALING = {"25pct": 375_000, "50pct": 750_000}       # of the 1.5M-sample cap (100 % = the main model)
F5_MODEL = os.path.join(OUT, "F5_acc_sp", "estimator", "models", "nf_dvel_H10.pt")
F5_RLS = {"delta": 0.01, "forgetting": 0.999}
MODEL = os.path.join(ROOT, "models", f"nf_dvel_H{H}.pt")


def _policies(campaign, role, stages=None):
    common.CAMPAIGNS[campaign] = campaign
    pols = common.rl_policies(campaign, role)
    return [p for p in pols if stages is None or p["metadata"]["stage"] in stages]


def _ckpt(campaign, stage):
    (p,) = _policies(campaign, "pursuer", (stage,))
    return p["checkpoint_path"]


def jobs():
    """[(part, name, pursuer checkpoint, evader pool)] of every recording."""
    train_pool = [e for fam in FAMILIES.values() for s in TRAIN_SEEDS
                  for e in _policies(fam.format(s), "evader", TRAIN_EVADER_STAGES)]
    test_pool = [e for fam in FAMILIES.values() for e in _policies(fam.format(TEST_SEED), "evader")]
    test_pool += [_policies(c, "evader")[-1] for c in F27_FINAL]
    out = []
    for tag, fam in FAMILIES.items():
        for s in TRAIN_SEEDS:
            for st in TRAIN_PURSUER_STAGES:
                out.append(("train", f"{tag}_s{s}_p{st}", _ckpt(fam.format(s), st), train_pool))
        for st in TEST_PURSUER_STAGES:
            out.append(("test", f"{tag}_s{TEST_SEED}_p{st}", _ckpt(fam.format(TEST_SEED), st), test_pool))
    return out


def _traj(name):
    return os.path.join(ROOT, "rollouts", f"traj_{name}.pt")


def record():
    """Each lane records every job no other lane holds, then waits for all recordings."""
    js = jobs()
    for i, (_, name, ckpt, pool) in enumerate(js):
        if not os.path.isfile(_traj(name)):
            evaluate(os.path.join(ROOT, "evals", f"record_{name}.json"), pool, policy_ckpt=ckpt, seed=34000 + i,
                     save_episodes=False, task_config=THESIS_TASK,
                     extra=[f"eval_traj_out={_traj(name)}", f"eval_traj_envs={REC_ENVS}"])
    for _, name, _, _ in js:
        lock = os.path.join(ROOT, "evals", f"record_{name}.json.lock")
        while not os.path.isfile(_traj(name)):
            if not os.path.isfile(lock):
                raise RuntimeError(f"F34 recording {name} failed")
            time.sleep(30)


def merged():
    """Train / test trajectories (merged once, by the lane that fits)."""
    js = jobs()
    return {part: _traj(part) if os.path.isfile(_traj(part)) else
            merge_traj([_traj(n) for p, n, _, _ in js if p == part], _traj(part)) for part in ("train", "test")}


def _err(path, cols, **kw):
    return summarise(*replay(path, H, cols=cols, **kw))


def fit(paths):
    kw = dict(kind="nf", model_path=MODEL, target="dvel")
    model = train_basis(paths["train"], H, MODEL, target="dvel")
    log_progress(f"F34 basis: val shared mse {model['train_log'][-1]['val_shared_mse']:.5f}")
    best, grid = tune(paths["train"], H, kw)
    save_json(os.path.join(ROOT, "tuned_rls.json"), {"H": H, "best": best, "grid": grid,
                                                     "grid_axes": {"delta": DELTAS, "forgetting": LAMBDAS}})
    cols = val_columns(paths["train"])
    f5 = dict(kind="nf", model_path=F5_MODEL, target="dvel")
    res = {}
    for part, path, c in (("val", paths["train"], cols), ("test", paths["test"], None)):
        for name, (e, ok) in baseline_errors(path, H, c).items():
            res[f"{part}/{name}"] = {"mean": float(e[ok].mean()), "n": int(ok.sum())}
        res[f"{part}/NF_frozen"] = _err(path, c, **kw, freeze=True)
        res[f"{part}/NF_RLS"] = _err(path, c, **kw, **best)
        res[f"{part}/F5_frozen"] = _err(path, c, **f5, freeze=True)
        res[f"{part}/F5_RLS"] = _err(path, c, **f5, **F5_RLS)
    for tag, n in SCALING.items():
        p = os.path.join(ROOT, "models", "scaling", f"nf_dvel_H{H}_{tag}.pt")
        train_basis(paths["train"], H, p, max_samples=n, target="dvel")
        res[f"val/NF_frozen_{tag}"] = _err(paths["train"], cols, kind="nf", model_path=p, target="dvel", freeze=True)
    save_json(os.path.join(ROOT, "pred_err.json"), res)
    names = ["zero", "FD_persistence", "NF_frozen", "NF_RLS", "F5_frozen", "F5_RLS"]
    lines = ["# F34 estimator (V7 arena) summary", "",
             f"Mean error |y - y_hat| (m/s) of the evader's velocity change over H = {H} steps. val = 20 % of the recorded "
             "seed-0/100 envs (not used to train the basis); test = seed-200 policies + F27 final evaders.", "",
             "| set | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for part in ("val", "test"):
        lines.append(f"| {part} | " + " | ".join(f"{res[f'{part}/{n}']['mean']:.4f}" for n in names) + " |")
    lines += ["", f"Tuned RLS (val grid): {best}. F5 estimator replayed with its RLS {F5_RLS}.", "",
              "Data amount (val, frozen readout): " + ", ".join(
                  f"{t} {res[f'val/NF_frozen_{t}']['mean']:.4f}" for t in SCALING) +
              f", 100pct {res['val/NF_frozen']['mean']:.4f}"]
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return best


def estimator_overrides(freeze):
    """Role overrides of F35 / F36: F34's model and tuned RLS."""
    with open(os.path.join(ROOT, "tuned_rls.json")) as f:
        best = json.load(f)["best"]
    return common.estimator_overrides(MODEL, best["forgetting"], best["delta"], freeze)


def run_f34(args):
    done = os.path.join(ROOT, "DONE")
    if os.path.isfile(done):
        return
    record()
    if _acquire_lock(done + ".lock"):
        try:
            if not os.path.isfile(done):
                best = fit(merged())
                open(done, "w").close()
                log_progress(f"F34 estimator done: tuned RLS {best}")
        finally:
            os.remove(done + ".lock")
    while not os.path.isfile(done):
        if not os.path.isfile(done + ".lock"):
            raise RuntimeError("F34 fit failed")
        time.sleep(30)
