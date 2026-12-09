"""F39 (V3): V7 self-play with F38's GRU estimator, readout fixed (F35's setup with the GRU in place of the MLP), then a
head-to-head of V3 against V1 (F35) that picks F36's estimator (user, 2026-12-03).

Head-to-head = F37's switch test (+ fixed controls) and final-evader set for V1 and V3; the outputs are F37's own files,
so F37 reuses them. Rule (registered before any F39 result): score = mean over seeds of (post-switch J + final-set J) / 2;
F36 uses the GRU if V3's score is higher than V1's, otherwise the MLP (F34's model, as registered for F36).
"""

import json
import os
import time

import common
from common import OUT, THESIS_TASK, _acquire_lock, log_progress, run_campaign, save_json, wait_campaign
import f34_estimator_v7 as f34
import f38_gru_estimator as f38

ROOT = os.path.join(OUT, "F39_v7_est_gru")
SEEDS = (0, 100, 200)
CAMPAIGNS = tuple(f"thesis-F39-v7-est-gru-s{s}" for s in SEEDS)
DECISION = os.path.join(ROOT, "decision.json")


def overrides(freeze):
    """Role overrides with F38's capped GRU (same 1.5M-sample cap as F34's MLP; user, 14:30) and its tuned RLS."""
    with open(f38.CAP_RLS) as f:
        best = json.load(f)["best"]
    return common.estimator_overrides(f38.GRU_CAP, best["forgetting"], best["delta"], freeze, kind="gru")


def winner():
    if not os.path.isfile(DECISION):
        raise RuntimeError("F39's head-to-head has not decided F36's estimator (F39_v7_est_gru/decision.json missing)")
    with open(DECISION) as f:
        return json.load(f)["winner"]


def f36_overrides(freeze=False):
    """F36 (V2) overrides: the estimator the head-to-head picked, RLS live unless freeze."""
    return overrides(freeze) if winner() == "gru" else f34.estimator_overrides(freeze)


def h2h_jobs():
    import f37_final_eval as f37
    return f37.jobs(("V1", "V3"), ("switch", "final"))


def decide():
    import f37_final_eval as f37
    ev = os.path.join(f37.ROOT, "evals")
    per = {}
    for cond in ("V1", "V3"):
        per[cond] = {}
        for seed in SEEDS:
            sw = [f37._switch(os.path.join(ev, f"{cond}_s{seed}_switch_{d}.json")) for d in ("f27_to_plain", "plain_to_f27")]
            post = sum(x[0] for x in sw) / 2
            final = f37._pool_j(cond, seed, "final")
            per[cond][str(seed)] = {"post_switch_j": post, "final_j": final, "score": (post + final) / 2}
    score = {c: sum(per[c][str(s)]["score"] for s in SEEDS) / len(SEEDS) for c in per}
    out = {"per_seed": per, "score": score, "winner": "gru" if score["V3"] > score["V1"] else "mlp",
           "rule": "mean over seeds of (post-switch J + final-set J) / 2; GRU only if strictly higher than MLP"}
    save_json(DECISION, out)
    return out


def run_f39(args):
    while not os.path.isfile(f38.CAP_DONE):          # F38b (capped GRU) may still be training
        log_progress("F39 waiting for F38b's capped GRU (F38_gru_estimator/DONE_cap)")
        time.sleep(120)
    ov = overrides(True)
    smoke = "thesis-F39-smoke-v7-est-gru"
    run_campaign(smoke, THESIS_TASK, SEEDS[0], role_overrides=ov, smoke_stages=2)
    wait_campaign(smoke)
    log_progress("F39 two-role smoke passed")
    if args.smoke:
        return
    for seed, campaign in zip(SEEDS, CAMPAIGNS):
        run_campaign(campaign, THESIS_TASK, seed, role_overrides=ov)
    for campaign in CAMPAIGNS:
        wait_campaign(campaign)
        common.CAMPAIGNS[campaign] = campaign
    log_progress("F39 campaigns complete")
    if os.path.isfile(DECISION):
        return
    import f37_final_eval as f37
    f37.run_jobs(h2h_jobs(), "F39 head-to-head")
    lock = DECISION + ".lock"
    if _acquire_lock(lock):
        try:
            if not os.path.isfile(DECISION):
                d = decide()
                log_progress(f"F39 head-to-head: V1 (MLP) {d['score']['V1']:.3f}, V3 (GRU) {d['score']['V3']:.3f} "
                             f"-> F36 uses the {d['winner'].upper()}")
        finally:
            os.remove(lock)
    while not os.path.isfile(DECISION):
        if not os.path.isfile(lock):
            raise RuntimeError("F39 decision failed")
        time.sleep(30)
