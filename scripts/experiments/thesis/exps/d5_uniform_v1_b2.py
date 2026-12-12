"""D5 (user, 2026-12-11): F35 (V1, estimator with fixed readout) and F33 (B2, plain) self-play with uniform opponent
sampling on both roles (hedge_gamma = 1.0, as D4's gamma = 1.0 arm), 3 seeds each; then the full F37 protocol for the
final pursuers (conditions V1_uniform / B2_uniform, as V2_uniform in F37 amendment 4).

Campaigns `thesis-D5-uniform-{est-fixed,plain}-s{0,100,200}`; evaluations `F37_final_eval/{evals,exploiters}/{V1,B2}_uniform_*`.
"""

from common import THESIS_TASK, log_progress, run_campaign, wait_campaign
import f34_estimator_v7 as f34
import f37_final_eval as f37
import f37_uniform_eval as uni

ARMS = {"V1_uniform": (f37.UNIFORM_V1, lambda: f34.estimator_overrides(True)),
        "B2_uniform": (f37.UNIFORM_B2, lambda: None)}


def run_d5(args):
    # Each lane takes every campaign no other lane holds (finished ones are skipped), then waits for all.
    for camps, overrides in ARMS.values():
        for seed, camp in zip(f37.SEEDS, camps):
            run_campaign(camp, THESIS_TASK, seed, role_overrides=overrides(), campaign_overrides={"hedge_gamma": 1.0})
    for camps, _ in ARMS.values():
        for camp in camps:
            wait_campaign(camp)
    log_progress("D5 campaigns complete")
    f37.run_jobs([j for cond in ARMS for j in uni.jobs(cond)], "D5")
