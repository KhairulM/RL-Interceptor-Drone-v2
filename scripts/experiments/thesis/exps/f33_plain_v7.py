"""F33: baseline 2, plain-observation self-play under the thesis rule V7 (3 seeds x 26 stages x 50M, Hedge)."""

import common
from common import THESIS_TASK, log_progress, run_campaign, wait_campaign

SEEDS = (0, 100, 200)
SMOKE = "thesis-F33-smoke-v7-plain"
CAMPAIGNS = tuple(f"thesis-F33-v7-plain-s{s}" for s in SEEDS)


def run_f33(args):
    run_campaign(SMOKE, THESIS_TASK, SEEDS[0], smoke_stages=2)
    wait_campaign(SMOKE)
    log_progress("F33 two-role smoke passed")
    if args.smoke:
        return
    # Each lane takes every campaign no other lane holds (finished ones are skipped), then waits for all.
    for seed, campaign in zip(SEEDS, CAMPAIGNS):
        run_campaign(campaign, THESIS_TASK, seed)
    for campaign in CAMPAIGNS:
        wait_campaign(campaign)
        common.CAMPAIGNS[campaign] = campaign
    log_progress("F33 campaigns complete")
