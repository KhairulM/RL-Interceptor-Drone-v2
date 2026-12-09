"""F25: plain-observation Roncero self-play in the 2.2 m-ceiling, 15 s arena."""

from common import log_progress
from f2_final import run_campaign
import f8_roncero_sp as f8
import f11_v2_sp as f11
import f14_generalization_sp as f14

SEED = 0                                       # smoke seed
SEEDS = (0, 100, 200)                          # amendment 1 (2026-12-01): seeds 100 / 200 added
SMOKE = "thesis-F25-smoke-roncero-z22-15s"
CAMPAIGNS = tuple(f"thesis-F25-roncero-z22-15s-s{s}" for s in SEEDS)
RULES = f8.RULES + [
    "task.arena.half_xy=2.0",
    "task.arena.z_min=0.1",
    "task.arena.z_max=2.2",
    "task.env.max_episode_length=750",
    "task.adapt.enabled=false",
    "task.adapt.opp_side=false",
]


def run_f25(args):
    run_campaign(SMOKE, RULES, f11.cfg(SEED, 2), smoke_stages=2)
    f14._wait_campaign(SMOKE)
    log_progress("F25 two-role Roncero smoke passed")
    if args.smoke:
        return
    # Each lane takes every campaign no other lane holds (finished ones are skipped), then waits for all.
    for seed, campaign in zip(SEEDS, CAMPAIGNS):
        run_campaign(campaign, RULES, f11.cfg(seed, f8.STAGES))
    for campaign in CAMPAIGNS:
        f14._wait_campaign(campaign)
    log_progress("F25 campaigns complete: " + ", ".join(CAMPAIGNS))
