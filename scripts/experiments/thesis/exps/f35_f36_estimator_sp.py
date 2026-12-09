"""F35 (V1: estimator, readout fixed) and F36 (V2: estimator + RLS): V7 self-play with F34's estimator on the pursuer."""

import os

import common
from common import THESIS_TASK, log_progress, run_campaign, wait_campaign
import f34_estimator_v7 as f34

SEEDS = (0, 100, 200)
ARMS = {"F35": ("v7-est-fixed", True), "F36": ("v7-est-rls", False)}     # exp -> (campaign tag, freeze readout)


def campaigns(exp):
    return tuple(f"thesis-{exp}-{ARMS[exp][0]}-s{s}" for s in SEEDS)


def _run(exp, args):
    if not os.path.isfile(os.path.join(f34.ROOT, "DONE")):
        raise RuntimeError(f"{exp} needs F34's estimator (F34_estimator_v7/DONE missing)")
    tag, freeze = ARMS[exp]
    if exp == "F36":
        import f39_gru_sp as f39       # F36's estimator is the one F39's head-to-head picked (2026-12-03, user)
        overrides = f39.f36_overrides()
    else:
        overrides = f34.estimator_overrides(freeze)
    if exp == "F36":                   # F40's switch-test recordings take the first free Isaac slot (2026-12-03, user)
        try:
            import f40_readout_rules as f40
            f40.record_switch()
        except Exception as e:     # never block F36 on F40
            log_progress(f"F40 switch recording failed in F36's lane: {e!r}")
    smoke = f"thesis-{exp}-smoke-{tag}"
    run_campaign(smoke, THESIS_TASK, SEEDS[0], role_overrides=overrides, smoke_stages=2)
    wait_campaign(smoke)
    log_progress(f"{exp} two-role smoke passed")
    if args.smoke:
        return
    # Each lane takes every campaign no other lane holds (finished ones are skipped), then waits for all.
    for seed, campaign in zip(SEEDS, campaigns(exp)):
        run_campaign(campaign, THESIS_TASK, seed, role_overrides=overrides)
    for campaign in campaigns(exp):
        wait_campaign(campaign)
        common.CAMPAIGNS[campaign] = campaign
    log_progress(f"{exp} campaigns complete")


def run_f35(args):
    _run("F35", args)


def run_f36(args):
    _run("F36", args)
