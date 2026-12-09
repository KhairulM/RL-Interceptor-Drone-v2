"""F27: F24 (v3 + learned acceleration estimator + online RLS, Hedge on both roles) trained under v4 rules, i.e. v3
without the dense boundary-proximity penalty for either role (research plan F27). Training only."""

import contextlib
import os

import common
from common import OUT, evaluate, log_progress
from f2_final import run_campaign
import f14_generalization_sp as f14
import f24_v3_hedge as f24

F27 = os.path.join(OUT, "F27_v4_nobounds")
TASK = "PursuitEvasionV4"           # PursuitEvasionV3 + reward_bounds_weight 0
SEEDS = f24.SEEDS
CAMPAIGNS = tuple(f"thesis-F27-v4-hedge-acc-rls-s{s}" for s in SEEDS)
SMOKE = "thesis-F27-smoke-v4-hedge"
RULES = f24.V3_RULES
ROLE_OVERRIDES = f24.ROLE_OVERRIDES
STAGES = f24.STAGES


def _cfg(seed, stages):
    return dict(f24.f11.cfg(seed, stages), task=TASK)


def _wandb(campaign):
    """Main campaigns log every training stage to wandb, one group per campaign (the smoke stays offline)."""
    return [f"wandb.group={campaign}"], {"wandb_mode": "online"}


def _smoke():
    run_campaign(SMOKE, RULES, _cfg(0, 2), smoke_stages=2, role_overrides=ROLE_OVERRIDES)
    f14._wait_campaign(SMOKE)
    common.CAMPAIGNS[SMOKE] = SMOKE
    for role in ("pursuer", "evader"):
        if not common.rl_policies(SMOKE, role):
            raise RuntimeError(f"F27 smoke produced no {role} policy")
    path = os.path.join(F27, "smoke", "v4_rls_live.json")
    result = evaluate(path, common.rl_policies(SMOKE, "evader"), policy_ckpt=f14._ck(SMOKE, 0), num_envs=256,
                      cutoff=300, extra=f24.RLS_OVERRIDES, task_config=TASK)
    if result is None or not result.get("matchups"):
        raise RuntimeError("F27 smoke RLS evaluation failed")
    log_progress("F27 v4 two-role training and live-RLS evaluation smoke passed")


def run_f27(args):
    if args.seeds != len(SEEDS):
        raise ValueError("F27 uses the registered seeds 0/100/200")
    os.makedirs(F27, exist_ok=True)
    _smoke()
    if args.smoke:
        return
    # Each lane takes every campaign no other lane holds, then waits for all (a second lane can join at any time).
    for seed, campaign in zip(SEEDS, CAMPAIGNS):
        group, mode = _wandb(campaign)
        run_campaign(campaign, RULES + group, dict(_cfg(seed, STAGES), **mode), role_overrides=ROLE_OVERRIDES)
    for campaign in CAMPAIGNS:
        f14._wait_campaign(campaign)
    log_progress("F27 campaigns complete: " + ", ".join(CAMPAIGNS))


@contextlib.contextmanager
def _f24c_code_for_f27():
    """F24c's job functions read these f24 module globals; point them at F27 while F27c runs (restored after)."""
    values = {"F24": F27, "TASK": TASK, "CAMPAIGNS": CAMPAIGNS, "PREFIX": "v4", "ID": "f27",
              "R015": False}                                   # amendment 1 (2026-12-01): 0.10 m only
    saved = {k: getattr(f24, k) for k in values}
    for k, v in values.items():
        setattr(f24, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(f24, k, v)


def run_f27c(args):
    """F24c's evaluation protocol on the F27 campaigns under V4 rules (research plan F27, evaluation F27c)."""
    if args.smoke:
        raise ValueError("Run F27 --smoke for the two-role gate.")
    if args.seeds != len(SEEDS):
        raise ValueError("F27c uses the registered seeds 0/100/200")
    for campaign in CAMPAIGNS:
        f14._wait_campaign(campaign)
    strong = [p for p in f24.f8d._finals() if p["id"].split("/")[0] in f24.f8d.COMMON]
    all_evaders = {c: f24.f8.all_stages(c, "evader") for c in CAMPAIGNS}
    result = {}
    with _f24c_code_for_f27():
        for seed, campaign in zip(SEEDS, CAMPAIGNS):
            checkpoint = f24._ck(campaign)
            cross = [p for c in CAMPAIGNS if c != campaign for p in all_evaders[c]]
            result[str(seed)] = f24._target_jobs(campaign, seed, checkpoint, {"strong": strong, "cross": cross})
            f24._switch_evals(seed, checkpoint)
    f24.f23._summarize(os.path.join(F27, "results.json"), result)
    log_progress("F27 full evaluation jobs complete; results.json written")
