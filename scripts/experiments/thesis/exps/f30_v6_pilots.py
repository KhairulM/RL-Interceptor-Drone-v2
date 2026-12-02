"""F30: two V6 pilots on top of V5 (research plan F30), F28's setup (seed 0, 12 stages, estimator + RLS, Hedge).
V6a = V5 without the arena-exit penalty for either role; V6b = V5 with evader survival 1.0. Each is compared with
F28 (V5, same seed and setup) through F28's in-campaign matrix measures. Training plus analysis only."""

import os

import common
from common import OUT, log_progress
from f2_final import run_campaign
import f14_generalization_sp as f14
import f28_v5_survival as f28

F30 = os.path.join(OUT, "F30_v6_pilots")
SEED = f28.SEED
STAGES = f28.STAGES                 # 12 (6 generations per role)
ARMS = {                            # arm -> (task, campaign)
    "v6a": ("PursuitEvasionV6a", "thesis-F30-v6a-oobneutral-hedge-acc-rls-s0"),
    "v6b": ("PursuitEvasionV6b", "thesis-F30-v6b-surv10-hedge-acc-rls-s0"),
}
SMOKE = "thesis-F30-smoke-v6a"      # V6a adds new terminal-reward code; V6b only changes a weight
CONTROL = f28.CAMPAIGN              # V5
RULES = f28.RULES
ROLE_OVERRIDES = f28.ROLE_OVERRIDES


def _cfg(task, seed, stages):
    return dict(f28._cfg(seed, stages), task=task)


def _smoke():
    run_campaign(SMOKE, RULES, _cfg(ARMS["v6a"][0], SEED, 2), smoke_stages=2, role_overrides=ROLE_OVERRIDES)
    f14._wait_campaign(SMOKE)
    common.CAMPAIGNS[SMOKE] = SMOKE
    for role in ("pursuer", "evader"):
        if not common.rl_policies(SMOKE, role):
            raise RuntimeError(f"F30 smoke produced no {role} policy")
    log_progress("F30 v6a two-role training smoke passed")


def analyse():
    v5 = f28.campaign_measures(CONTROL)
    out = {"v5_control": v5}
    for arm, (_, campaign) in ARMS.items():
        m = f28.campaign_measures(campaign)
        out[arm] = m
        out[f"{arm}_predictions"] = {
            "1_diag_gen4_6_le_0.50": m["diag_gen4_6_mean"] <= 0.50,
            "2_diag_gen4_6_below_v5": m["diag_gen4_6_mean"] < v5["diag_gen4_6_mean"],
        }
    common.save_json(os.path.join(F30, "pilot.json"), out)
    return out


def run_f30(args):
    os.makedirs(F30, exist_ok=True)
    _smoke()
    if args.smoke:
        return
    # Each lane takes every campaign no other lane holds, then waits for both (run two lanes for parallel arms).
    for task, campaign in ARMS.values():
        group, mode = f28.f27._wandb(campaign)
        run_campaign(campaign, RULES + group, dict(_cfg(task, SEED, STAGES), **mode), role_overrides=ROLE_OVERRIDES)
    for _, campaign in ARMS.values():
        f14._wait_campaign(campaign)
    analyse()
    log_progress("F30 pilots complete; pilot.json written")
