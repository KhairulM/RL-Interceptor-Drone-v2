"""F32: two survival-reward pilots on top of V5 (research plan F32), F28/F30/F31's setup (seed 0, 12 stages,
estimator + RLS, Hedge): V8a = survival 1.5, V8b = survival 2.0. Compared with V5 / V6b / V7 through F28's in-campaign
matrix measures. Training plus analysis only. No smoke: only a weight that V6b/V7 already trained with changes."""

import os

import common
from common import OUT, log_progress
from f2_final import run_campaign
import f14_generalization_sp as f14
import f28_v5_survival as f28
import f30_v6_pilots as f30
import f31_v7_pilot as f31

F32 = os.path.join(OUT, "F32_v8_pilots")
ARMS = {                            # arm -> (task, campaign)
    "v8a": ("PursuitEvasionV8a", "thesis-F32-v8a-surv15-hedge-acc-rls-s0"),
    "v8b": ("PursuitEvasionV8b", "thesis-F32-v8b-surv20-hedge-acc-rls-s0"),
}
CONTROLS = {"v5": f28.CAMPAIGN, "v6b": f30.ARMS["v6b"][1], "v7": f31.CAMPAIGN}


def analyse():
    out = {arm: f28.campaign_measures(c) for arm, c in CONTROLS.items()}
    out.update({arm: f28.campaign_measures(c) for arm, (_, c) in ARMS.items()})
    common.save_json(os.path.join(F32, "pilot.json"), out)
    return out


def run_f32(args):
    os.makedirs(F32, exist_ok=True)
    if args.smoke:
        return
    # Each lane takes every campaign no other lane holds, then waits for both (run two lanes for parallel arms).
    for task, campaign in ARMS.values():
        group, mode = f28.f27._wandb(campaign)
        run_campaign(campaign, f28.RULES + group, dict(f30._cfg(task, f28.SEED, f28.STAGES), **mode),
                     role_overrides=f28.ROLE_OVERRIDES)
    for _, campaign in ARMS.values():
        f14._wait_campaign(campaign)
    analyse()
    log_progress("F32 pilots complete; pilot.json written")
