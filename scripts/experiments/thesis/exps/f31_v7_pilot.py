"""F31: V7 pilot = V5 with evader survival 1.25 (research plan F31), F28/F30's setup (seed 0, 12 stages, estimator +
RLS, Hedge). Compared with F30 V6b (survival 1.0) and F28 V5 (0.5) through F28's in-campaign matrix measures.
Training plus analysis only. No smoke: V7 only changes a weight that V6b already trained with."""

import os

import common
from common import OUT, log_progress
from f2_final import run_campaign
import f14_generalization_sp as f14
import f28_v5_survival as f28
import f30_v6_pilots as f30

F31 = os.path.join(OUT, "F31_v7_pilot")
TASK = "PursuitEvasionV7"
CAMPAIGN = "thesis-F31-v7-surv125-hedge-acc-rls-s0"
CONTROLS = {"v5": f28.CAMPAIGN, "v6b": f30.ARMS["v6b"][1]}


def analyse():
    out = {arm: f28.campaign_measures(c) for arm, c in CONTROLS.items()}
    out["v7"] = f28.campaign_measures(CAMPAIGN)
    common.save_json(os.path.join(F31, "pilot.json"), out)
    return out


def run_f31(args):
    os.makedirs(F31, exist_ok=True)
    if args.smoke:
        return
    group, mode = f28.f27._wandb(CAMPAIGN)
    run_campaign(CAMPAIGN, f28.RULES + group, dict(f30._cfg(TASK, f28.SEED, f28.STAGES), **mode),
                 role_overrides=f28.ROLE_OVERRIDES)
    f14._wait_campaign(CAMPAIGN)
    analyse()
    log_progress("F31 pilot complete; pilot.json written")
