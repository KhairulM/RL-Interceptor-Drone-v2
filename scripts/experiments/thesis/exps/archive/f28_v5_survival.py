"""F28: V5 pilot = V4 with the evader's per-step survival reward 0.1 -> 0.5 (research plan F28). F27's setup, seed 0,
first 12 stages; paired with F27 seed 0's stages 0-11. Training plus in-campaign matrix analysis only."""

import json
import os

import numpy as np

import common
from common import OUT, log_progress
from f2_final import run_campaign
import f14_generalization_sp as f14
import f27_v4_nobounds as f27

F28 = os.path.join(OUT, "F28_v5_survival")
TASK = "PursuitEvasionV5"           # PursuitEvasionV4 + reward_step 0.5
SEED = 0
STAGES = 12                         # 6 generations per role
CAMPAIGN = "thesis-F28-v5-surv05-hedge-acc-rls-s0"
SMOKE = "thesis-F28-smoke-v5"
CONTROL = f27.CAMPAIGNS[0]          # F27 seed 0, stages 0-11 (same seed and setup)
GENS = 6
RULES = f27.RULES
ROLE_OVERRIDES = f27.ROLE_OVERRIDES
COSTS = ("action_smoothness", "cmd_rate", "boundary", "body_rate")


def _cfg(seed, stages):
    return dict(f27.f24.f11.cfg(seed, stages), task=TASK)


def _smoke():
    run_campaign(SMOKE, RULES, _cfg(SEED, 2), smoke_stages=2, role_overrides=ROLE_OVERRIDES)
    f14._wait_campaign(SMOKE)
    common.CAMPAIGNS[SMOKE] = SMOKE
    for role in ("pursuer", "evader"):
        if not common.rl_policies(SMOKE, role):
            raise RuntimeError(f"F28 smoke produced no {role} policy")
    log_progress("F28 v5 two-role training smoke passed")


def _rl_ids(db, role):
    pool = json.load(open(os.path.join(db, f"{role}_pool.json")))["policies"]
    return sorted((p["id"] for p in pool if p["kind"] == "rl"), key=lambda i: int(i.split(":s")[1]))


def campaign_measures(campaign, gens=GENS):
    """Registered pilot measures from a campaign's in-campaign matchup DB (first `gens` generations per role)."""
    db = os.path.join(common.SELFPLAY_OUT, campaign, "db")
    matchups = json.load(open(os.path.join(db, "matchups.json")))["matchups"]
    purs, evad = _rl_ids(db, "pursuer")[:gens], _rl_ids(db, "evader")[:gens]
    if len(purs) < gens or len(evad) < gens:
        raise RuntimeError(f"F28: {campaign} has {len(purs)} pursuer / {len(evad)} evader generations, need {gens}")
    win = np.full((gens, gens), np.nan)
    timeout, pursuer_oob = win.copy(), win.copy()
    survival, cost = [], []
    for i, p in enumerate(purs):
        for j, e in enumerate(evad):
            r = matchups.get(f"{p}|{e}")
            if not r:
                continue
            o = r["outcomes"]
            win[i, j] = o.get("capture", 0) + o.get("evader_oob", 0) + o.get("evader_crash", 0)
            timeout[i, j], pursuer_oob[i, j] = o.get("timeout", 0), o.get("pursuer_oob", 0)
            if r["eval_role"] == "evader" and j >= 3:      # evader generations 4-6 in their own evaluations
                rc, steps = r["reward_components"], r["avg_episode_time"] * 50   # 50 Hz control steps
                survival.append(rc["survival"] / steps)
                cost.append(-sum(rc[k] for k in COSTS) / steps)
    late = slice(3, gens)
    rows, cols = np.indices(win.shape)
    return {
        "campaign": campaign,
        "pursuer_win_roncero": np.round(win, 4).tolist(),
        "diag": np.round(np.diag(win), 4).tolist(),
        "diag_gen4_6_mean": float(np.nanmean(np.diag(win)[late])),
        "upper_evader_gen4_6_mean": float(np.nanmean(win[(cols > rows) & (cols >= 3)])),
        "diag_timeout": np.round(np.diag(timeout), 4).tolist(),
        "diag_pursuer_oob": np.round(np.diag(pursuer_oob), 4).tolist(),
        "evader_gen4_6_survival_per_step": float(np.mean(survival)),
        "evader_gen4_6_cost_per_step": float(np.mean(cost)),
        "evader_gen4_6_net_per_step": float(np.mean(survival) - np.mean(cost)),
        "n_evader_evals": len(cost),
    }


def analyse():
    v5, control = campaign_measures(CAMPAIGN), campaign_measures(CONTROL)
    out = {"v5": v5, "f27_s0_control": control, "predictions": {
        "1_diag_gen4_6_le_0.50": v5["diag_gen4_6_mean"] <= 0.50,
        "2_evader_net_per_step_positive": v5["evader_gen4_6_net_per_step"] > 0,
        "3_diag_timeout_higher_each_gen4_6": all(a > b for a, b in zip(v5["diag_timeout"][3:], control["diag_timeout"][3:])),
    }}
    common.save_json(os.path.join(F28, "pilot.json"), out)
    return out


def run_f28(args):
    os.makedirs(F28, exist_ok=True)
    _smoke()
    if args.smoke:
        return
    group, mode = f27._wandb(CAMPAIGN)
    run_campaign(CAMPAIGN, RULES + group, dict(_cfg(SEED, STAGES), **mode), role_overrides=ROLE_OVERRIDES)
    f14._wait_campaign(CAMPAIGN)
    analyse()
    log_progress(f"F28 pilot campaign {CAMPAIGN} complete; pilot.json written")
