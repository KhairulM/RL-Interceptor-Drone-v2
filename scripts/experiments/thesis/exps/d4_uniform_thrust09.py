"""One additional uniform-sampled, estimator+RLS self-play campaign at thrust ratio 0.9."""

import os

from omegaconf import OmegaConf

import f39_gru_sp as f39
from common import REPO, THESIS_TASK, log_progress, run_campaign, wait_campaign

SEED = 300
SMOKE = "thesis-D4-uniform-t09-est-rls-smoke-s300"
CAMPAIGN = "thesis-D4-uniform-t09-est-rls-s300"
CRAZYFLIE_CFG = os.path.join(REPO, "omni_drones/robots/assets/usd/crazyflie.yaml")


def _check_thrust_ratio():
    cfg = OmegaConf.load(CRAZYFLIE_CFG)
    ratio = float(cfg.max_thrust_ratio)
    if ratio != 0.9:
        raise RuntimeError(
            f"Expected Crazyflie max_thrust_ratio=0.9 in {CRAZYFLIE_CFG}, got {ratio}"
        )
    log_progress(f"verified Crazyflie max_thrust_ratio={ratio} from {CRAZYFLIE_CFG}")


def run_d4_uniform_thrust09(args):
    _check_thrust_ratio()
    overrides = f39.f36_overrides()
    run_campaign(
        SMOKE,
        THESIS_TASK,
        SEED,
        role_overrides=overrides,
        smoke_stages=2,
        campaign_overrides={"hedge_gamma": 1.0},
    )
    wait_campaign(SMOKE)
    log_progress("D4 thrust-ratio 0.9 two-role smoke passed")
    if args.smoke:
        return

    run_campaign(
        CAMPAIGN,
        THESIS_TASK,
        SEED,
        role_overrides=overrides,
        campaign_overrides={"hedge_gamma": 1.0},
    )
    wait_campaign(CAMPAIGN)
    log_progress(f"D4 uniform thrust-ratio 0.9 campaign complete: {CAMPAIGN}")
