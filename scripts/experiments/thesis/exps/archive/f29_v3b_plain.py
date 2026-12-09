"""F29: plain-observation self-play under V3b rules (research plan F29). F24's setup without the learned acceleration
estimator and RLS, seed 0, 26 stages; its in-campaign win-rate matrix is compared with F24 seed 0's. Training plus
matrix analysis only."""

import json
import os
import sys

import numpy as np

import common
from common import OUT, log_progress
from f2_final import run_campaign
import f14_generalization_sp as f14
import f24_v3_hedge as f24
import f27_v4_nobounds as f27

sys.path.insert(0, os.path.join(common.REPO, "scripts/selfplay"))
from plot_winrate_matrix import load_matrix  # noqa: E402

F29 = os.path.join(OUT, "F29_v3b_plain")
TASK = f24.TASK                     # PursuitEvasionV3b
SEED = 0
STAGES = f24.STAGES                 # 26
CAMPAIGN = "thesis-F29-v3b-hedge-plain-s0"
SMOKE = "thesis-F29-smoke-v3b-plain"
CONTROL = f24.CAMPAIGNS[0]          # F24 seed 0 (same rules, seed and schedule; estimator + RLS)
RULES = f24.V3_RULES


def _cfg(seed, stages):
    return f24._cfg(seed, stages)


def _smoke():
    run_campaign(SMOKE, RULES, _cfg(SEED, 2), smoke_stages=2)
    f14._wait_campaign(SMOKE)
    common.CAMPAIGNS[SMOKE] = SMOKE
    for role in ("pursuer", "evader"):
        if not common.rl_policies(SMOKE, role):
            raise RuntimeError(f"F29 smoke produced no {role} policy")
    log_progress("F29 plain v3b two-role training smoke passed")


def win_matrix(campaign):
    """Pursuer win rate with Roncero's definition (capture, evader crash or evader OOB; all episodes)."""
    db = os.path.join(common.SELFPLAY_OUT, campaign, "db")
    win = load_matrix(db, "neutralization_rate")[2]
    i, j = np.indices(win.shape)
    return {"campaign": campaign, "pursuer_win_roncero": np.round(win, 4).tolist(),
            "diag": float(np.nanmean(win[(i == j) & (i > 0)])), "upper": float(np.nanmean(win[j > i])),
            "lower": float(np.nanmean(win[i > j]))}


def analyse():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {"plain": win_matrix(CAMPAIGN), "f24_s0": win_matrix(CONTROL)}
    common.save_json(os.path.join(F29, "matrices.json"), out)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 4.2), sharey=True)
    for ax, (key, title) in zip(axs, (("f24_s0", "F24 s0: V3b, est. + RLS"), ("plain", "F29 s0: V3b, plain"))):
        m = np.array(out[key]["pursuer_win_roncero"], dtype=float)
        im = ax.imshow(m, cmap="RdBu", vmin=0, vmax=1)
        ax.set_title(f"{title}\ndiag {out[key]['diag']:.2f}  upper {out[key]['upper']:.2f}  "
                     f"lower {out[key]['lower']:.2f}", fontsize=9)
        ax.set_xlabel("Evader generation")
    axs[0].set_ylabel("Pursuer generation")
    fig.colorbar(im, ax=axs, orientation="horizontal", shrink=0.5, label="Pursuer win rate (Roncero definition)")
    fig.savefig(os.path.join(F29, "winrate_f29_vs_f24.png"), dpi=130, bbox_inches="tight")
    return out


def run_f29(args):
    os.makedirs(F29, exist_ok=True)
    _smoke()
    if args.smoke:
        return
    group, mode = f27._wandb(CAMPAIGN)
    run_campaign(CAMPAIGN, RULES + group, dict(_cfg(SEED, STAGES), **mode))
    f14._wait_campaign(CAMPAIGN)
    analyse()
    log_progress(f"F29 campaign {CAMPAIGN} complete; matrices.json written")
