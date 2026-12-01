"""Pursuer win-rate matrices in the style of Roncero et al. (Fig. 3), from the self-play matchup DBs.

Roncero's definition: pursuer win = capture or evader out of bounds; evader win = timeout or pursuer out of bounds;
over all episodes. Our crash outcomes are counted with the matching out-of-bounds side (evader crash = pursuer win).
Our own `win_rate` (decisive episodes only) is not used here.
Generation convention differs by one: our evader generation j trained against pursuer generations <= j (so the
diagonal is "evader trained on this pursuer"); in Roncero's, neither oracle has seen the same generation.

    env -u PYTHONPATH .venv/bin/python experiments/thesis/winrate_vs_roncero/plot.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts/selfplay"))
from plot_winrate_matrix import load_matrix  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
PANELS = [  # (title, campaigns averaged)
    ("F8b: Roncero rules, plain\n3 m, 30 s, 3 seeds", [f"thesis-F8b-roncero-s{s}" for s in (0, 100, 200)]),
    ("F25: Roncero rules, plain\n2.2 m, 15 s, seed 0", ["thesis-F25-roncero-z22-15s-s0"]),
    ("F17: Roncero rules, est. + RLS\n3 m, 30 s, 3 seeds", [f"thesis-F17-roncero-acc-rls-s{s}" for s in (0, 100, 200)]),
    ("F24: V3b, est. + RLS\n2.2 m, 15 s, 3 seeds", [f"thesis-F24-v3b-hedge-acc-rls-s{s}" for s in (0, 100, 200)]),
]


def roncero_matrix(campaign):
    db = os.path.join(ROOT, "scripts/selfplay/outputs", campaign, "db")
    matchups = json.load(open(os.path.join(db, "matchups.json")))["matchups"]
    purs, evad, _, _ = load_matrix(db)
    mat = np.full((len(purs), len(evad)), np.nan)
    for i, p in enumerate(purs):
        for j, e in enumerate(evad):
            r = matchups.get(f"{p}|{e}")
            if r:
                o = r["outcomes"]
                mat[i, j] = o.get("capture", 0) + o.get("evader_oob", 0) + o.get("evader_crash", 0)
    return mat


def main():
    mats = {t: np.nanmean([roncero_matrix(c) for c in cs], axis=0) for t, cs in PANELS}
    fig, axs = plt.subplots(1, len(PANELS), figsize=(3.4 * len(PANELS), 4.0), sharey=True)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.85")
    for ax, (title, _) in zip(axs, PANELS):
        m = mats[title]
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
        n = m.shape[0]
        ax.set_xticks(range(0, n, 4), [str(k + 1) for k in range(0, n, 4)])
        ax.set_yticks(range(0, n, 4), [str(k + 1) for k in range(0, n, 4)])
        ax.set_xticks(np.arange(-.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which="minor", color="w", lw=0.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("Evader generation")
        ax.set_title(title, fontsize=9)
        i, j = np.indices(m.shape)
        ax.text(0.02, -0.32, f"diag {np.nanmean(m[(i == j) & (i > 0)]):.2f}   upper {np.nanmean(m[j > i]):.2f}   "
                f"lower {np.nanmean(m[i > j]):.2f}", transform=ax.transAxes, fontsize=8)
    axs[0].set_ylabel("Pursuer generation")
    fig.colorbar(im, ax=axs, orientation="horizontal", location="bottom", shrink=0.5, pad=0.28,
                 label="Pursuer win rate (Roncero definition)")
    path = os.path.join(OUT, "winrate_vs_roncero.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    json.dump({t: np.round(m, 4).tolist() for t, m in mats.items()}, open(os.path.join(OUT, "matrices.json"), "w"))
    print("saved", path)


if __name__ == "__main__":
    main()
