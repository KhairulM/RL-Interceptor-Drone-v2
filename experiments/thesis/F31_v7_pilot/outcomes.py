"""F31 episode-outcome breakdown (user request 2026-12-02; descriptive). The in-campaign DB stores per-matchup outcome
counts over all deterministic evaluation episodes, not per-episode records; this tabulates them for every RL pursuer x
RL evader cell (generations 1-6) and for RL agents vs the scripted opponents, with V6b (F30) beside it for reference.

    env -u PYTHONPATH .venv/bin/python experiments/thesis/F31_v7_pilot/outcomes.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SP = os.path.join(ROOT, "scripts/selfplay/outputs")
OUT = os.path.dirname(os.path.abspath(__file__))
ENDS = ("capture", "evader_crash", "evader_oob", "timeout", "pursuer_oob", "pursuer_crash")
COLORS = ("#1f4e9c", "#5b8fd6", "#a9c6ef", "#bbbbbb", "#f0a35e", "#c4482d")   # pursuer wins blue, evader wins orange
CAMPAIGNS = {"V7 (F31, survival 1.25)": "thesis-F31-v7-surv125-hedge-acc-rls-s0",
             "V6b (F30, survival 1.0)": "thesis-F30-v6b-surv10-hedge-acc-rls-s0"}


def _rl(db, role):
    pool = json.load(open(os.path.join(db, f"{role}_pool.json")))["policies"]
    return sorted((p["id"] for p in pool if p["kind"] == "rl"), key=lambda i: int(i.split(":s")[1]))[:6]


def table(campaign):
    db = os.path.join(SP, campaign, "db")
    mu = json.load(open(os.path.join(db, "matchups.json")))["matchups"]
    purs, evs = _rl(db, "pursuer"), _rl(db, "evader")
    rows = []
    for key, r in mu.items():
        p, e = key.split("|")
        pg = purs.index(p) + 1 if p in purs else p.split(":")[1]
        eg = evs.index(e) + 1 if e in evs else e.split(":")[1]
        o = r["outcome_counts"]
        rows.append({"pursuer": pg, "evader": eg, "eval_role": r["eval_role"], "episodes": r["episodes"],
                     **{k: o.get(k, 0) / r["episodes"] for k in ENDS},
                     "episode_s": r["avg_episode_time"], "capture_s": r.get("avg_time_to_capture"),
                     "min_dist_m": r["avg_min_distance"]})
    return rows


def main():
    res = {lab: table(c) for lab, c in CAMPAIGNS.items()}
    json.dump(res, open(os.path.join(OUT, "outcomes.json"), "w"), indent=1)
    fig, axs = plt.subplots(len(res), 1, figsize=(13, 3.4 * len(res)), sharex=True)
    for ax, (lab, rows) in zip(axs, res.items()):
        cells = sorted((r for r in rows if isinstance(r["pursuer"], int) and isinstance(r["evader"], int)),
                       key=lambda r: (r["evader"], r["pursuer"]))
        x = np.arange(len(cells))
        bottom = np.zeros(len(cells))
        for k, col in zip(ENDS, COLORS):
            v = np.array([r[k] for r in cells])
            ax.bar(x, v, bottom=bottom, color=col, width=0.85, label=k)
            bottom += v
        for i, r in enumerate(cells):
            if r["pursuer"] == r["evader"]:
                ax.annotate("diag", (i, 1.01), ha="center", fontsize=7)
        ax.set_xticks(x, [f"P{r['pursuer']}\nE{r['evader']}" for r in cells], fontsize=7)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("fraction of episodes")
        ax.set_title(lab + ": every RL pursuer x RL evader matchup, grouped by evader generation", fontsize=10)
    axs[0].legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    fig.savefig(os.path.join(OUT, "outcomes.png"), dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
