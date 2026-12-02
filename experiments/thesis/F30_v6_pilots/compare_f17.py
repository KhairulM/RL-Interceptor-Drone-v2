"""F30 follow-up (user, 2026-12-02): V6b's 6x6 win matrix vs Roncero's rules + estimator + RLS (F17), first 6
generations per role. Roncero's win definition (capture | evader OOB | evader crash); rows = pursuer generation.
F17 differs in arena/horizon (3.0 m ceiling, 30 s) as well as rules. V5 (F28) and V6a are tabulated for context.

    env -u PYTHONPATH .venv/bin/python experiments/thesis/F30_v6_pilots/compare_f17.py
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
GENS = 6
KEYS = ("win", "timeout", "pursuer_oob", "evader_oob", "capture", "evader_crash", "pursuer_crash")
ARMS = {  # label -> campaigns averaged
    "F17 Roncero + est. + RLS (3 m, 30 s, 3 seeds)": [f"thesis-F17-roncero-acc-rls-s{s}" for s in (0, 100, 200)],
    "F17 seed 0": ["thesis-F17-roncero-acc-rls-s0"],
    "F30 V6b (2.2 m, 15 s, seed 0)": ["thesis-F30-v6b-surv10-hedge-acc-rls-s0"],
    "F30 V6a (seed 0)": ["thesis-F30-v6a-oobneutral-hedge-acc-rls-s0"],
    "F28 V5 (seed 0)": ["thesis-F28-v5-surv05-hedge-acc-rls-s0"],
}
PLOTTED = list(ARMS)[:3]


def _rl_ids(db, role):
    pool = json.load(open(os.path.join(db, f"{role}_pool.json")))["policies"]
    return sorted((p["id"] for p in pool if p["kind"] == "rl"), key=lambda i: int(i.split(":s")[1]))[:GENS]


def matrices(campaign):
    db = os.path.join(SP, campaign, "db")
    matchups = json.load(open(os.path.join(db, "matchups.json")))["matchups"]
    purs, evad = _rl_ids(db, "pursuer"), _rl_ids(db, "evader")
    assert len(purs) == len(evad) == GENS, campaign
    m = {k: np.full((GENS, GENS), np.nan) for k in KEYS}
    for i, p in enumerate(purs):
        for j, e in enumerate(evad):
            r = matchups.get(f"{p}|{e}")
            if r:
                o = r["outcomes"]
                for k in KEYS[1:]:
                    m[k][i, j] = o.get(k, 0)
                m["win"][i, j] = o.get("capture", 0) + o.get("evader_oob", 0) + o.get("evader_crash", 0)
    return m


def summary(m):
    rows, cols = np.indices(m["win"].shape)
    d = lambda a, s=slice(1, GENS): float(np.nanmean(np.diag(a)[s]))  # noqa: E731  (gen 1 diag excluded)
    return {"diag_gen2_6": d(m["win"]), "diag_gen4_6": d(m["win"], slice(3, GENS)),
            "upper": float(np.nanmean(m["win"][cols > rows])), "lower": float(np.nanmean(m["win"][rows > cols])),
            **{f"diag_gen4_6_{k}": d(m[k], slice(3, GENS)) for k in KEYS[1:]},
            "diag": np.round(np.diag(m["win"]), 3).tolist(), "matrix": np.round(m["win"], 3).tolist()}


def main():
    mats = {lab: {k: np.nanmean([matrices(c)[k] for c in cs], axis=0) for k in KEYS} for lab, cs in ARMS.items()}
    out = {lab: summary(m) for lab, m in mats.items()}
    json.dump(out, open(os.path.join(OUT, "compare_f17.json"), "w"), indent=1)
    fig, axs = plt.subplots(1, len(PLOTTED), figsize=(3.6 * len(PLOTTED), 4.2), sharey=True)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.85")
    for ax, lab in zip(axs, PLOTTED):
        w = mats[lab]["win"]
        im = ax.imshow(w, cmap=cmap, vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(w):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if abs(v - .5) > .3 else "k")
        ax.set_xticks(range(GENS), [str(k + 1) for k in range(GENS)])
        ax.set_yticks(range(GENS), [str(k + 1) for k in range(GENS)])
        ax.set_xlabel("Evader generation")
        ax.set_title(lab.replace(" (", "\n("), fontsize=9)
        s = out[lab]
        ax.text(0.0, -0.42, f"diag(2-6) {s['diag_gen2_6']:.2f}  diag(4-6) {s['diag_gen4_6']:.2f}\n"
                f"upper {s['upper']:.2f}  lower {s['lower']:.2f}", transform=ax.transAxes, fontsize=8)
    axs[0].set_ylabel("Pursuer generation")
    fig.colorbar(im, ax=axs, orientation="horizontal", location="bottom", shrink=0.5, pad=0.42,
                 label="Pursuer win rate (Roncero definition)")
    fig.savefig(os.path.join(OUT, "compare_f17.png"), dpi=130, bbox_inches="tight")
    for lab, s in out.items():
        print(lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "matrix"})


if __name__ == "__main__":
    main()
