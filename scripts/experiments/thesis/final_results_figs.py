"""FINAL_RESULTS figures and numbers, based on saved F37 and D6 results (no new simulation runs).

- Historical F37 generalisation pools use stage-23 evaders only:
  legacy cross bank  = F25 / F33 / F35 / F39 / F36, own campaign excluded, equal weight per campaign;
  final set          = F23 / F24 / F27 / F25, own campaign excluded, equal weight per campaign;
  legacy common bank = for a pursuer of seed s, the same 10 other-seed opponents from the five legacy families,
                       equal weight per family.
- F37 amendment 5's uniform-arm cross-variant and cross-seed results, extended to B1 by amendment 6, are read from
  F37_final_eval/uniform_banks/results.json and plotted with the final set in chart 4; these banks are arm-specific.
- The legacy common bank remains the same 10 stage-23 opponents per seed.
- AMSPBH evaders (chart 5): stage-23 F25 evaders from the other two seeds (never the AMSPBH pursuer's own campaign).
- Estimator w/ RLS evaders (chart 6): stage-23 F36 evaders from the other two seeds.
- Chart 9: uniform and AMSPBH pursuers against F25 and the uniform-trained arms' stage-23 evaders.
- APF evader (chart 4 group, chart 7): scripted `apf_evader` (Sanchez Roncero et al. 2026; F37 amendment 3), one
  evaluation per pursuer (`evals/{cond}_s{seed}_apf.json`).
- Switch test unchanged (stage-25 final evaders). Failure-penalized time: among episodes alive at the switch, time from
  the switch to neutralisation (capture, evader crash or evader exit, as J); every other episode gets the remaining
  horizon (15 s minus the switch time). Mean over switch times, then directions, then seeds (as F37's post-switch J).

Writes experiments/thesis/final_results/{final_results.json, fig*.png, winrate_*.png}. Run from the repo root:
    env -u PYTHONPATH .venv/bin/python scripts/experiments/thesis/final_results_figs.py
To redraw only the published charts from the saved data, without touching the win matrices:
    env -u PYTHONPATH .venv/bin/python scripts/experiments/thesis/final_results_figs.py --charts-only --exclude-apf
To redraw only the combined win matrix:
    env -u PYTHONPATH .venv/bin/python -c 'from scripts.experiments.thesis.final_results_figs import winrate_combined; winrate_combined()'
To redraw only the GRU vs MLP generalisation chart:
    env -u PYTHONPATH .venv/bin/python -c 'from scripts.experiments.thesis.final_results_figs import chart_gru_mlp_generalisation; chart_gru_mlp_generalisation()'
"""

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
F37 = os.path.join(REPO, "experiments/thesis/F37_final_eval")
EV = os.path.join(F37, "evals")
OUT = os.path.join(REPO, "experiments/thesis/final_results")
SP = os.path.join(REPO, "scripts/selfplay/outputs")
SEEDS = (0, 100, 200)
CONDS = ("V2", "V1", "B2", "B1", "V3", "V2_frozen", "V1_live", "V1_full", "V2_full", "V2_uniform",
         "V1_uniform", "B2_uniform")
MAIN = ("V2_uniform", "V1_uniform", "B2_uniform", "B1")
NAMES = {
    "V2": "Estimator w/ RLS, Hedge",
    "V1": "Estimator w/o RLS, Hedge",
    "B2": "Plain, Hedge",
    "B1": "AMSPBH",
    "V2_uniform": "Estimator w/ RLS",
    "V1_uniform": "Estimator w/o RLS",
    "B2_uniform": "Plain",
}
COLORS = {
    "V2": "#E69F00",
    "V1": "#8BB3D5",
    "B2": "#66BFA3",
    "B1": "#7B4DA3",
    "V2_uniform": "#D55E00",
    "V1_uniform": "#2878B5",
    "B2_uniform": "#009E73",
}
D4 = os.path.join(REPO, "experiments/thesis/D4_hedge_uniform_floor")
CROSS_FAMILIES = ("F25", "F33", "F35", "F39", "F36")
OUTCOMES = ("capture", "evader_crash", "evader_oob", "pursuer_crash", "pursuer_oob", "timeout")
STEP_DT, MAX_STEPS = 0.02, 750
SWITCH_STEPS = (25, 50, 75, 100)
SWITCH_DIRECTIONS = ("f27_to_plain", "plain_to_f27")
WINRATE = {
    "V2": "thesis-F36-v7-est-rls",
    "V1": "thesis-F35-v7-est-fixed",
    "B2": "thesis-F33-v7-plain",
    "B1": "thesis-F25-roncero-z22-15s",
    "V2_uniform": "thesis-D4-hedge-g10",
    "V1_uniform": "thesis-D5-uniform-est-fixed",
    "B2_uniform": "thesis-D5-uniform-plain",
}


def _load(path):
    with open(path) as f:
        return json.load(f)


def _camp(opp):
    """'thesis-F36-v7-est-rls-s100/evader:s23' -> (campaign, family 'F36', seed 100, stage 23)."""
    camp, pol = opp.split("/")
    return camp, re.search(r"thesis-(F\d+)", camp).group(1), int(re.search(r"-s(\d+)$", camp).group(1)), \
        int(re.search(r":s(\d+)$", pol).group(1))


def _pool(cond, seed, group):
    """{opp id: matchup record} over all batches of a pool."""
    out = {}
    for p in sorted(os.listdir(EV)):
        if p.startswith(f"{cond}_s{seed}_{group}_batch") and p.endswith(".json") and not p.endswith("_opp.json"):
            out.update(_load(os.path.join(EV, p))["matchups"])
    return out


def _mean_by(records, key):
    """Equal weight per group: mean over groups of the mean J / outcome shares within the group."""
    by = {}
    for opp, m in records.items():
        by.setdefault(key(opp), []).append(m)
    j = float(np.mean([np.mean([m["neutralization_rate"] for m in v]) for v in by.values()]))
    cap = float(np.mean([np.mean([m["capture_rate"] for m in v]) for v in by.values()]))
    oc = {k: float(np.mean([np.mean([m["outcomes"][k] for m in v]) for v in by.values()])) for k in OUTCOMES}
    return {"j": j, "capture": cap, "outcomes": oc, "groups": len(by), "evaders": len(records)}


def pools(cond, seed):
    cross = {o: m for o, m in _pool(cond, seed, "cross").items() if _camp(o)[3] == 23}
    final = {o: m for o, m in _pool(cond, seed, "final").items() if _camp(o)[3] == 23}
    common = {o: m for o, m in cross.items() if _camp(o)[2] != seed}
    amspbh = {o: m for o, m in common.items() if _camp(o)[1] == "F25"}
    rls = {o: m for o, m in common.items() if _camp(o)[1] == "F36"}
    fams = {f: _mean_by({o: m for o, m in cross.items() if _camp(o)[1] == f}, lambda o: _camp(o)[0])
            for f in CROSS_FAMILIES}
    assert len(common) == 10 and len(amspbh) == 2 and len(rls) == 2, (cond, seed, len(common), len(amspbh), len(rls))
    return {"cross": _mean_by(cross, lambda o: _camp(o)[0]), "final": _mean_by(final, lambda o: _camp(o)[0]),
            "common": _mean_by(common, lambda o: _camp(o)[1]), "amspbh_evaders": _mean_by(amspbh, lambda o: _camp(o)[0]),
            "rls_evaders": _mean_by(rls, lambda o: _camp(o)[0]),
            "cross_by_family": {f: v["j"] for f, v in fams.items() if v is not None}}


def add_amspbh_outcomes(res):
    """Reconstruct chart-5 outcome rates from the same matchups as the saved J and capture."""
    for cond in MAIN:
        per = res[cond]["per_seed"]
        for seed in SEEDS:
            p = pools(cond, seed)["amspbh_evaders"]
            row = per[str(seed)]
            for pool_key, saved_key in (("j", "amspbh_evaders_j"), ("capture", "amspbh_evaders_capture")):
                if abs(p[pool_key] - row[saved_key]) > 1e-12:
                    raise ValueError(f"{cond} seed {seed}: saved {saved_key} differs from its source matchups")
            for outcome in ("evader_oob", "evader_crash", "timeout"):
                row[f"amspbh_evaders_{outcome}"] = p["outcomes"][outcome]
            row["amspbh_evaders_evader_fail"] = p["outcomes"]["evader_oob"] + p["outcomes"]["evader_crash"]
        for outcome in ("evader_oob", "evader_crash", "timeout", "evader_fail"):
            key = f"amspbh_evaders_{outcome}"
            res[cond]["mean"][key] = float(np.mean([per[str(seed)][key] for seed in SEEDS]))


def add_rls_evader_outcomes(res):
    """Reconstruct chart-6 rates from the other-seed F36 matchups."""
    for cond in MAIN:
        per = res[cond]["per_seed"]
        for seed in SEEDS:
            p = pools(cond, seed)["rls_evaders"]
            row = per[str(seed)]
            row["rls_evaders_j"] = p["j"]
            row["rls_evaders_capture"] = p["capture"]
            row["rls_evaders_timeout"] = p["outcomes"]["timeout"]
            row["rls_evaders_pursuer_fail"] = p["outcomes"]["pursuer_oob"] + p["outcomes"]["pursuer_crash"]
            row["rls_evaders_evader_fail"] = p["outcomes"]["evader_oob"] + p["outcomes"]["evader_crash"]
        for metric in ("j", "capture", "timeout", "pursuer_fail", "evader_fail"):
            key = f"rls_evaders_{metric}"
            res[cond]["mean"][key] = float(np.mean([per[str(seed)][key] for seed in SEEDS]))


def add_apf_outcomes(res):
    """Reconstruct chart-7 rates from the saved APF outcomes."""
    for cond in MAIN:
        per = res[cond]["per_seed"]
        for seed in SEEDS:
            row = per[str(seed)]
            outcomes = row["outcomes_apf"]
            row["apf_timeout"] = outcomes["timeout"]
            row["apf_evader_fail"] = outcomes["evader_oob"] + outcomes["evader_crash"]
        for metric in ("timeout", "evader_fail"):
            key = f"apf_{metric}"
            res[cond]["mean"][key] = float(np.mean([per[str(seed)][key] for seed in SEEDS]))


def switch_breakdown(cond, seed):
    """Post-switch metrics by time and direction, averaging the other dimension equally."""
    by_step = {step: [] for step in SWITCH_STEPS}
    by_direction = {}
    for d in SWITCH_DIRECTIONS:
        eps = torch.load(os.path.join(EV, f"{cond}_s{seed}_switch_{d}_episodes.pt"), map_location="cpu",
                         weights_only=False)["episodes"]
        steps = tuple(sorted(int(s) for s in torch.unique(eps["switch_step"]).tolist()))
        if steps != SWITCH_STEPS:
            raise ValueError(f"{cond} seed {seed} {d}: unexpected switch steps {steps}")
        values = []
        for step in SWITCH_STEPS:
            alive = (eps["switch_step"] == step) & (eps["episode_len"] > step)
            if not alive.any():
                raise ValueError(f"{cond} seed {seed} {d}: no episodes alive at switch step {step}")
            neut = (eps["capture"][alive] > 0.5) | (eps["opp_crash"][alive] > 0.5) | (eps["opp_out_of_bounds"][alive] > 0.5)
            t = torch.where(neut, (eps["episode_len"][alive] - step) * STEP_DT,
                            torch.full_like(eps["episode_len"][alive], (MAX_STEPS - step) * STEP_DT))
            value = (float(t.mean()), float(neut.float().mean()))
            by_step[step].append(value)
            values.append(value)
        by_direction[d] = {"failure_penalized_time_s": float(np.mean([x[0] for x in values])),
                           "post_switch_j": float(np.mean([x[1] for x in values]))}
    by_time = {step: {"failure_penalized_time_s": float(np.mean([x[0] for x in rows])),
                      "post_switch_j": float(np.mean([x[1] for x in rows]))}
               for step, rows in by_step.items()}
    return by_time, by_direction


def add_switch_breakdown(res):
    """Reconstruct split switch metrics and check their averages against the saved results."""
    for cond in MAIN:
        per = res[cond]["per_seed"]
        for seed in SEEDS:
            row = per[str(seed)]
            by_step, by_direction = switch_breakdown(cond, seed)
            for metric in ("post_switch_j", "failure_penalized_time_s"):
                average = float(np.mean([by_step[step][metric] for step in SWITCH_STEPS]))
                if abs(average - row[metric]) > 1e-9:
                    raise ValueError(f"{cond} seed {seed}: per-time {metric} differs from its saved average")
                for step in SWITCH_STEPS:
                    row[f"{metric}_at_{step}"] = by_step[step][metric]
                direction_average = float(np.mean([by_direction[d][metric] for d in SWITCH_DIRECTIONS]))
                if abs(direction_average - row[metric]) > 1e-9:
                    raise ValueError(f"{cond} seed {seed}: per-direction {metric} differs from its saved average")
                for d in SWITCH_DIRECTIONS:
                    row[f"{metric}_{d}"] = by_direction[d][metric]
        for metric in ("post_switch_j", "failure_penalized_time_s"):
            for step in SWITCH_STEPS:
                key = f"{metric}_at_{step}"
                res[cond]["mean"][key] = float(np.mean([per[str(seed)][key] for seed in SEEDS]))
            for d in SWITCH_DIRECTIONS:
                key = f"{metric}_{d}"
                res[cond]["mean"][key] = float(np.mean([per[str(seed)][key] for seed in SEEDS]))


def exploiter(cond, seed, rule):
    m = next(iter(_load(os.path.join(EV, f"{cond}_s{seed}_exploiter_{rule}.json"))["matchups"].values()))
    return {"j": float(m["neutralization_rate"]), "outcomes": {k: float(m["outcomes"][k]) for k in OUTCOMES}}


def apf(cond, seed):
    m = next(iter(_load(os.path.join(EV, f"{cond}_s{seed}_apf.json"))["matchups"].values()))
    return {"j": float(m["neutralization_rate"]), "capture": float(m["capture_rate"]),
            "outcomes": {k: float(m["outcomes"][k]) for k in OUTCOMES}}


def _switch_registered(cond, seed):
    """F37's registered switch metrics (post-switch J and capture, mean over directions and switch times), recomputed
    for conditions outside F37's results.json (amendment 4)."""
    js, caps = [], []
    for d in SWITCH_DIRECTIONS:
        eps = torch.load(os.path.join(EV, f"{cond}_s{seed}_switch_{d}_episodes.pt"), map_location="cpu",
                         weights_only=False)["episodes"]
        dj, dc = [], []
        for step in SWITCH_STEPS:
            alive = (eps["switch_step"] == step) & (eps["episode_len"] > step)
            cap = eps["capture"][alive] > 0.5
            dj.append(float((cap | (eps["opp_crash"][alive] > 0.5) | (eps["opp_out_of_bounds"][alive] > 0.5)).float().mean()))
            dc.append(float(cap.float().mean()))
        js.append(np.mean(dj))
        caps.append(np.mean(dc))
    return {"post_switch_j": float(np.mean(js)), "post_switch_capture": float(np.mean(caps))}


def analyse():
    reg = _load(os.path.join(F37, "results.json"))["per_seed"]
    res = {}
    for cond in CONDS:
        per = []
        for s in SEEDS:
            p = pools(cond, s)
            by_step, by_direction = switch_breakdown(cond, s)
            fpt = float(np.mean([by_step[step]["failure_penalized_time_s"] for step in SWITCH_STEPS]))
            psj = float(np.mean([by_step[step]["post_switch_j"] for step in SWITCH_STEPS]))
            r = reg[cond][str(s)] if cond in reg else _switch_registered(cond, s)
            assert abs(psj - r["post_switch_j"]) < 1e-9, (cond, s, psj, r["post_switch_j"])
            ex = {rule: exploiter(cond, s, rule) for rule in ("v7", "roncero")}
            ap = apf(cond, s)
            row = {"post_switch_j": r["post_switch_j"], "post_switch_capture": r["post_switch_capture"],
                        "failure_penalized_time_s": fpt,
                        "exploitability_thesis": 1 - ex["v7"]["j"], "exploitability_roncero": 1 - ex["roncero"]["j"],
                        "final_j": p["final"]["j"], "cross_j": p["cross"]["j"], "common_j": p["common"]["j"],
                        "amspbh_evaders_j": p["amspbh_evaders"]["j"],
                        "amspbh_evaders_capture": p["amspbh_evaders"]["capture"],
                        "amspbh_evaders_evader_oob": p["amspbh_evaders"]["outcomes"]["evader_oob"],
                        "amspbh_evaders_evader_crash": p["amspbh_evaders"]["outcomes"]["evader_crash"],
                        "amspbh_evaders_timeout": p["amspbh_evaders"]["outcomes"]["timeout"],
                        "amspbh_evaders_evader_fail": p["amspbh_evaders"]["outcomes"]["evader_oob"]
                        + p["amspbh_evaders"]["outcomes"]["evader_crash"],
                        "rls_evaders_j": p["rls_evaders"]["j"],
                        "rls_evaders_capture": p["rls_evaders"]["capture"],
                        "rls_evaders_timeout": p["rls_evaders"]["outcomes"]["timeout"],
                        "rls_evaders_pursuer_fail": p["rls_evaders"]["outcomes"]["pursuer_oob"]
                        + p["rls_evaders"]["outcomes"]["pursuer_crash"],
                        "rls_evaders_evader_fail": p["rls_evaders"]["outcomes"]["evader_oob"]
                        + p["rls_evaders"]["outcomes"]["evader_crash"],
                        "apf_j": ap["j"], "apf_capture": ap["capture"], "outcomes_apf": ap["outcomes"],
                        "apf_evader_oob": ap["outcomes"]["evader_oob"],
                        "apf_evader_crash": ap["outcomes"]["evader_crash"],
                        "apf_timeout": ap["outcomes"]["timeout"],
                        "apf_evader_fail": ap["outcomes"]["evader_oob"] + ap["outcomes"]["evader_crash"],
                        "outcomes_exploiter_thesis": ex["v7"]["outcomes"], "outcomes_common": p["common"]["outcomes"],
                        "cross_by_family": p["cross_by_family"]}
            for step in SWITCH_STEPS:
                for metric, value in by_step[step].items():
                    row[f"{metric}_at_{step}"] = value
            for direction, metrics in by_direction.items():
                for metric, value in metrics.items():
                    row[f"{metric}_{direction}"] = value
            per.append(row)
        mean = {}
        for k, v in per[0].items():
            if isinstance(v, dict):
                mean[k] = {kk: float(np.mean([x[k][kk] for x in per])) for kk in v}
            else:
                mean[k] = float(np.mean([x[k] for x in per]))
        res[cond] = {"mean": mean, "per_seed": dict(zip(map(str, SEEDS), per))}
    contrasts = {}
    for a, b in (("V2", "B2"), ("V1", "B2"), ("V2", "V1"), ("B2", "B1"), ("V2", "B1"), ("V1", "B1"), ("V3", "V1"),
                 ("V2", "V2_frozen"), ("V1_live", "V1"), ("V1_full", "V1"), ("V2_full", "V2"),
                 ("V2_uniform", "V2"), ("V1_uniform", "V1"), ("B2_uniform", "B2"),
                 ("V2_uniform", "V1_uniform"), ("V1_uniform", "B2_uniform"),
                 ("V2_uniform", "B2_uniform"), ("V2_uniform", "B1"), ("V1_uniform", "B1"),
                 ("B2_uniform", "B1")):
        contrasts[f"{a}-{b}"] = {}
        for k, v in res[a]["mean"].items():
            if isinstance(v, float):
                d = [res[a]["per_seed"][str(s)][k] - res[b]["per_seed"][str(s)][k] for s in SEEDS]
                contrasts[f"{a}-{b}"][k] = {"mean": float(np.mean(d)), "same_sign_all_seeds":
                                            bool(all(x > 0 for x in d) or all(x < 0 for x in d))}
    return {"conditions": res, "contrasts": contrasts}


# ------------------------------------------------------------------------------------------------------------ charts
def _style(ax, ylabel, ymax):
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, alpha=0.25)
    ax.set_axisbelow(True)


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _bar(ax, res, cond, key, x, width, hatch=None):
    values = [res[cond]["per_seed"][str(seed)][key] for seed in SEEDS]
    mean = res[cond]["mean"][key]
    ax.bar(x, mean, width=width, color=COLORS[cond], alpha=0.8, hatch=hatch,
           edgecolor="#222222" if hatch else "none", linewidth=0.5, zorder=2)
    ax.errorbar(x, mean, yerr=[[mean - min(values)], [max(values) - mean]],
                fmt="none", ecolor="#222222", elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)


def _note(fig, note):
    text = "Bars: mean of 3 seeds; whiskers: seed min-max."
    if note:
        text += " " + note
    fig.text(0.5, -0.02, textwrap.fill(text, 125), ha="center", va="top", fontsize=9)


def _light(color, amount=0.55):
    """Same hue as the pursuer color, blended toward white."""
    return tuple(v + (1 - v) * amount for v in matplotlib.colors.to_rgb(color))


def _barh(ax, res, cond, key, y, height, hatch=None):
    values = [res[cond]["per_seed"][str(seed)][key] for seed in SEEDS]
    mean = res[cond]["mean"][key]
    ax.barh(y, mean, height=height, color=COLORS[cond], alpha=0.8, hatch=hatch,
            edgecolor="#222222" if hatch else "none", linewidth=0.5, zorder=2)
    ax.errorbar(mean, y, xerr=[[mean - min(values)], [max(values) - mean]],
                fmt="none", ecolor="#222222", elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)


def chart_switch(res, key, title, xlabel, xmax, name, note, descending=True):
    """Horizontal bars, pursuers ordered top to bottom by their mean over both directions."""
    order = sorted(MAIN, key=lambda c: res[c]["mean"][key], reverse=descending)
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    for i, c in enumerate(order):
        for j, direction in enumerate(SWITCH_DIRECTIONS):
            _barh(ax, res, c, f"{key}_{direction}", i + (j - 0.5) * 0.27, 0.24, hatch="//" if j else None)
        ax.plot(res[c]["mean"][key], i, marker="D", markersize=9, markerfacecolor=_light(COLORS[c]),
                markeredgecolor="#222222", markeredgewidth=1.5, linestyle="none", zorder=4)
    ax.set_yticks(range(len(order)), [NAMES[c] for c in order])
    ax.set_ylabel("Pursuer")
    handles = [Patch(facecolor="#dddddd", edgecolor="#222222", label="Luring → Plain / AMSPBH"),
               Patch(facecolor="#dddddd", edgecolor="#222222", hatch="//", label="Plain / AMSPBH → Luring"),
               Line2D([], [], marker="D", markersize=8, markerfacecolor="#dddddd", markeredgecolor="#222222",
                      markeredgewidth=1.5, linestyle="none", label="Mean over both directions")]
    ax.legend(handles=handles, title="Switch direction", loc="lower center",
              bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
    ax.set_title(title, pad=45)
    _note(fig, note)
    _save(fig, name)


def chart_grouped(res, keys, groups, title, ylabel, ymax, fmt, name, note=None, width=7.6, conds=MAIN):
    fig, ax = plt.subplots(figsize=(max(10.5, width), 5.8), layout="constrained")
    ax.set_xlim(-0.5, len(groups) - 0.5)
    _style(ax, ylabel, ymax)
    for g, key in enumerate(keys):
        for i, c in enumerate(conds):
            _bar(ax, res, c, key, g + (i - (len(conds) - 1) / 2) * 0.18, 0.16)
    ax.set_xticks(range(len(groups)), groups)
    handles = [Patch(facecolor=COLORS[c], alpha=0.8, label=NAMES[c]) for c in conds]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9)
    ax.set_title(title, pad=35)
    _note(fig, note)
    _save(fig, name)


def chart_hedge_floor(c):
    """D3 ablation: (a) D4's screen over Hedge's uniform floor; (b) gamma 0.7 (F36) vs 1.0 on the F37 protocol."""
    d4 = _load(os.path.join(D4, "results.json"))
    fig, ax = plt.subplots(figsize=(10.5, 5.8), layout="constrained")
    _style(ax, "Neutralization rate J", 1.0)
    gammas = d4["gammas"]
    for i, g in enumerate(gammas):
        tag = f"g{round(g * 10):02d}"
        vals = [d4["per_seed"][tag][str(s)]["common_bank"] for s in SEEDS]
        mean = d4["mean"][tag]["common_bank"]
        color = COLORS["V2"] if g == 0.7 else COLORS["V2_uniform"] if g == 1.0 else "#9A9A9A"
        ax.bar(i, mean, width=0.6, color=color, alpha=0.8, zorder=2)
        ax.errorbar(i, mean, yerr=[[mean - min(vals)], [max(vals) - mean]], fmt="none", ecolor="#222222",
                    elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)
        ax.text(i, mean + 0.02 + (max(vals) - mean), f"{mean:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(gammas)), [f"γ = {g:.1f}" + (" (F36)" if g == 0.7 else "")
                                       for g in gammas])
    ax.set_title("Hedge uniform floor: screening against F25 / F33 evaders (↑)")
    _note(fig, "D4 screen: each stage-24 pursuer against the same 12 evaders (F25 and F33, 3 seeds, stages 23 and 25); "
               "equal weight per family. γ is the uniform share mixed into Hedge's opponent sampling for both roles.")
    _save(fig, "fig10_hedge_floor_screen.png")
    chart_grouped(c, ("post_switch_j", "final_j", "apf_j"),
                  ("Post-switch", "Final set", "APF evader"),
                  "Uniform sampling vs Hedge (γ = 0.7) on the full test protocol (↑)", "Neutralization rate J", 1.0,
                  "{:.3f}", "fig11_uniform_vs_hedge_j.png",
                  "Same estimator, RLS and training otherwise. Legacy cross/common-bank results are omitted; "
                  "the current arm-specific banks are shown in the generalization chart.",
                  width=12, conds=("V2", "V2_uniform"))
    chart_grouped(c, ("exploitability_thesis", "exploitability_roncero"),
                  ("Thesis-rule exploiter", "AMSPBH-rule exploiter"),
                  "Uniform sampling vs Hedge (γ = 0.7): exploitability (↓)", "Exploitability = 1 - J", 1.0,
                  "{:.3f}", "fig12_uniform_vs_hedge_exploitability.png",
                  "One exploiter per pursuer and rule, trained 100M frames against the frozen stage-24 pursuer.",
                  conds=("V2", "V2_uniform"))


def chart_amspbh(c):
    chart_grouped(c, ("amspbh_evaders_j", "amspbh_evaders_capture",
                      "amspbh_evaders_timeout", "amspbh_evaders_evader_fail"),
                  ("Neutralization rate J", "Capture", "Timeout", "Evader exit + crash"),
                  "Against AMSPBH evaders", "Rate", 1.0, "{:.3f}", "fig5_amspbh_evaders.png",
                  "Stage-23 AMSPBH evaders from the other two seeds. Exit + crash is the sum of event rates; "
                  "flags can co-occur. J is the union of capture, exit and crash.", width=12)


def chart_rls_evaders(c):
    chart_grouped(c, ("rls_evaders_j", "rls_evaders_capture", "rls_evaders_timeout", "rls_evaders_evader_fail"),
                  ("Neutralization rate J", "Capture", "Timeout", "Evader exit + crash"),
                  "Against Estimator w/ RLS evaders", "Rate", 1.0, "{:.3f}", "fig6_rls_evaders.png",
                  "Stage-23 F36 evaders from the other two seeds. Exit + crash is the sum of event rates; "
                  "flags can co-occur. J is the union of capture, exit and crash.", width=12)


def chart_evader_sources():
    path = os.path.join(F37, "uniform_banks", "results.json")
    bank_results = _load(path)["conditions"]
    pursuers = ("V2_uniform", "V1_uniform", "B2_uniform", "B1")
    sources = (
        ("thesis-F25-roncero-z22-15s-", "AMSPBH evaders (F25)", "B1"),
        ("thesis-D4-hedge-g10-", "Estimator w/ RLS evaders", "V2_uniform"),
        ("thesis-D5-uniform-est-fixed-", "Estimator w/o RLS evaders", "V1_uniform"),
        ("thesis-D5-uniform-plain-", "Plain evaders", "B2_uniform"),
    )
    fig, ax = plt.subplots(figsize=(12, 5.8), layout="constrained")
    _style(ax, "Neutralization rate J", 1.0)
    ax.set_xlim(-0.5, len(sources) - 0.5)
    for group_index, (prefix, _, own_variant_pursuer) in enumerate(sources):
        for cond_index, cond in enumerate(pursuers):
            x = group_index + (cond_index - (len(pursuers) - 1) / 2) * 0.19
            if cond == own_variant_pursuer:
                per_seed = []
                for seed in SEEDS:
                    source_means = bank_results[cond]["per_seed"][str(seed)]["cross_variant"]["source_means"]
                    assert not any(campaign.startswith(prefix) for campaign in source_means), (cond, seed, prefix)
                    per_seed.append(bank_results[cond]["per_seed"][str(seed)]["cross_seed"]["J"])
            else:
                per_seed = []
                for seed in SEEDS:
                    source_means = bank_results[cond]["per_seed"][str(seed)]["cross_variant"]["source_means"]
                    values = [metrics["J"] for campaign, metrics in source_means.items()
                              if campaign.startswith(prefix)]
                    assert len(values) == 3, (cond, seed, prefix, len(values))
                    per_seed.append(float(np.mean(values)))
            mean = float(np.mean(per_seed))
            ax.bar(x, mean, width=0.2, color=COLORS[cond], alpha=0.8, zorder=2)
            ax.errorbar(x, mean, yerr=[[mean - min(per_seed)], [max(per_seed) - mean]], fmt="none",
                        ecolor="#222222", elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)
    ax.set_xticks(range(len(sources)), [label for _, label, _ in sources])
    handles = [Patch(facecolor=COLORS[cond], alpha=0.8, label=NAMES[cond]) for cond in pursuers]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9)
    ax.set_title("Pursuer performance against current evader variants (↑)", pad=35)
    _note(fig, "Non-own-variant bars use cross-variant banks (3 source seeds); own-variant bars use cross-seed banks "
               "(the other 2 evader seeds per pursuer). Whiskers show pursuer-seed min-max.")
    _save(fig, "fig9_evader_sources.png")


def chart_generalisation(res):
    path = os.path.join(F37, "uniform_banks", "results.json")
    bank_results = _load(path)["conditions"]
    conds = ("V2_uniform", "V1_uniform", "B2_uniform", "B1")
    groups = ("Final set", "Cross-variant bank", "Cross-seed bank", "APF evader")
    bank_keys = (None, "cross_variant", "cross_seed", "apf")
    fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
    _style(ax, "Neutralization rate J", 1.0)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    for group_index, bank in enumerate(bank_keys):
        for cond_index, cond in enumerate(conds):
            x = group_index + (cond_index - (len(conds) - 1) / 2) * 0.19
            if bank is None:
                values = [res[cond]["per_seed"][str(seed)]["final_j"] for seed in SEEDS]
            elif bank == "apf":
                values = [res[cond]["per_seed"][str(seed)]["apf_j"] for seed in SEEDS]
            else:
                values = [bank_results[cond]["per_seed"][str(seed)][bank]["J"] for seed in SEEDS]
            mean = float(np.mean(values))
            ax.bar(x, mean, width=0.17, color=COLORS[cond], alpha=0.8, zorder=2)
            ax.errorbar(x, mean, yerr=[[mean - min(values)], [max(values) - mean]], fmt="none",
                        ecolor="#222222", elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)
    ax.set_xticks(range(len(groups)), groups)
    handles = [Patch(facecolor=COLORS[cond], alpha=0.8, label=NAMES[cond]) for cond in conds]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=9)
    ax.set_title("Generalization against the final set, current banks, and APF evader (↑)", pad=35)
    _note(fig, "Final set is shared across arms. Cross-variant excludes the pursuer's own variant; cross-seed uses "
               "the same arm's evaders from the other two seeds. Banks are arm-specific; APF is a scripted evader.")
    _save(fig, "fig4_generalisation.png")


def chart_gru_mlp_generalisation():
    mlp = _load(os.path.join(OUT, "final_results.json"))["conditions"]["V2_uniform"]
    mlp_banks = _load(os.path.join(F37, "uniform_banks", "results.json"))["conditions"]["V2_uniform"]
    gru = _load(os.path.join(REPO, "experiments/thesis/D6_uniform_gru_rls/results.json"))
    groups = (("Final set", None), ("Cross-variant bank", "cross_variant"),
              ("Cross-seed bank", "cross_seed"))
    arms = (("MLP + RLS", COLORS["V2_uniform"]), ("GRU + RLS", "#7B4DA3"))
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    _style(ax, "Neutralization rate J", 1.0)
    for i, (_, bank) in enumerate(groups):
        for j, (_, color) in enumerate(arms):
            if bank is None:
                arm = (mlp, gru)[j]
                values = [arm["per_seed"][str(seed)]["final_j"] for seed in SEEDS]
            else:
                arm = (mlp_banks, gru)[j]
                values = [arm["per_seed"][str(seed)][bank]["J"] for seed in SEEDS]
            avg = float(np.mean(values))
            x = i + (j - 0.5) * 0.29
            ax.bar(x, avg, width=0.25, color=color, alpha=0.8, zorder=2)
            ax.errorbar(x, avg, yerr=[[avg - min(values)], [max(values) - avg]], fmt="none",
                        ecolor="#222222", elinewidth=1.5, capsize=4, capthick=1.5, zorder=3)
    ax.set_xticks(range(len(groups)), [label for label, _ in groups])
    ax.legend(handles=[Patch(facecolor=color, alpha=0.8, label=label) for label, color in arms],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    ax.set_title("GRU vs MLP", pad=35)
    _note(fig, "Stage-24 pursuers; stage-23 evaders. Both arms use live RLS. "
               "The final set is shared; cross-variant and cross-seed banks differ by arm.")
    _save(fig, "fig_gru_mlp_generalisation.png")


def chart_apf(c):
    chart_grouped(c, ("apf_j", "apf_capture", "apf_timeout", "apf_evader_fail"),
                  ("Neutralization rate J", "Capture", "Timeout", "Evader exit + crash"),
                  "Against the APF evader", "Rate", 1.0, "{:.3f}", "fig7_apf_evader.png",
                  "Scripted artificial-potential-field evader (Sanchez Roncero et al. 2026), tracked without velocity "
                  "feed-forward and at a constant heading. Exit + crash sums event rates; flags can co-occur. "
                  "J is the union of capture, exit and crash.", width=12)


STAGE_METRICS = (("Neutralization rate J", lambda m: m["neutralization_rate"]),
                 ("Capture", lambda m: m["outcomes"]["capture"]),
                 ("Timeout", lambda m: m["outcomes"]["timeout"]))


def in_campaign_by_stage(cond, seed):
    """Final (stage-24) pursuer vs its own campaign's evaders of stages 1..23: {stage: matchup record}."""
    db = os.path.join(SP, f"{WINRATE[cond]}-s{seed}", "db")
    matchups = _load(os.path.join(db, "matchups.json"))["matchups"]
    rl = lambda f: sorted((p["id"] for p in _load(os.path.join(db, f))["policies"] if p["kind"] == "rl"),
                          key=lambda i: int(i.split(":s")[1]))
    final_pursuer, evaders = rl("pursuer_pool.json")[-1], rl("evader_pool.json")
    return {2 * k + 1: matchups[f"{final_pursuer}|{e}"] for k, e in enumerate(evaders[:12])}


def chart_stage_curves(name="fig8_by_evader_stage.png"):
    data = {c: {s: in_campaign_by_stage(c, s) for s in SEEDS} for c in MAIN}
    stages = sorted(data[MAIN[0]][0])
    assert stages == list(range(1, 24, 2)), stages
    fig, axes = plt.subplots(1, len(STAGE_METRICS), figsize=(14, 4.8), layout="constrained", sharex=True)
    for ax, (label, get) in zip(axes, STAGE_METRICS):
        for c in MAIN:
            vals = np.array([[get(data[c][s][st]) for st in stages] for s in SEEDS])
            ax.plot(stages, vals.mean(0), color=COLORS[c], lw=2, marker="o", ms=4, label=NAMES[c])
            ax.fill_between(stages, vals.min(0), vals.max(0), color=COLORS[c], alpha=0.15, lw=0)
        _style(ax, label, 1.0)
        ax.set_title(label)
        ax.set_xticks(stages[::2] + [stages[-1]] if stages[-1] not in stages[::2] else stages[::2])
        ax.set_xlabel("Evader stage")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, fontsize=9)
    fig.text(0.5, -0.02, textwrap.fill("Lines: mean of 3 seeds; bands: seed min-max. Each "
                                       "campaign's final stage-24 pursuer against its own campaign's evaders "
                                       "(in-campaign evaluation, so the evader sets differ by campaign).", 140),
             ha="center", va="top", fontsize=9)
    _save(fig, name)


def charts(res, include_apf=True):
    c = res["conditions"]
    chart_switch(c, "post_switch_j", "Switch test: post-switch neutralization rate (↑)",
                 "Post-switch neutralization rate", 1.0,
                 "fig1_post_switch_j.png",
                 "Pursuers ordered by their mean over both directions, highest first. Each direction averages the four "
                 "switch times among episodes alive at the switch. AMSPBH uses its own evader instead of Plain's.")
    chart_switch(c, "failure_penalized_time_s", "Switch test: failure-penalized time (↓)",
                 "Time after the switch (s)", 15.0, "fig2_failure_penalized_time.png",
                 "Each direction averages the four switch times; episodes not neutralized count the remaining horizon "
                 "(15 s minus switch time). Pursuers ordered by their mean over both directions, shortest (best) first.",
                 descending=False)
    chart_grouped(c, ("exploitability_thesis", "exploitability_roncero"),
                  ("Thesis-rule exploiter", "AMSPBH-rule exploiter"),
                  "Exploitability against a fresh exploiter (↓)", "Exploitability = 1 - J", 1.0,
                  "{:.3f}", "fig3_exploitability.png",
                  "One exploiter per pursuer and rule, trained 100M frames against the frozen stage-24 pursuer.")
    chart_generalisation(c)
    chart_gru_mlp_generalisation()
    chart_amspbh(c)
    chart_rls_evaders(c)
    chart_stage_curves()
    if include_apf:
        chart_apf(c)
    chart_evader_sources()
    if "V2_uniform" in c:
        chart_hedge_floor(c)


def winrate():
    for cond, camp in WINRATE.items():
        dbs = [os.path.join(SP, f"{camp}-s{s}", "db") for s in SEEDS]
        subprocess.run([sys.executable, os.path.join(REPO, "scripts/selfplay/plot_winrate_matrix.py"), "--db", *dbs,
                        "--out", os.path.join(OUT, f"winrate_{cond}_{NAMES[cond].replace(' ', '_').replace('/', '')}.png"),
                        "--no-cell-values"],
                       check=True)
    winrate_combined()
    winrate_combined(("V2", "V1", "B2", "B1"), "winrate_hedge_combined.png")
    winrate_combined(("V2", "V2_uniform"), "winrate_uniform_vs_hedge.png")


def winrate_combined(conds=MAIN, name="winrate_combined.png"):
    sys.path.insert(0, os.path.join(REPO, "scripts/selfplay"))
    from plot_winrate_matrix import load_mean_matrix

    fig, axes = plt.subplots(1, len(conds), figsize=(5.5 * len(conds), 6), layout="constrained")
    for ax, cond in zip(axes, conds):
        dbs = [os.path.join(SP, f"{WINRATE[cond]}-s{s}", "db") for s in SEEDS]
        purs, evad, mat, _ = load_mean_matrix(dbs)
        im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="equal")
        for i, j in np.argwhere(np.isnan(mat)):
            ax.text(j, i, "-", ha="center", va="center", color="gray", fontsize=8)
        ax.set_title(NAMES[cond])
        ax.set_xticks(range(len(evad)), [f"e{i + 1}" for i in range(len(evad))], rotation=45, ha="right")
        ax.set_yticks(range(len(purs)), [f"p{i + 1}" for i in range(len(purs))])
        ax.set_xlabel("Evader generation")
    axes[0].set_ylabel("Pursuer generation")
    fig.colorbar(im, ax=axes, label="Neutralization rate J", shrink=0.85)
    _save(fig, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--charts-only", action="store_true", help="Redraw from saved final_results.json; skip matrices.")
    parser.add_argument("--exclude-apf", action="store_true", help="Exclude APF from the generalisation chart.")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.charts_only:
        res = _load(os.path.join(OUT, "final_results.json"))
        add_amspbh_outcomes(res["conditions"])
        add_rls_evader_outcomes(res["conditions"])
        add_apf_outcomes(res["conditions"])
        add_switch_breakdown(res["conditions"])
    else:
        res = analyse()
        with open(os.path.join(OUT, "final_results.json"), "w") as f:
            json.dump(res, f, indent=1)
    charts(res, include_apf=not args.exclude_apf)
    if not args.charts_only:
        winrate()
    c = res["conditions"]
    keys = ("post_switch_j", "failure_penalized_time_s", "exploitability_thesis", "exploitability_roncero", "final_j",
            "cross_j", "common_j", "amspbh_evaders_j", "amspbh_evaders_capture")
    print("cond      " + " ".join(f"{k[:14]:>14}" for k in keys))
    for cond in CONDS:
        print(f"{cond:9} " + " ".join(f"{c[cond]['mean'][k]:14.3f}" for k in keys))


if __name__ == "__main__":
    main()
