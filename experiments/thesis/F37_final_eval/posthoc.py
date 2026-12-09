"""Post-hoc analysis of F36 (V2 campaigns) and F37 (final evaluation); descriptive, not pre-registered, no new runs.

Writes posthoc.json and posthoc.md next to this file. Run from the repo root:
    env -u PYTHONPATH .venv/bin/python experiments/thesis/F37_final_eval/posthoc.py

1. In-campaign curves (B2 = F33, V1 = F35, V3 = F39, V2 = F36): pursuer stage k vs the newest evader (stage k - 1), and
   the next evader (stage k + 1, trained against it) vs pursuer stage k; the stage-24 pursuer vs evaders 1-11.
2. In-training estimator error (`train/stats.adapt_pred_err`, last 10 logged values per pursuer stage).
3. F37 outcome breakdown against each exploiter and in each pool.
4. F37 switch test per direction, with the fixed control of the second evader.
5. F37 cross-campaign bank split by the evader's source arm.
6. Cross-bank contrasts on a common bank: F37 drops only the pursuer's own campaign, so arms face different banks.
"""

import json
import os
import re

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
F37 = os.path.join(REPO, "experiments/thesis/F37_final_eval")
EV = os.path.join(F37, "evals")
SP = os.path.join(REPO, "scripts/selfplay/outputs")
SEEDS = (0, 100, 200)
CAMPAIGNS = {"B2": "thesis-F33-v7-plain-s{}", "V1": "thesis-F35-v7-est-fixed-s{}", "V3": "thesis-F39-v7-est-gru-s{}",
             "V2": "thesis-F36-v7-est-rls-s{}"}
CONDS = ("B1", "B2", "V1", "V3", "V2", "V2_frozen", "V1_full", "V2_full", "V1_live")
FAMILY = {"F25": "B1", "F33": "B2", "F35": "V1", "F39": "V3", "F36": "V2"}
OUTCOMES = ("capture", "evader_crash", "evader_oob", "pursuer_crash", "pursuer_oob", "timeout")
LATE = range(14, 25, 2)


def _load(path):
    with open(path) as f:
        return json.load(f)


def _j(o):
    return o["capture"] + o["evader_crash"] + o["evader_oob"]


# ------------------------------------------------------------------------------------------------ 1. in-campaign curves
def campaign_curve(campaign):
    db = os.path.join(SP, campaign, "db")
    ids = {}
    for role in ("pursuer", "evader"):
        for p in _load(os.path.join(db, f"{role}_pool.json"))["policies"]:
            if p["kind"] == "rl":
                ids[(role, p["metadata"]["stage"])] = p["id"]
    m = _load(os.path.join(db, "matchups.json"))["matchups"]

    def rec(ps, es):
        r = m.get(f"{ids[('pursuer', ps)]}|{ids[('evader', es)]}")
        return None if r is None else r["outcomes"]

    rows = {}
    for ps in range(2, 25, 2):
        new, nxt = rec(ps, ps - 1), rec(ps, ps + 1)
        rows[ps] = {"newest_j": _j(new), "newest_timeout": new["timeout"], "newest_pursuer_oob": new["pursuer_oob"],
                    "next_j": None if nxt is None else _j(nxt),
                    "next_timeout": None if nxt is None else nxt["timeout"]}
    early = [rec(24, es) for es in range(1, 12, 2)]
    early = [_j(o) for o in early if o is not None]
    return {"stages": rows,
            "late_newest_j": float(np.mean([rows[s]["newest_j"] for s in LATE])),
            "late_newest_timeout": float(np.mean([rows[s]["newest_timeout"] for s in LATE])),
            "late_next_j": float(np.mean([rows[s]["next_j"] for s in LATE if rows[s]["next_j"] is not None])),
            "final_newest_j": rows[24]["newest_j"], "final_next_j": rows[24]["next_j"],
            "stage24_vs_early_evaders_j": float(np.mean(early))}


# ---------------------------------------------------------------------------------------- 2. in-training estimator error
def train_errors(campaign):
    """Mean of the last 10 logged `adapt_pred_err` values in each pursuer training stage."""
    stage, out = None, {}
    with open(os.path.join(SP, f"{campaign}_log.txt"), errors="replace") as f:
        for line in f:
            if "Passing the following args" in line:
                s = re.search(r"'stage=(\d+)'", line)
                stage = int(s.group(1)) if ("'mode=train'" in line and "'task.role=pursuer'" in line and s) else None
            elif stage is not None and line.startswith("train/stats.adapt_pred_err:"):
                out.setdefault(stage, []).append(float(line.split(":")[1]))
    return {s: float(np.mean(v[-10:])) for s, v in sorted(out.items())}


# --------------------------------------------------------------------------------------------------- 3. F37 outcomes
def _single(cond, seed, test):
    return next(iter(_load(os.path.join(EV, f"{cond}_s{seed}_{test}.json"))["matchups"].values()))["outcomes"]


def _pool_outcomes(cond, seed, group):
    """Outcome shares over a pool, equal weight per source campaign (as F37's J)."""
    by = {}
    for p in sorted(os.listdir(EV)):
        if p.startswith(f"{cond}_s{seed}_{group}_batch") and p.endswith(".json") and not p.endswith("_opp.json"):
            for opp, r in _load(os.path.join(EV, p))["matchups"].items():
                by.setdefault(opp.split("/")[0], []).append([r["outcomes"][k] for k in OUTCOMES])
    return dict(zip(OUTCOMES, np.mean([np.mean(v, axis=0) for v in by.values()], axis=0).tolist())), by


def outcome_table():
    out = {}
    for cond in CONDS:
        owner = cond if cond in ("B1", "B2", "V1", "V3", "V2") else cond[:2]
        out[cond] = {}
        for test in ("exploiter_v7", "exploiter_roncero", "cross", "final"):
            rows = [(_single(cond, s, test) if test.startswith("exploiter") else _pool_outcomes(cond, s, test)[0])
                    for s in SEEDS]
            out[cond][test] = {k: float(np.mean([r[k] for r in rows])) for k in OUTCOMES}
            out[cond][test]["per_seed_j"] = [_j(r) for r in rows]
        out[cond]["exploiter_owner"] = owner
    return out


# -------------------------------------------------------------------------------------------------- 4. switch per direction
def _switch_dir(cond, seed, direction):
    path = os.path.join(EV, f"{cond}_s{seed}_switch_{direction}")
    eps = torch.load(path + "_episodes.pt", map_location="cpu", weights_only=False)["episodes"]
    shares = {k: [] for k in ("j", "capture", "pursuer_oob", "timeout")}
    for step in sorted(int(s) for s in torch.unique(eps["switch_step"]).tolist()):
        alive = (eps["switch_step"] == step) & (eps["episode_len"] > step)
        if not bool(alive.any()):
            continue
        cap = eps["capture"][alive] > 0.5
        neut = cap | (eps["opp_crash"][alive] > 0.5) | (eps["opp_out_of_bounds"][alive] > 0.5)
        shares["j"].append(float(neut.float().mean()))
        shares["capture"].append(float(cap.float().mean()))
        shares["pursuer_oob"].append(float((eps["out_of_bounds"][alive] > 0.5).float().mean()))
        shares["timeout"].append(float((eps["timeout"][alive] > 0.5).float().mean()))
    return {k: float(np.mean(v)) for k, v in shares.items()}


def switch_table():
    out = {}
    for cond in CONDS:
        out[cond] = {}
        for direction, second in (("f27_to_plain", "plain"), ("plain_to_f27", "f27")):
            rows = [_switch_dir(cond, s, direction) for s in SEEDS]
            fixed = [_j(_single(cond, s, f"fixed_{second}")) for s in SEEDS]
            out[cond][direction] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            out[cond][direction]["per_seed_j"] = [r["j"] for r in rows]
            out[cond][direction]["fixed_second_j"] = float(np.mean(fixed))
            out[cond][direction]["fixed_second_per_seed"] = fixed
    return out


# ------------------------------------------------------------------------------------------ 5. cross bank by source arm
def cross_by_family():
    out = {}
    for cond in CONDS:
        per_seed = {f: [] for f in FAMILY.values()}
        for s in SEEDS:
            by = _pool_outcomes(cond, s, "cross")[1]
            fam = {}
            for camp, rows in by.items():
                f = FAMILY[re.search(r"thesis-(F\d+)", camp).group(1)]
                fam.setdefault(f, []).append(float(np.mean([_j(dict(zip(OUTCOMES, r))) for r in rows])))
            for f in per_seed:
                per_seed[f].append(float(np.mean(fam[f])) if f in fam else None)
        out[cond] = {f: {"mean": float(np.mean([x for x in v if x is not None])), "per_seed": v}
                     for f, v in per_seed.items()}
    return out


CONTRASTS = [("V2", "B2"), ("V2", "V1"), ("V2", "V2_frozen"), ("B2", "B1"), ("V3", "V1"), ("V1", "B2"),
             ("V1_full", "V1"), ("V2_full", "V2"), ("V1_live", "V1"), ("V2", "V1_live")]


def _family(cond):
    return cond.split("_")[0]


def common_bank(fam):
    """Paired cross-bank contrasts on the evader families of neither compared arm (F37's banks differ per arm)."""
    out = {}
    for a, b in CONTRASTS:
        keep = [f for f in FAMILY.values() if f not in (_family(a), _family(b))]
        ja = [np.mean([fam[a][f]["per_seed"][i] for f in keep]) for i in range(len(SEEDS))]
        jb = [np.mean([fam[b][f]["per_seed"][i] for f in keep]) for i in range(len(SEEDS))]
        d = [float(x - y) for x, y in zip(ja, jb)]
        out[f"{a}-{b}"] = {"families": keep, "mean": float(np.mean(d)), "per_seed": d}
    return out


# --------------------------------------------------------------------------------------------------------------- report
def _ps(v):
    return " / ".join("-" if x is None else f"{x:.2f}" for x in v)


def report(res):
    L = ["# F36 / F37 post-hoc analysis (descriptive; not pre-registered; 0.10 m; 3 seeds)", "",
         "Generated by `posthoc.py`. Values are means over seeds 0 / 100 / 200 unless shown per seed.", "",
         "## 1. In-campaign curves", "",
         "newest = pursuer stage k vs evader stage k - 1 (after training against it); next = evader stage k + 1 "
         "(trained against pursuer k) vs pursuer k. Late = pursuer stages 14-24.", "",
         "| arm | late newest J | late newest timeout | late next J | stage-24 newest J | stage-24 next J | "
         "stage-24 vs evaders 1-11 |", "|---|---|---|---|---|---|---|"]
    for arm, seeds in res["campaigns"].items():
        g = lambda k: f"{np.mean([seeds[s][k] for s in seeds]):.3f} [{_ps([seeds[s][k] for s in seeds])}]"
        L.append(f"| {arm} | {g('late_newest_j')} | {g('late_newest_timeout')} | {g('late_next_j')} | "
                 f"{g('final_newest_j')} | {g('final_next_j')} | {g('stage24_vs_early_evaders_j')} |")
    L += ["", "Per stage, newest J (seed 0 / 100 / 200):", "", "| stage | " + " | ".join(res["campaigns"]) + " |",
          "|---" * (len(res["campaigns"]) + 1) + "|"]
    for ps in range(2, 25, 2):
        L.append(f"| {ps} | " + " | ".join(_ps([res['campaigns'][a][s]['stages'][ps]['newest_j'] for s in res['campaigns'][a]])
                                       for a in res["campaigns"]) + " |")
    L += ["", "## 2. In-training estimator error (`adapt_pred_err`, last 10 values per pursuer stage)", "",
          "| arm | stages 2-12 | stages 14-24 | stage 24 |", "|---|---|---|---|"]
    for arm, seeds in res["train_err"].items():
        def rng(lo, hi):
            v = [np.mean([e for st, e in seeds[s].items() if lo <= int(st) <= hi]) for s in seeds]
            return f"{np.mean(v):.3f} [{_ps(v)}]"
        L.append(f"| {arm} | {rng(2, 12)} | {rng(14, 24)} | {rng(24, 24)} |")
    L += ["", "## 3. Outcome shares (pursuer view)", "",
          "| condition | test | J [per seed] | capture | evader crash | evader exit | pursuer crash | pursuer exit | "
          "timeout |", "|---|---|---|---|---|---|---|---|---|"]
    for cond, tests in res["outcomes"].items():
        for test in ("exploiter_v7", "exploiter_roncero", "cross", "final"):
            o = tests[test]
            L.append(f"| {cond} | {test} | {np.mean(o['per_seed_j']):.3f} [{_ps(o['per_seed_j'])}] | "
                     + " | ".join(f"{o[k]:.3f}" for k in OUTCOMES) + " |")
    L += ["", "## 4. Switch test per direction (post-switch shares over episodes alive at the switch)", "",
          "| condition | direction | post-switch J [per seed] | capture | pursuer exit | timeout | fixed J of the "
          "second evader [per seed] |", "|---|---|---|---|---|---|---|"]
    for cond, dirs in res["switch"].items():
        for d, o in dirs.items():
            L.append(f"| {cond} | {d} | {o['j']:.3f} [{_ps(o['per_seed_j'])}] | {o['capture']:.3f} | "
                     f"{o['pursuer_oob']:.3f} | {o['timeout']:.3f} | {o['fixed_second_j']:.3f} "
                     f"[{_ps(o['fixed_second_per_seed'])}] |")
    fams = list(FAMILY.values())
    L += ["", "## 5. Cross-campaign bank by the evader's source arm (J; own campaign excluded)", "",
          "| pursuer | " + " | ".join(f"vs {f} evaders" for f in fams) + " |", "|---" * (len(fams) + 1) + "|"]
    for cond, f in res["cross_family"].items():
        L.append(f"| {cond} | " + " | ".join(f"{f[x]['mean']:.3f} [{_ps(f[x]['per_seed'])}]" for x in fams) + " |")
    L += ["", "## 6. Cross-bank contrasts on a common bank (evader families of neither compared arm)", "",
          "| contrast | families | J difference [per seed] |", "|---|---|---|"]
    for name, c in res["common_bank"].items():
        L.append(f"| {name} | {', '.join(c['families'])} | {c['mean']:+.3f} "
                 f"[{' / '.join(f'{x:+.2f}' for x in c['per_seed'])}] |")
    with open(os.path.join(F37, "posthoc.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    res = {"campaigns": {a: {str(s): campaign_curve(c.format(s)) for s in SEEDS} for a, c in CAMPAIGNS.items()},
           "train_err": {a: {str(s): train_errors(CAMPAIGNS[a].format(s)) for s in SEEDS} for a in ("V1", "V3", "V2")},
           "outcomes": outcome_table(), "switch": switch_table(), "cross_family": cross_by_family()}
    res["common_bank"] = common_bank(res["cross_family"])
    with open(os.path.join(F37, "posthoc.json"), "w") as f:
        json.dump(res, f, indent=1)
    report(res)


if __name__ == "__main__":
    main()
