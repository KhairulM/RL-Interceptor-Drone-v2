"""F24 vs F23 summary (RESULTS.md#f24): strong/cross/attacker J, ending counts, F15 switch live vs frozen, fixed controls.

    env -u PYTHONPATH .venv/bin/python experiments/thesis/F24_v3_hedge/analysis/f24_summary.py
"""
import json, os, sys
from collections import defaultdict
sys.path.insert(0, "/home/user/Projects/RLInterceptorDrone/scripts/experiments/thesis/exps")
sys.path.insert(0, "/home/user/Projects/RLInterceptorDrone/scripts/experiments/thesis")
import f14_generalization_sp as f14

T = "/home/user/Projects/RLInterceptorDrone/experiments/thesis/"
EXP = {"F23": (T + "F23_v3_rls", "v3"), "F24": (T + "F24_v3_hedge", "v3b")}
SEEDS = ("0", "100", "200")
out = {}
for name, (d, pre) in EXP.items():
    m = json.load(open(d + "/results.json"))["metrics"]
    res = defaultdict(dict)
    for s in SEEDS:
        for r in ("", "_r015"):
            g = m[s]["strong" + r]
            res["strong_J" + r][s] = sum(v["neutralization_rate"] for v in g.values()) / len(g)
            res["strong_cap" + r][s] = sum(v["capture_rate"] for v in g.values()) / len(g)
            g = m[s]["cross" + r]
            camps = defaultdict(list)
            for k, v in g.items():
                camps[k.split("/")[0]].append(v)
            for key, tag in (("neutralization_rate", "J"), ("capture_rate", "cap")):
                res[f"cross_{tag}{r}"][s] = sum(sum(v[key] for v in vs) / len(vs) for vs in camps.values()) / len(camps)
            for grp in ("own_exploiter", "thesis_lure_exploiter"):
                v = next(iter(m[s][grp + r].values()))
                res[f"{grp}_J{r}"][s] = v["neutralization_rate"]
                res[f"{grp}_cap{r}"][s] = v["capture_rate"]
                if not r:
                    for k in ("pursuer_crash", "pursuer_oob", "evader_crash", "evader_oob", "timeout"):
                        res[f"{grp}_{k}"][s] = v[k]
        # ending counts among non-capture episodes (prediction: timeout > pursuer OOB)
        for grp in ("cross", "strong", "own_exploiter", "thesis_lure_exploiter"):
            c = defaultdict(int)
            for v in m[s][grp].values():
                for k, n in v["outcome_counts"].items():
                    c[k] += n
            res[f"{grp}_counts"][s] = dict(c)
        # switch protocol: live vs frozen, 2 directions x 3 switch times
        for r in ("", "_r015"):
            for mode in ("live", "frozen"):
                cells = []
                for direction in ("f8_to_f10", "f10_to_f8"):
                    p = f"{d}/evals/{pre}_s{s}_f8_s{s}_{direction}_randomized" + ("_rls_frozen" if mode == "frozen" else "") + r + ".json"
                    cells += f14._episode_switch_metrics(p)
                assert len(cells) == 6, (p, len(cells))
                res[f"switch_cap_{mode}{r}"][s] = sum(c["post_switch_capture"] for c in cells) / 6
                res[f"switch_J_{mode}{r}"][s] = sum(c["post_switch_neutralization"] for c in cells) / 6
                res[f"switch_alive_{mode}{r}"][s] = sum(c["episodes_alive_at_switch"] for c in cells)
            res["switch_live_minus_frozen" + r][s] = res["switch_cap_live" + r][s] - res["switch_cap_frozen" + r][s]
        for fx in sorted(os.listdir(d + "/evals")):
            if fx.startswith(f"{pre}_s{s}_f8_s{s}_fixed_") and fx.endswith(".json") and not fx.endswith("_opp.json"):
                r = "_r015" if "_r015" in fx else ""
                v = next(iter(json.load(open(d + "/evals/" + fx))["matchups"].values()))
                res.setdefault("fixed_J" + r, {}).setdefault(s, []).append(v["neutralization_rate"])
    for k in ("fixed_J", "fixed_J_r015"):
        res[k] = {s: sum(v) / len(v) for s, v in res[k].items()}
    out[name] = res

json.dump(out, open(os.path.dirname(__file__) + "/f24_summary.json", "w"), indent=1)
for k in out["F24"]:
    if k.endswith("_counts"):
        continue
    row = []
    for name in ("F23", "F24"):
        v = out[name][k]
        row.append(" ".join(f"{v[s]:.3f}" if isinstance(v[s], float) else str(v[s]) for s in SEEDS)
                   + (f" | {sum(v.values())/3:.3f}" if isinstance(v["0"], float) else ""))
    if all(isinstance(out[n][k]["0"], float) for n in ("F23", "F24")):
        diffs = [out["F24"][k][s] - out["F23"][k][s] for s in SEEDS]
        row.append("d " + " ".join(f"{x:+.3f}" for x in diffs) + f" | {sum(diffs)/3:+.3f}")
    print(f"{k:32s}", "  F23:", row[0], "  F24:", row[1], "  ", row[2] if len(row) > 2 else "")
for name in ("F23", "F24"):
    for grp in ("cross", "strong", "own_exploiter", "thesis_lure_exploiter"):
        print(name, grp, {s: {k: out[name][f"{grp}_counts"][s].get(k) for k in ("capture", "timeout", "pursuer_oob", "pursuer_crash", "evader_oob", "evader_crash")} for s in SEEDS})
