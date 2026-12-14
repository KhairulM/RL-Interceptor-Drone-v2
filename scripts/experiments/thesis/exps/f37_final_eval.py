"""F37: evaluation of B1 (F25), B2 (F33), V1 (F35), V3 (F39, GRU) and V2 (F36, RLS live and frozen) final pursuers.

Tests (user priority): switching evaders, exploitability (fresh V7-rule and Roncero-rule exploiters), generalisation
(cross-campaign bank, final-evader set). Every evaluation runs in the V7 environment at 0.10 m (V7 and Roncero's rules
have identical endings, arena and horizon). Jobs are shared by lanes through output locks.
"""

import json
import os
import time

import torch

import common
from common import (OUT, RONCERO_TASK, THESIS_TASK, FINAL_PURSUER_STAGE, _acquire_lock, evaluate, log_progress, save_json,
                    train)
import f33_plain_v7 as f33
import f34_estimator_v7 as f34
import f35_f36_estimator_sp as f3536
import f39_gru_sp as f39

ROOT = os.path.join(OUT, "F37_final_eval")
SEEDS = (0, 100, 200)
EXPLOIT_FRAMES = 100_000_000
SWITCH_TIMES = [0.5, 1.0, 1.5, 2.0]
POOL_BATCH = 4
MIN_EPISODES = 2048
F25 = tuple(f"thesis-F25-roncero-z22-15s-s{s}" for s in SEEDS)
F27 = tuple(f"thesis-F27-v4-hedge-acc-rls-s{s}" for s in SEEDS)
HISTORICAL = [f"thesis-F23-v3-acc-rls-s{s}" for s in SEEDS] + [f"thesis-F24-v3b-hedge-acc-rls-s{s}" for s in SEEDS] \
    + list(F27) + list(F25)
EXPLOITER_RULES = {"v7": (THESIS_TASK, 13000), "roncero": (RONCERO_TASK, 13500)}


CONDS = ("B1", "B2", "V1", "V3", "V2", "V2_frozen", "V1_full", "V2_full", "V1_live")
# Amendment 4: evaluated by f37_uniform_eval.py, not part of CONDS (the registered analysis is unchanged).
UNIFORM = tuple(f"thesis-D4-hedge-g10-s{s}" for s in SEEDS)
# D5 (2026-12-11): F35's (V1) and F33's (B2) setups with uniform sampling (gamma = 1.0); evaluated by d5_uniform_v1_b2.py.
UNIFORM_V1 = tuple(f"thesis-D5-uniform-est-fixed-s{s}" for s in SEEDS)
UNIFORM_B2 = tuple(f"thesis-D5-uniform-plain-s{s}" for s in SEEDS)


def arm(cond):
    """condition -> (campaigns, pursuer overrides, evader-side overrides for exploiters, exploiter owner, plain family).
    V2 / V2_frozen use the estimator F39's head-to-head picked for F36 (MLP = F34's, GRU = F38's)."""
    if cond == "B1":
        return F25, [], [], "B1", F25
    if cond == "B2":
        return f33.CAMPAIGNS, [], [], "B2", f33.CAMPAIGNS
    if cond == "V1":
        o = f34.estimator_overrides(True)
        return f3536.campaigns("F35"), o["pursuer"], o["evader"], "V1", f33.CAMPAIGNS
    if cond == "V1_live":                 # F35 pursuers, RLS live at evaluation only (amendment 2, 2026-12-07)
        o = f34.estimator_overrides(False)
        return f3536.campaigns("F35"), o["pursuer"], o["evader"], "V1", f33.CAMPAIGNS
    if cond == "V3":
        o = f39.overrides(True)
        return f39.CAMPAIGNS, o["pursuer"], o["evader"], "V3", f33.CAMPAIGNS
    if cond == "GRU_rls_uniform":
        import d6_uniform_gru_rls as d6
        o = d6.overrides()
        return d6.CAMPAIGNS, o["pursuer"], o["evader"], cond, f33.CAMPAIGNS
    if cond in ("V1_full", "V2_full"):    # test-time swap to F38's uncapped MLP (user, 2026-12-04); owners' exploiters
        o = full_mlp_overrides(freeze=cond == "V1_full")
        camps = f3536.campaigns("F35" if cond == "V1_full" else "F36")
        return camps, o["pursuer"], o["evader"], cond[:2], f33.CAMPAIGNS
    if cond == "V2_uniform":              # D4 gamma = 1.0 (uniform sampling), F36 otherwise (amendment 4, 2026-12-10)
        o = f39.f36_overrides(freeze=False)
        return UNIFORM, o["pursuer"], o["evader"], "V2_uniform", f33.CAMPAIGNS
    if cond == "V1_uniform":              # D5: F35 with uniform sampling
        o = f34.estimator_overrides(True)
        return UNIFORM_V1, o["pursuer"], o["evader"], "V1_uniform", f33.CAMPAIGNS
    if cond == "B2_uniform":              # D5: F33 with uniform sampling
        return UNIFORM_B2, [], [], "B2_uniform", f33.CAMPAIGNS
    o = f39.f36_overrides(freeze=cond == "V2_frozen")
    return f3536.campaigns("F36"), o["pursuer"], o["evader"], "V2", f33.CAMPAIGNS


def full_mlp_overrides(freeze):
    """F38's NF_full (same MLP, no sample cap) with its tuned RLS, for evaluation only."""
    import f38_gru_estimator as f38
    with open(os.path.join(f38.ROOT, "tuned_rls.json")) as f:
        best = json.load(f)["models"]["NF_full"]["best"]
    return common.estimator_overrides(f38.NF_FULL, best["forgetting"], best["delta"], freeze)


def arms(conds=CONDS):
    return {c: arm(c) for c in conds}


def evaluated_campaigns():
    return (list(F25) + list(f33.CAMPAIGNS) + list(f3536.campaigns("F35")) + list(f39.CAMPAIGNS)
            + list(f3536.campaigns("F36")))


def _pols(campaign, role, stages=None):
    common.CAMPAIGNS[campaign] = campaign
    return [p for p in common.rl_policies(campaign, role) if stages is None or p["metadata"]["stage"] in stages]


def _final_evader(campaign):
    return _pols(campaign, "evader")[-1]


def _pursuer_ckpt(campaign):
    (p,) = _pols(campaign, "pursuer", (FINAL_PURSUER_STAGE,))
    return p["checkpoint_path"]


def _next(seq, i):
    return seq[(i + 1) % len(seq)]


def _exploiter_path(owner, seed, rule):
    return os.path.join(ROOT, "exploiters", f"{owner}_s{seed}_{rule}.pt")


PARTS = ("switch", "exploiter", "cross", "final")


def jobs(conds=CONDS, parts=PARTS):
    """[(kind, output, prerequisite checkpoint or None, args)] in priority order: switch (+ fixed controls), exploiters
    (+ their evaluations), pools (cross / final)."""
    out = []
    A = arms(conds)
    for cond, (camps, p_ov, e_ov, owner, plain) in (A if "switch" in parts else {}).items():
        for i, (seed, camp) in enumerate(zip(SEEDS, camps)):
            ck, rng = _pursuer_ckpt(camp), seed + 1400
            f27_ev, plain_ev = _final_evader(_next(F27, i)), _final_evader(_next(plain, i))
            for direction, pair in (("f27_to_plain", (f27_ev, plain_ev)), ("plain_to_f27", (plain_ev, f27_ev))):
                sw = {"first_id": pair[0]["id"], "second_id": pair[1]["id"], "times_s": SWITCH_TIMES,
                      "group_id": f"switch:{direction}:randomized", "seed": seed + 401}
                path = os.path.join(ROOT, "evals", f"{cond}_s{seed}_switch_{direction}.json")
                out.append(("switch", path, None, (list(pair), ck, rng, p_ov, sw)))
            for tag, ev in (("f27", f27_ev), ("plain", plain_ev)):
                path = os.path.join(ROOT, "evals", f"{cond}_s{seed}_fixed_{tag}.json")
                out.append(("fixed", path, None, ([ev], ck, rng, p_ov, None)))
    for cond, (camps, p_ov, e_ov, owner, _) in A.items():
        if cond != owner or "exploiter" not in parts:
            continue
        for seed, camp in zip(SEEDS, camps):
            for rule, (task, base) in EXPLOITER_RULES.items():
                out.append(("exploiter", _exploiter_path(owner, seed, rule), None,
                            (camp, _pursuer_ckpt(camp), task, base + seed, e_ov)))
    for cond, (camps, p_ov, e_ov, owner, _) in A.items():
        for seed, camp in zip(SEEDS, camps):
            ck, rng = _pursuer_ckpt(camp), seed + 1000
            exps = [{"id": f"F37/evader:{owner}_s{seed}_{rule}", "kind": "rl",
                     "checkpoint_path": _exploiter_path(owner, seed, rule), "metadata": {"rule": rule}}
                    for rule in EXPLOITER_RULES]
            for e in exps if "exploiter" in parts else []:
                path = os.path.join(ROOT, "evals", f"{cond}_s{seed}_exploiter_{e['metadata']['rule']}.json")
                out.append(("eval", path, e["checkpoint_path"], ([e], ck, rng, p_ov, None)))
            for group, source in (("cross", evaluated_campaigns), ("final", lambda: HISTORICAL)):
                if group not in parts:
                    continue
                source = source()
                pool = [e for c in source if c != camp for e in _pols(c, "evader", (23, 25))]
                for b in range(0, len(pool), POOL_BATCH):
                    path = os.path.join(ROOT, "evals", f"{cond}_s{seed}_{group}_batch{b // POOL_BATCH:02d}.json")
                    out.append(("pool", path, None, (pool[b:b + POOL_BATCH], ck, rng, p_ov, None)))
    return out


def _run(kind, path, args):
    if kind == "exploiter":
        camp, ck, task, seed, e_ov = args
        target = [{"id": f"F37/pursuer:{camp}", "kind": "rl", "checkpoint_path": ck, "metadata": {}}]
        return train(path, target, EXPLOIT_FRAMES, role="evader", seed=seed, task_config=task,
                     extra=["algo.gae_cut_at_truncation=true"] + list(e_ov))
    opponents, ck, rng, p_ov, switch = args
    result = evaluate(path, opponents, policy_ckpt=ck, seed=rng, extra=list(p_ov), switch=switch,
                      task_config=THESIS_TASK)
    if result is not None and kind == "pool":
        for opp, m in result["matchups"].items():
            if m["episodes"] < MIN_EPISODES:
                raise RuntimeError(f"F37 {path}: only {m['episodes']} episodes for {opp}")
    return result


def run_jobs(todo, name):
    """Run every job no other lane holds; wait until all outputs exist (a job a lane already tried fails the lane)."""
    attempted = set()
    while True:
        pending = [j for j in todo if not os.path.isfile(j[1])]
        if not pending:
            break
        progressed = False
        for kind, path, prereq, a in pending:
            if prereq is not None and not os.path.isfile(prereq):
                continue
            if os.path.isfile(path + ".lock"):
                continue
            if path in attempted:
                raise RuntimeError(f"F37 job failed: {path}")
            attempted.add(path)
            _run(kind, path, a)
            progressed = True
        if not progressed:
            time.sleep(60)
    log_progress(f"{name} evaluations complete ({len(todo)} jobs)")


def run_f37(args):
    camps = list(f33.CAMPAIGNS) + list(f3536.campaigns("F35")) + list(f39.CAMPAIGNS) + list(f3536.campaigns("F36"))
    for c in camps:
        if not os.path.isfile(common.campaign_done(c)):
            raise RuntimeError(f"F37 needs {c} finished")
    run_jobs(jobs(), "F37")
    lock = os.path.join(ROOT, "results.json.lock")
    if not os.path.isfile(os.path.join(ROOT, "results.json")) and _acquire_lock(lock):
        try:
            analyse()
        finally:
            os.remove(lock)


# ------------------------------------------------------------------------------------------------------------ analysis
def contrast_pairs():
    """First four primary. Training with RLS is V2 against the fixed-readout arm with the same estimator (V3 if F39
    picked the GRU, else V1); V3 - V1 is GRU vs MLP with the readout fixed."""
    same = "V3" if f39.winner() == "gru" else "V1"
    return [("V2", "B2"), ("V2", same), ("V2", "V2_frozen"), ("B2", "B1"), ("V3", "V1"), ("V1", "B2"),
            ("V1_full", "V1"), ("V2_full", "V2"),                 # test-time swap to the uncapped MLP
            ("V1_live", "V1"), ("V2", "V1_live")]                 # amendment 2: RLS live at test only


def _load(path):
    with open(path) as f:
        return json.load(f)


def _j(m):
    return float(m["neutralization_rate"])


def _switch(path):
    """Post-switch J / capture over the episodes alive at their switch, mean over switch times (F14/F15 metric)."""
    data = _load(path)
    eps = torch.load(os.path.splitext(path)[0] + "_episodes.pt", map_location="cpu", weights_only=False)["episodes"]
    js, caps = [], []
    for step in sorted(int(s) for s in torch.unique(eps["switch_step"]).tolist()):
        alive = (eps["switch_step"] == step) & (eps["episode_len"] > step)
        if bool(alive.any()):
            cap = eps["capture"][alive] > 0.5
            js.append(float((cap | (eps["opp_crash"][alive] > 0.5) | (eps["opp_out_of_bounds"][alive] > 0.5)).float().mean()))
            caps.append(float(cap.float().mean()))
    if not js:
        raise RuntimeError(f"F37: no episode alive at a switch in {path}")
    full = _j(next(iter(data["matchups"].values())))
    return sum(js) / len(js), sum(caps) / len(caps), full


def _pool_j(cond, seed, group):
    """J over a pool, equal weight per source campaign."""
    by_camp = {}
    for path in sorted(p for p in os.listdir(os.path.join(ROOT, "evals")) if p.startswith(f"{cond}_s{seed}_{group}_batch")
                       and p.endswith(".json") and not p.endswith("_opp.json")):
        for opp, m in _load(os.path.join(ROOT, "evals", path))["matchups"].items():
            by_camp.setdefault(opp.split("/")[0], []).append(_j(m))
    return sum(sum(v) / len(v) for v in by_camp.values()) / len(by_camp)


def analyse():
    ev = os.path.join(ROOT, "evals")
    per = {}
    for cond in CONDS:
        per[cond] = {}
        for seed in SEEDS:
            r = {}
            sw = [_switch(os.path.join(ev, f"{cond}_s{seed}_switch_{d}.json")) for d in ("f27_to_plain", "plain_to_f27")]
            r["post_switch_j"] = sum(x[0] for x in sw) / 2
            r["post_switch_capture"] = sum(x[1] for x in sw) / 2
            r["switch_full_episode_j"] = sum(x[2] for x in sw) / 2
            for tag in ("f27", "plain"):
                r[f"fixed_{tag}_j"] = _j(next(iter(_load(os.path.join(ev, f"{cond}_s{seed}_fixed_{tag}.json"))["matchups"].values())))
            for rule in EXPLOITER_RULES:
                j = _j(next(iter(_load(os.path.join(ev, f"{cond}_s{seed}_exploiter_{rule}.json"))["matchups"].values())))
                r[f"exploiter_{rule}_j"], r[f"exploitability_{rule}"] = j, 1 - j
            r["cross_j"], r["final_j"] = _pool_j(cond, seed, "cross"), _pool_j(cond, seed, "final")
            per[cond][str(seed)] = r
    measures = list(next(iter(next(iter(per.values())).values())))
    mean = {c: {m: sum(per[c][str(s)][m] for s in SEEDS) / len(SEEDS) for m in measures} for c in per}
    contrasts = {f"{a}-{b}": {m: {"mean": mean[a][m] - mean[b][m],
                                  "per_seed": [per[a][str(s)][m] - per[b][str(s)][m] for s in SEEDS]}
                              for m in measures} for a, b in contrast_pairs()}
    save_json(os.path.join(ROOT, "results.json"), {"per_seed": per, "mean": mean, "contrasts": contrasts,
                                                   "seeds": list(SEEDS), "capture_radius": 0.10})
    show = ["post_switch_j", "post_switch_capture", "exploitability_v7", "exploitability_roncero", "cross_j", "final_j"]
    lines = ["# F37 final evaluation (0.10 m, stage-24 pursuers, 3 seeds)", "",
             "Mean over seeds; per-seed values in results.json.", "",
             "| condition | " + " | ".join(show) + " |", "|---" * (len(show) + 1) + "|"]
    lines += [f"| {c} | " + " | ".join(f"{mean[c][m]:.3f}" for m in show) + " |" for c in mean]
    lines += ["", f"F36 estimator (F39 head-to-head): {f39.winner()}.", "",
              "Paired contrasts (mean [per seed 0 / 100 / 200]); the first four are primary.", "",
              "| contrast | " + " | ".join(show) + " |", "|---" * (len(show) + 1) + "|"]
    for name, cm in contrasts.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{cm[m]['mean']:+.3f} [{' / '.join(f'{x:+.2f}' for x in cm[m]['per_seed'])}]" for m in show) + " |")
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log_progress("F37 analysis written (results.json, summary.md)")
