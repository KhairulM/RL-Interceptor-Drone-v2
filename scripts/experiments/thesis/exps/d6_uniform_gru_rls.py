"""Uniform self-play with the capped GRU estimator and its live RLS readout."""

import json
import os
import re
import time
from statistics import mean

import analysis
import common
from common import OUT, THESIS_TASK, log_progress, run_campaign, wait_campaign
import f37_final_eval as f37
import f37_uniform_banks as banks
import f37_uniform_eval as uniform_eval
import f39_gru_sp as f39

SEEDS = (0, 100, 200)
COND = "GRU_rls_uniform"
CAMPAIGNS = tuple(f"thesis-D6-uniform-gru-rls-s{s}" for s in SEEDS)
SMOKE = "thesis-D6-uniform-gru-rls-smoke"
ROOT = os.path.join(OUT, "D6_uniform_gru_rls")
THRUST = "task.max_thrust_ratio_override=1.0"
THRUST_LOG = "CTBR max_thrust_ratio override: pursuer=1.0, evader=1.0"
CAMPAIGN_CONFIG = {"hedge_gamma": 1.0, "wandb_mode": "disabled"}
RESULTS = os.path.join(ROOT, "results.json")


def overrides():
    return {role: values + [THRUST, "wandb.mode=disabled"] for role, values in f39.overrides(False).items()}


def check_campaign(campaign):
    common.CAMPAIGNS[campaign] = campaign
    for role, expected in (("pursuer", list(range(0, 25, 2))), ("evader", list(range(1, 26, 2)))):
        actual = [p["metadata"]["stage"] for p in common.rl_policies(campaign, role)]
        if actual != expected:
            raise RuntimeError(f"{campaign}: expected {role} stages {expected}, found {actual}")
    check_campaign_log(campaign, 26)


def check_campaign_log(campaign, stages):
    log = os.path.join(common.SELFPLAY_OUT, campaign + "_log.txt")
    seen = {}
    current = None
    with open(log) as f:
        for line in f:
            if "Passing the following args to the base kit application:" in line:
                match = re.search(r"stage(\d+)_(pursuer|evader)_(train|eval)_out\.json", line)
                current = None
                if match:
                    key = (int(match[1]), match[2], match[3])
                    seen[key] = False
                    flags = (THRUST, "task.adapt.kind=gru", "task.adapt.freeze=false")
                    if match[3] == "train":
                        flags += ("wandb.mode=disabled",)
                    if all(flag in line for flag in flags):
                        current = key
            elif THRUST_LOG in line and current is not None:
                seen[current] = True
                current = None
    expected = {(stage, "pursuer" if stage % 2 == 0 else "evader", mode)
                for stage in range(stages) for mode in ("train", "eval")}
    missing = {key for key in expected if not seen.get(key, False)}
    if missing:
        raise RuntimeError(f"{log}: missing verified worker settings for {sorted(missing)}")


def bank_jobs():
    out = []
    for seed, campaign in zip(SEEDS, CAMPAIGNS):
        ck = f37._pursuer_ckpt(campaign)
        p_ov = overrides()["pursuer"]
        variant = [banks._stage23(c) for arm in banks.UNIFORM_ARMS for c in f37.arm(arm)[0]]
        cross_seed = [banks._stage23(c) for c in CAMPAIGNS if c != campaign]
        for group, opponents in (("cross_variant", variant), ("cross_seed", cross_seed)):
            for start in range(0, len(opponents), banks.POOL_BATCH):
                path = os.path.join(f37.ROOT, "evals", f"d6_s{seed}_{group}_batch{start // banks.POOL_BATCH:02d}.json")
                args = (opponents[start:start + banks.POOL_BATCH], ck, seed + 1000, p_ov, None)
                out.append(("pool", path, None, args))
    return out


def validate_jobs(jobs):
    for kind, path, _, args in jobs:
        if kind == "exploiter":
            if not os.path.isfile(path):
                raise RuntimeError(f"missing exploiter {path}")
            continue
        with open(path) as f:
            result = json.load(f)
        matchups = result["matchups"]
        opponents, _, _, _, switch = args
        expected = {switch["group_id"]} if switch else {opponent["id"] for opponent in opponents}
        if set(matchups) != expected:
            raise RuntimeError(f"{path}: expected matchups {expected}, got {set(matchups)}")
        for opponent, metrics in matchups.items():
            if int(metrics["episodes"]) < f37.MIN_EPISODES:
                raise RuntimeError(f"{path}: {opponent} has only {metrics['episodes']} episodes")


def audit_job_logs(jobs):
    for _, path, _, _ in jobs:
        log = os.path.splitext(path)[0] + "_log.txt"
        command_ok = thrust_ok = success = False
        with open(log) as f:
            for line in f:
                if line.startswith("### attempt "):
                    command_ok = thrust_ok = success = False
                elif "run_stage.py " in line and all(
                    flag in line for flag in (THRUST, "task.adapt.kind=gru", "task.adapt.freeze=false",
                                              "wandb.mode=disabled")
                ):
                    command_ok = True
                elif THRUST_LOG in line:
                    thrust_ok = True
                elif line.startswith("### exit 0 "):
                    success = True
        if not (command_ok and thrust_ok and success):
            raise RuntimeError(f"{log}: missing successful GRU/live-RLS/thrust-1.0 worker evidence")


def analyse(jobs):
    import final_results_figs as figs

    validate_jobs(jobs)
    audit_job_logs(jobs)
    with open(os.path.join(figs.OUT, "final_results.json")) as f:
        baseline = json.load(f)["conditions"]
    per_seed = {}
    for seed in SEEDS:
        pool = figs.pools(COND, seed)
        switch, _ = figs.switch_breakdown(COND, seed)
        exp = {rule: figs.exploiter(COND, seed, rule) for rule in ("v7", "roncero")}
        apf = figs.apf(COND, seed)
        row = {
            "post_switch_j": mean(switch[t]["post_switch_j"] for t in figs.SWITCH_STEPS),
            "failure_penalized_time_s": mean(switch[t]["failure_penalized_time_s"] for t in figs.SWITCH_STEPS),
            "exploitability_thesis": 1 - exp["v7"]["j"],
            "exploitability_roncero": 1 - exp["roncero"]["j"],
            "final_j": pool["final"]["j"],
            "cross_j": pool["cross"]["j"],
            "common_j": pool["common"]["j"],
            "apf_j": apf["j"],
        }
        variant = banks._legacy_f25_records(COND, seed, [banks._stage23(c) for c in f37.F25])
        for group in ("cross_variant", "cross_seed"):
            records = {}
            for kind, path, _, args in jobs:
                if f"d6_s{seed}_{group}_" not in path:
                    continue
                with open(path) as f:
                    data = json.load(f)
                for opponent, metrics in data["matchups"].items():
                    if opponent in records:
                        raise RuntimeError(f"duplicate matchup {opponent}")
                    records[opponent] = (metrics, path)
            if group == "cross_variant":
                records.update(variant)
            expected_count = 12 if group == "cross_variant" else 2
            if len(records) != expected_count:
                raise RuntimeError(f"{group} seed {seed}: expected {expected_count}, got {len(records)}")
            row[group] = banks._aggregate(records)
        per_seed[str(seed)] = row
    metrics = [k for k, v in per_seed["0"].items() if isinstance(v, float)]
    averages = {m: mean(per_seed[str(s)][m] for s in SEEDS) for m in metrics}
    ci = {m: list(analysis.bootstrap_ci([per_seed[str(s)][m] for s in SEEDS])[1:]) for m in metrics}
    for group in ("cross_variant", "cross_seed"):
        values = [per_seed[str(s)][group]["J"] for s in SEEDS]
        averages[group + "_j"] = mean(values)
        ci[group + "_j"] = list(analysis.bootstrap_ci(values)[1:])
    contrasts = {}
    for arm in ("V2_uniform", "V1_uniform", "B2_uniform"):
        contrasts[arm] = {
            m: {"per_seed": [per_seed[str(s)][m] - baseline[arm]["per_seed"][str(s)][m] for s in SEEDS],
                "mean": mean(per_seed[str(s)][m] - baseline[arm]["per_seed"][str(s)][m] for s in SEEDS),
                "ci": list(analysis.bootstrap_ci(
                    [per_seed[str(s)][m] - baseline[arm]["per_seed"][str(s)][m] for s in SEEDS])[1:])}
            for m in metrics
        }
    common.save_json(RESULTS, {"seeds": SEEDS, "per_seed": per_seed, "mean": averages, "ci": ci,
                               "contrasts": contrasts})
    lines = ["# D6 uniform GRU + RLS", "", "Three seeds; live RLS; thrust ratio 1.0.", "",
             "| Metric | Mean [95% seed bootstrap CI] | s0 | s100 | s200 |", "|---|---:|---:|---:|---:|"]
    for metric in metrics:
        lines.append(f"| {metric} | {averages[metric]:.4f} [{ci[metric][0]:.4f}, {ci[metric][1]:.4f}] | " +
                     " | ".join(f"{per_seed[str(s)][metric]:.4f}" for s in SEEDS) + " |")
    for group in ("cross_variant", "cross_seed"):
        key = group + "_j"
        lines.append(f"| {key} | {averages[key]:.4f} [{ci[key][0]:.4f}, {ci[key][1]:.4f}] | " +
                     " | ".join(f"{per_seed[str(s)][group]['J']:.4f}" for s in SEEDS) + " |")
    lines += ["", "Paired differences against uniform arms are in results.json. Cross-variant banks differ by arm; "
              "F39 changes both sampler and RLS and is not an isolated comparison."]
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def run_d6(args):
    if not os.path.isfile(f39.f38.CAP_DONE):
        raise RuntimeError("D6 requires the completed F38b capped GRU")
    ov = overrides()
    run_campaign(SMOKE, THESIS_TASK, SEEDS[0], role_overrides=ov, smoke_stages=2,
                 campaign_overrides=CAMPAIGN_CONFIG)
    wait_campaign(SMOKE)
    check_campaign_log(SMOKE, 2)
    log_progress("D6 two-role smoke passed")
    if args.smoke:
        return
    for seed, campaign in zip(SEEDS, CAMPAIGNS):
        run_campaign(campaign, THESIS_TASK, seed, role_overrides=ov, campaign_overrides=CAMPAIGN_CONFIG)
    for campaign in CAMPAIGNS:
        wait_campaign(campaign)
        check_campaign(campaign)
    log_progress("D6 campaigns complete")
    jobs = uniform_eval.jobs(COND) + bank_jobs()
    f37.run_jobs(jobs, "D6")
    lock = RESULTS + ".lock"
    if common._acquire_lock(lock):
        try:
            analyse(jobs)
        finally:
            os.remove(lock)
    else:
        while os.path.isfile(lock):
            time.sleep(30)
            if common._acquire_lock(lock):
                os.remove(lock)
                if not os.path.isfile(RESULTS):
                    raise RuntimeError("D6 analysis lock was abandoned")
                break
    if not os.path.isfile(RESULTS) or not os.path.isfile(os.path.join(ROOT, "summary.md")):
        raise RuntimeError("D6 analysis did not complete")
    log_progress("D6 evaluation and analysis complete")
