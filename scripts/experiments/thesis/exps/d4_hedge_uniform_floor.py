"""D4: screen Hedge's shared uniform floor in F36-style V7 self-play."""

import json
import os
import time
from statistics import mean

import common
from common import OUT, THESIS_TASK, evaluate, log_progress, run_campaign, save_json, wait_campaign
import f33_plain_v7 as f33
import f35_f36_estimator_sp as f3536
import f39_gru_sp as f39

SEEDS = (0, 100, 200)
GAMMAS = (0.0, 0.3, 0.5, 0.7, 1.0)
BASELINE_GAMMA = 0.7
EVAL_STAGES = (23, 25)
EVAL_BATCH_SIZE = 4
MIN_EPISODES = 2048
F25 = tuple(f"thesis-F25-roncero-z22-15s-s{s}" for s in SEEDS)
ROOT = os.path.join(OUT, "D4_hedge_uniform_floor")


def gamma_tag(gamma):
    return f"g{round(gamma * 10):02d}"


def campaign_name(gamma, seed):
    if gamma == BASELINE_GAMMA:
        return f3536.campaigns("F36")[SEEDS.index(seed)]
    return f"thesis-D4-hedge-{gamma_tag(gamma)}-s{seed}"


def wait_for_prerequisites():
    while not os.path.isfile(f39.DECISION):
        log_progress(f"D4 queued: waiting for F39 head-to-head decision: {f39.DECISION}")
        time.sleep(120)
    f39.winner()


def evaluation_bank():
    policies = []
    for family, campaigns in (("F25", F25), ("F33", f33.CAMPAIGNS)):
        for campaign in campaigns:
            common.CAMPAIGNS[campaign] = campaign
            selected = [p for p in common.rl_policies(campaign, "evader")
                        if p["metadata"]["stage"] in EVAL_STAGES]
            if len(selected) != len(EVAL_STAGES):
                raise RuntimeError(f"D4 needs evader stages {EVAL_STAGES} in {campaign}")
            policies.extend({**p, "metadata": {**p["metadata"], "family": family}} for p in selected)
    if len(policies) != 12:
        raise RuntimeError(f"D4 evaluation bank should contain 12 policies, got {len(policies)}")
    return policies


def family_macro_scores(j_by_policy, bank):
    scores = {}
    for family in ("F25", "F33"):
        values = [j_by_policy[p["id"]] for p in bank if p["metadata"]["family"] == family]
        if len(values) != 6:
            raise RuntimeError(f"D4 expected six {family} policies, got {len(values)}")
        scores[family] = mean(values)
    scores["common_bank"] = mean((scores["F25"], scores["F33"]))
    return scores


def in_campaign_score(campaign):
    common.CAMPAIGNS[campaign] = campaign
    pursuers, evaders, matchups = common.campaign_db(campaign)
    p24 = [p for p in pursuers if p["kind"] == "rl" and p["metadata"].get("stage") == 24]
    e23 = [p for p in evaders if p["kind"] == "rl" and p["metadata"].get("stage") == 23]
    if len(p24) != 1 or len(e23) != 1:
        raise RuntimeError(f"D4 expected one P24 and one E23 in {campaign}")
    matchup = matchups.get(f"{p24[0]['id']}|{e23[0]['id']}")
    if matchup is None or matchup.get("neutralization_rate") is None:
        raise RuntimeError(f"D4 missing P24 vs E23 matchup in {campaign}")
    return float(matchup["neutralization_rate"])


def _pursuer_overrides():
    """The D4 pursuers were trained with F36's estimator and live RLS; they are evaluated the same way (as F37's V2)."""
    return list(f39.f36_overrides()["pursuer"])


def _eval_result(path, opponents, checkpoint, seed):
    result = evaluate(path, opponents, policy_ckpt=checkpoint, seed=seed, save_episodes=False,
                      task_config=THESIS_TASK, extra=_pursuer_overrides())
    if result is not None:
        return result
    lock = path + ".lock"
    while os.path.isfile(lock) and not os.path.isfile(path):
        time.sleep(30)
    if not os.path.isfile(path):
        raise RuntimeError(f"D4 evaluation did not produce {path}")
    with open(path) as f:
        return json.load(f)


def _eval_jobs(gamma, seed, campaign, bank):
    """(path, opponent batch, P24 checkpoint, eval seed) for one campaign."""
    common.CAMPAIGNS[campaign] = campaign
    pursuers = common.rl_policies(campaign, "pursuer")
    p24 = [p for p in pursuers if p["metadata"]["stage"] == 24]
    if len(p24) != 1:
        raise RuntimeError(f"D4 expected one P24 checkpoint in {campaign}")
    for batch_start in range(0, len(bank), EVAL_BATCH_SIZE):
        path = os.path.join(ROOT, "evals", gamma_tag(gamma), f"s{seed}_batch{batch_start // EVAL_BATCH_SIZE:02d}.json")
        yield path, bank[batch_start:batch_start + EVAL_BATCH_SIZE], p24[0]["checkpoint_path"], seed + 7000


def run_evals(bank):
    """First pass: run every evaluation not locked by another lane, so the lanes share the work."""
    for gamma in GAMMAS:
        for seed in SEEDS:
            for path, batch, checkpoint, eval_seed in _eval_jobs(gamma, seed, campaign_name(gamma, seed), bank):
                evaluate(path, batch, policy_ckpt=checkpoint, seed=eval_seed, save_episodes=False,
                         task_config=THESIS_TASK, extra=_pursuer_overrides())


def evaluate_campaign(gamma, seed, campaign, bank):
    j_by_policy = {}
    for path, batch, checkpoint, eval_seed in _eval_jobs(gamma, seed, campaign, bank):
        result = _eval_result(path, batch, checkpoint, eval_seed)
        for policy in batch:
            matchup = result["matchups"].get(policy["id"])
            if matchup is None:
                raise RuntimeError(f"D4 evaluation {path} is missing {policy['id']}")
            episodes = int(matchup.get("episodes", 0))
            if episodes < MIN_EPISODES:
                raise RuntimeError(f"D4 evaluation {path}: {policy['id']} has only {episodes} episodes")
            value = matchup.get("neutralization_rate")
            if value is None:
                raise RuntimeError(f"D4 evaluation {path}: {policy['id']} has no neutralization_rate")
            j_by_policy[policy["id"]] = float(value)
    scores = family_macro_scores(j_by_policy, bank)
    scores["in_campaign_p24_e23"] = in_campaign_score(campaign)
    scores["by_policy"] = j_by_policy
    return scores


def analyse(bank):
    per_seed = {}
    for gamma in GAMMAS:
        tag = gamma_tag(gamma)
        per_seed[tag] = {}
        for seed in SEEDS:
            campaign = campaign_name(gamma, seed)
            per_seed[tag][str(seed)] = evaluate_campaign(gamma, seed, campaign, bank)
    summary = {}
    for tag, seed_rows in per_seed.items():
        metrics = ("F25", "F33", "common_bank", "in_campaign_p24_e23")
        summary[tag] = {key: mean(row[key] for row in seed_rows.values()) for key in metrics}
    out = {
        "gammas": list(GAMMAS),
        "seeds": list(SEEDS),
        "baseline_reuse": "F36 campaigns are the gamma=0.7 arm",
        "evaluation_bank": [
            {"id": p["id"], "family": p["metadata"]["family"], "stage": p["metadata"]["stage"]}
            for p in bank
        ],
        "per_seed": per_seed,
        "mean": summary,
    }
    save_json(os.path.join(ROOT, "results.json"), out)
    lines = [
        "# D4 Hedge uniform-floor screening",
        "",
        "Three seeds per shared Hedge gamma; F36 is reused for gamma=0.7. Evaluation uses the same 12 F25/F33 evaders "
        "at stages 23 and 25 for every arm. Family scores are equal-weight means over the six policies in that family; "
        "the common-bank score is the equal-weight mean of F25 and F33. These are descriptive screening results.",
        "",
        "| gamma | F25 bank J | F33 bank J | common-bank J | in-campaign P24 vs E23 J |",
        "|---:|---:|---:|---:|---:|",
    ]
    for gamma in GAMMAS:
        row = summary[gamma_tag(gamma)]
        lines.append(f"| {gamma:.1f} | {row['F25']:.3f} | {row['F33']:.3f} | "
                     f"{row['common_bank']:.3f} | {row['in_campaign_p24_e23']:.3f} |")
    lines.extend(["", "Per-seed common-bank J:"])
    for gamma in GAMMAS:
        vals = [per_seed[gamma_tag(gamma)][str(seed)]["common_bank"] for seed in SEEDS]
        lines.append(f"- gamma {gamma:.1f}: " + " / ".join(f"{value:.3f}" for value in vals))
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(ROOT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log_progress(f"D4 analysis written to {ROOT}")
    return out


def run_d4(args):
    wait_for_prerequisites()
    overrides = f39.f36_overrides()
    smoke = "thesis-D4-smoke-hedge-g03"
    run_campaign(smoke, THESIS_TASK, SEEDS[0], role_overrides=overrides, smoke_stages=2,
                 campaign_overrides={"hedge_gamma": 0.3})
    wait_campaign(smoke)
    log_progress("D4 two-role gamma=0.3 smoke passed")
    if args.smoke:
        return

    for gamma in GAMMAS:
        if gamma == BASELINE_GAMMA:
            continue
        for seed in SEEDS:
            run_campaign(campaign_name(gamma, seed), THESIS_TASK, seed, role_overrides=overrides,
                         campaign_overrides={"hedge_gamma": gamma})
    for gamma in GAMMAS:
        for seed in SEEDS:
            campaign = campaign_name(gamma, seed)
            wait_campaign(campaign)
            common.CAMPAIGNS[campaign] = campaign

    bank = evaluation_bank()
    run_evals(bank)
    analyse(bank)
