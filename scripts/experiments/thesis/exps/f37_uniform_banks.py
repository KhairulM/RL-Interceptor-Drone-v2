"""F37 follow-up: evaluate uniform-trained and AMSPBH pursuers on arm-specific opponent banks."""

import json
import os
from collections import defaultdict
from statistics import mean

import common
import f37_final_eval as f37

UNIFORM_ARMS = ("V2_uniform", "V1_uniform", "B2_uniform")
ARMS = (*UNIFORM_ARMS, "B1")
POOL_BATCH = 4
EVAL_PREFIX = "uvb"
RESULTS_DIR = os.path.join(f37.ROOT, "uniform_banks")
RESULTS_PATH = os.path.join(RESULTS_DIR, "results.json")


def _stage23(campaign):
    policies = f37._pols(campaign, "evader", (23,))
    if len(policies) != 1:
        raise RuntimeError(f"{campaign}: expected one stage-23 evader, found {len(policies)}")
    return policies[0]


def banks(cond, seed):
    """Return (cross-variant, cross-seed) pools for one pursuer arm and seed."""
    if cond not in ARMS:
        raise ValueError(f"unknown pursuer arm: {cond}")
    own_campaigns, *_ = f37.arm(cond)
    own_campaign = own_campaigns[f37.SEEDS.index(seed)]
    if cond == "B1":
        cross_variant = [
            _stage23(campaign)
            for other in UNIFORM_ARMS
            for campaign in f37.arm(other)[0]
        ]
    else:
        cross_variant = [_stage23(campaign) for campaign in f37.F25]
        for other in UNIFORM_ARMS:
            if other != cond:
                cross_variant.extend(_stage23(campaign) for campaign in f37.arm(other)[0])
    cross_seed = [_stage23(campaign) for campaign in own_campaigns if campaign != own_campaign]

    variant_ids = [p["id"] for p in cross_variant]
    seed_ids = [p["id"] for p in cross_seed]
    if len(variant_ids) != 9 or len(set(variant_ids)) != 9:
        raise RuntimeError(f"{cond}: expected 9 unique cross-variant evaders, got {len(variant_ids)}")
    if len(seed_ids) != 2 or len(set(seed_ids)) != 2:
        raise RuntimeError(f"{cond} seed {seed}: expected 2 unique cross-seed evaders, got {len(seed_ids)}")
    if any(p["id"].startswith(own_campaign + "/") for p in cross_variant):
        raise RuntimeError(f"{cond}: cross-variant bank contains its own variant")
    if cond == "B1" and any(p["id"].split("/")[0] in f37.F25 for p in cross_variant):
        raise RuntimeError("B1: cross-variant bank contains an AMSPBH evader")
    if any(p["id"].split(":s")[-1] == str(seed) for p in cross_seed):
        raise RuntimeError(f"{cond} seed {seed}: cross-seed bank contains its own seed")
    return cross_variant, cross_seed


def jobs():
    """Build resumable jobs; the B1 cross-seed pool is reused from F37."""
    out = []
    for cond in ARMS:
        campaigns, p_ov, *_ = f37.arm(cond)
        for seed, campaign in zip(f37.SEEDS, campaigns):
            pursuer_ckpt = f37._pursuer_ckpt(campaign)
            cross_variant, cross_seed = banks(cond, seed)
            for group, opponents in (("cross_variant", cross_variant), ("cross_seed", cross_seed)):
                if cond == "B1" and group == "cross_seed":
                    reused = _legacy_f25_records(cond, seed, opponents)
                    if set(reused) != {p["id"] for p in opponents}:
                        raise RuntimeError(f"B1 seed {seed}: cross-seed F25 records are not fully reusable")
                    continue
                for start in range(0, len(opponents), POOL_BATCH):
                    batch_index = start // POOL_BATCH
                    name = f"{EVAL_PREFIX}_{cond}_s{seed}_{group}_batch{batch_index:02d}.json"
                    path = os.path.join(f37.ROOT, "evals", name)
                    args = (opponents[start:start + POOL_BATCH], pursuer_ckpt, seed + 1000, p_ov, None)
                    out.append(("pool", path, None, args))
    return out


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _legacy_f25_records(cond, seed, opponents):
    """Reuse completed F37 cross-bank records for matching F25 stage-23 opponents."""
    f25_ids = {_stage23(campaign)["id"] for campaign in f37.F25}
    expected = {p["id"] for p in opponents if p["id"] in f25_ids}
    if not expected:
        return {}
    found = {}
    eval_dir = os.path.join(f37.ROOT, "evals")
    prefix = f"{cond}_s{seed}_cross_batch"
    for name in sorted(os.listdir(eval_dir)):
        if not name.startswith(prefix) or not name.endswith(".json") or name.endswith("_opp.json"):
            continue
        path = os.path.join(eval_dir, name)
        data = _read_json(path)
        if "matchups" not in data:
            raise RuntimeError(f"missing matchups in {path}")
        for opponent_id, matchup in data["matchups"].items():
            if opponent_id not in expected:
                continue
            if opponent_id in found:
                raise RuntimeError(f"duplicate reusable F25 matchup {opponent_id} for {cond} seed {seed}")
            if matchup["episodes"] < f37.MIN_EPISODES:
                raise RuntimeError(f"{path}: only {matchup['episodes']} episodes for {opponent_id}")
            found[opponent_id] = (matchup, path)
    if set(found) != expected:
        raise RuntimeError(f"{cond} seed {seed}: missing F25 stage-23 records: {sorted(expected - set(found))}")
    return found


def _pool_records(cond, seed, group, opponents):
    if cond == "B1" and group == "cross_seed":
        return _legacy_f25_records(cond, seed, opponents)
    records = _new_records(cond, seed, group, opponents)
    if group == "cross_variant":
        records.update(_legacy_f25_records(cond, seed, opponents))
    return records


def _new_records(cond, seed, group, opponents):
    found = {}
    for start in range(0, len(opponents), POOL_BATCH):
        batch_index = start // POOL_BATCH
        name = f"{EVAL_PREFIX}_{cond}_s{seed}_{group}_batch{batch_index:02d}.json"
        path = os.path.join(f37.ROOT, "evals", name)
        if not os.path.isfile(path):
            raise RuntimeError(f"missing evaluation output: {path}")
        data = _read_json(path)
        if "matchups" not in data:
            raise RuntimeError(f"missing matchups in {path}")
        expected = {p["id"] for p in opponents[start:start + POOL_BATCH]}
        if set(data["matchups"]) != expected:
            raise RuntimeError(f"{path}: expected opponents {sorted(expected)}, got {sorted(data['matchups'])}")
        for opponent_id, matchup in data["matchups"].items():
            if opponent_id in found:
                raise RuntimeError(f"duplicate matchup {opponent_id} in {path}")
            if matchup["episodes"] < f37.MIN_EPISODES:
                raise RuntimeError(f"{path}: only {matchup['episodes']} episodes for {opponent_id}")
            found[opponent_id] = (matchup, path)
    return found


def _metrics(matchup):
    return {
        "J": float(matchup["neutralization_rate"]),
        "capture_rate": float(matchup["capture_rate"]),
        "outcomes": {key: float(value) for key, value in matchup["outcomes"].items()},
        "episodes": int(matchup["episodes"]),
    }


def _aggregate(records):
    grouped = defaultdict(list)
    for opponent_id, (matchup, _) in records.items():
        group = opponent_id.split("/")[0]
        grouped[group].append(_metrics(matchup))

    source_means = {}
    for group, values in grouped.items():
        source_means[group] = {
            "J": mean(value["J"] for value in values),
            "capture_rate": mean(value["capture_rate"] for value in values),
            "outcomes": {
                key: mean(value["outcomes"][key] for value in values)
                for key in values[0]["outcomes"]
            },
            "matchups": len(values),
        }
    return {
        "J": mean(value["J"] for value in source_means.values()),
        "capture_rate": mean(value["capture_rate"] for value in source_means.values()),
        "outcomes": {
            key: mean(value["outcomes"][key] for value in source_means.values())
            for key in next(iter(source_means.values()))["outcomes"]
        },
        "source_means": source_means,
        "matchups": {
            opponent_id: {**_metrics(matchup), "source_file": path}
            for opponent_id, (matchup, path) in records.items()
        },
    }


def analyse():
    results = {"conditions": {}, "protocol": {"episodes_minimum": f37.MIN_EPISODES, "seed_offset": 1000}}
    for cond in ARMS:
        per_seed = {}
        for seed in f37.SEEDS:
            cross_variant, cross_seed = banks(cond, seed)
            variant_records = _pool_records(cond, seed, "cross_variant", cross_variant)
            seed_records = _pool_records(cond, seed, "cross_seed", cross_seed)
            expected_variant_ids = {p["id"] for p in cross_variant}
            expected_seed_ids = {p["id"] for p in cross_seed}
            if set(variant_records) != expected_variant_ids or set(seed_records) != expected_seed_ids:
                raise RuntimeError(f"{cond} seed {seed}: evaluation records do not match the registered banks")
            per_seed[str(seed)] = {
                "cross_variant": _aggregate(variant_records),
                "cross_seed": _aggregate(seed_records),
            }
        results["conditions"][cond] = {
            "per_seed": per_seed,
            "mean": {
                bank: {
                    "J": mean(per_seed[str(seed)][bank]["J"] for seed in f37.SEEDS),
                    "capture_rate": mean(per_seed[str(seed)][bank]["capture_rate"] for seed in f37.SEEDS),
                    "outcomes": {
                        key: mean(per_seed[str(seed)][bank]["outcomes"][key] for seed in f37.SEEDS)
                        for key in per_seed[str(f37.SEEDS[0])][bank]["outcomes"]
                    },
                }
                for bank in ("cross_variant", "cross_seed")
            },
        }
    return results


def run_f37_uniform_banks(args):
    required = set(f37.F25)
    required.update(campaign for cond in ARMS for campaign in f37.arm(cond)[0])
    for campaign in sorted(required):
        if not os.path.isfile(common.campaign_done(campaign)):
            raise RuntimeError(f"F37uvb needs completed campaign {campaign}")

    f37.run_jobs(jobs(), "F37uvb")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lock = RESULTS_PATH + ".lock"
    if common._acquire_lock(lock):
        try:
            common.save_json(RESULTS_PATH, analyse())
        finally:
            if os.path.isfile(lock):
                os.remove(lock)
