"""Design checks for F34 (estimator data) and F37 (final evaluation) job lists, with fake campaign checkpoints."""
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

THESIS = Path(__file__).resolve().parents[1] / "scripts/experiments/thesis"


@pytest.fixture
def mods(monkeypatch):
    monkeypatch.syspath_prepend(str(THESIS))
    monkeypatch.syspath_prepend(str(THESIS / "exps"))
    import common
    import f34_estimator_v7 as f34
    import f37_final_eval as f37
    import f39_gru_sp as f39

    def fake(tag, role):
        stages = range(0, 25, 2) if role == "pursuer" else range(1, 26, 2)
        return [{"id": f"{tag}/{role}:s{s}", "kind": "rl", "checkpoint_path": f"/ck/{tag}/{role}{s}.pt",
                 "metadata": {"campaign": tag, "stage": s}} for s in stages]

    monkeypatch.setattr(common, "rl_policies", fake)

    def est(freeze):
        tail = [f"task.adapt.freeze={str(freeze).lower()}"]
        return {"pursuer": ["task.adapt.enabled=true"] + tail, "evader": ["task.adapt.opp_side=true"] + tail}

    monkeypatch.setattr(f34, "estimator_overrides", est)

    def gru(freeze):
        tail = [f"task.adapt.freeze={str(freeze).lower()}", "task.adapt.kind=gru"]
        return {"pursuer": ["task.adapt.enabled=true"] + tail, "evader": ["task.adapt.opp_side=true"] + tail}

    monkeypatch.setattr(f39, "overrides", gru)
    monkeypatch.setattr(f39, "winner", lambda: "gru")
    return f34, f37


def test_f34_recordings_split_seeds_and_keep_evaluation_evaders_out(mods):
    f34, _ = mods
    jobs = f34.jobs()
    parts = Counter(j[0] for j in jobs)
    assert parts == {"train": 16, "test": 4}
    train_pool = {e["id"] for j in jobs if j[0] == "train" for e in j[3]}
    test_pool = {e["id"] for j in jobs if j[0] == "test" for e in j[3]}
    assert len(train_pool) == 24 and len(test_pool) == 29 and not train_pool & test_pool
    assert all(int(i.split(":s")[1]) <= 21 and "-s200/" not in i for i in train_pool)
    assert {f"thesis-F27-v4-hedge-acc-rls-s{s}/evader:s25" for s in (0, 100, 200)} <= test_pool
    assert all("F27" not in i for i in train_pool)
    assert all(("s200" in j[2]) == (j[0] == "test") for j in jobs)


def test_f37_job_counts_and_switch_partners(mods):
    _, f37 = mods
    jobs = f37.jobs()
    kinds = Counter(j[0] for j in jobs)
    # 9 conditions x 3 seeds; cross bank = 15 campaigns minus own (28 evaders, 7 batches), final set 6 batches.
    # V2_frozen, V1_full, V2_full and V1_live reuse their owners' exploiters.
    assert kinds == {"switch": 54, "fixed": 54, "exploiter": 30, "eval": 54, "pool": 27 * 13}
    sw = {Path(j[1]).name: j[3] for j in jobs if j[0] == "switch"}
    pair = [p["id"] for p in sw["B1_s0_switch_f27_to_plain.json"][0]]
    assert pair == ["thesis-F27-v4-hedge-acc-rls-s100/evader:s25", "thesis-F25-roncero-z22-15s-s100/evader:s25"]
    pair = [p["id"] for p in sw["V2_s200_switch_plain_to_f27.json"][0]]
    assert pair == ["thesis-F33-v7-plain-s0/evader:s25", "thesis-F27-v4-hedge-acc-rls-s0/evader:s25"]
    assert sw["V1_s0_switch_f27_to_plain.json"][4]["times_s"] == [0.5, 1.0, 1.5, 2.0]


def test_f37_pools_exclude_own_campaign_and_exploiters_match_conditions(mods):
    _, f37 = mods
    jobs = f37.jobs()
    for cond, camp in (("B1", "thesis-F25-roncero-z22-15s-s0"), ("V2_frozen", "thesis-F36-v7-est-rls-s0"),
                       ("V3", "thesis-F39-v7-est-gru-s0")):
        for group, n in (("cross", 28), ("final", 22 if cond == "B1" else 24)):
            pool = [e["id"] for j in jobs if j[0] == "pool" and Path(j[1]).name.startswith(f"{cond}_s0_{group}")
                    for e in j[3][0]]
            assert len(pool) == n and not any(i.startswith(camp + "/") for i in pool)
            assert {int(i.split(":s")[1]) for i in pool} == {23, 25}
    ex = {Path(j[1]).name: j[3] for j in jobs if j[0] == "exploiter"}
    assert ex["V2_s0_v7.pt"][2] == "PursuitEvasion" and ex["V2_s0_roncero.pt"][2] == "PursuitEvasionRoncero"
    assert "task.adapt.freeze=false" in ex["V2_s0_v7.pt"][4] and "task.adapt.freeze=true" in ex["V1_s0_v7.pt"][4]
    assert "task.adapt.kind=gru" in ex["V2_s0_v7.pt"][4] and "task.adapt.kind=gru" in ex["V3_s0_v7.pt"][4]
    assert "task.adapt.kind=gru" not in ex["V1_s0_v7.pt"][4]
    assert ex["B1_s100_roncero.pt"][4] == [] and ex["B1_s100_roncero.pt"][3] == 13600
    evals = {Path(j[1]).name: j for j in jobs if j[0] == "eval"}
    frozen = evals["V2_frozen_s0_exploiter_v7.json"]
    assert frozen[2].endswith("V2_s0_v7.pt") and "task.adapt.freeze=true" in frozen[3][3]


def test_f37_analysis_on_synthetic_outputs(mods, tmp_path, monkeypatch):
    import json
    import torch
    _, f37 = mods
    monkeypatch.setattr(f37, "ROOT", str(tmp_path))
    monkeypatch.setattr(f37, "log_progress", lambda *a, **k: None)
    ev = tmp_path / "evals"
    ev.mkdir()
    level = {"B1": 0.5, "B2": 0.6, "V1": 0.7, "V3": 0.72, "V2": 0.8, "V2_frozen": 0.75, "V1_full": 0.71,
             "V2_full": 0.83, "V1_live": 0.74}

    def write(name, j, opp="x/evader:s25", episodes=None):
        (ev / name).write_text(json.dumps({"eval": {"step_dt": 0.02},
                                           "matchups": {opp: {"neutralization_rate": j, "episodes": 4096}}}))
        if episodes is not None:
            torch.save({"episodes": episodes}, ev / name.replace(".json", "_episodes.pt"))

    n = 8
    eps = {"switch_step": torch.tensor([25, 25, 50, 50, 75, 75, 100, 100]), "episode_len": torch.full((n,), 200),
           "capture": torch.tensor([1., 0, 1, 0, 1, 0, 1, 0]), "opp_crash": torch.zeros(n),
           "opp_out_of_bounds": torch.tensor([0., 1, 0, 0, 0, 0, 0, 0])}
    for cond, j in level.items():
        for s in (0, 100, 200):
            for d in ("f27_to_plain", "plain_to_f27"):
                write(f"{cond}_s{s}_switch_{d}.json", j, episodes=eps)
            for t in ("f27", "plain"):
                write(f"{cond}_s{s}_fixed_{t}.json", j)
            for rule in ("v7", "roncero"):
                write(f"{cond}_s{s}_exploiter_{rule}.json", j - 0.1)
            for g in ("cross", "final"):
                write(f"{cond}_s{s}_{g}_batch00.json", j, opp="campA/evader:s25")
                write(f"{cond}_s{s}_{g}_batch01.json", j - 0.2, opp="campB/evader:s23")
    f37.analyse()
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["per_seed"]["B2"]["0"]["post_switch_j"] == pytest.approx(0.625)     # switch-time cells 1, .5, .5, .5
    assert res["mean"]["V2"]["exploitability_v7"] == pytest.approx(0.3)
    assert res["mean"]["V1"]["cross_j"] == pytest.approx(0.6)                      # equal weight per campaign
    assert res["contrasts"]["V2-B2"]["final_j"]["mean"] == pytest.approx(0.2)
    assert "V2-V3" in res["contrasts"] and "V2-V1" not in res["contrasts"]       # GRU picked: RLS contrast vs V3
    assert res["contrasts"]["V3-V1"]["cross_j"]["mean"] == pytest.approx(0.02)
    assert res["contrasts"]["V2_full-V2"]["final_j"]["mean"] == pytest.approx(0.03)
    assert res["contrasts"]["V1_live-V1"]["final_j"]["mean"] == pytest.approx(0.04)
    assert res["contrasts"]["V2-V1_live"]["final_j"]["mean"] == pytest.approx(0.06)
    assert (tmp_path / "summary.md").read_text().startswith("# F37 final evaluation")


def test_f39_head_to_head_jobs_and_rule(mods, tmp_path, monkeypatch):
    import json
    import torch
    import f39_gru_sp as f39
    _, f37 = mods
    hj = f39.h2h_jobs()
    assert {j[0] for j in hj} == {"switch", "fixed", "pool"}
    assert {Path(j[1]).name.split("_")[0] for j in hj} == {"V1", "V3"}
    assert not any("_cross_" in j[1] for j in hj) and len(hj) == 2 * 3 * (4 + 6)
    names = {Path(j[1]).name for j in f37.jobs()}
    assert {Path(j[1]).name for j in hj} <= names                                # F37 reuses the outputs
    monkeypatch.setattr(f37, "ROOT", str(tmp_path))
    monkeypatch.setattr(f39, "DECISION", str(tmp_path / "decision.json"))
    ev = tmp_path / "evals"
    ev.mkdir()
    n = 4
    for cond, cap in (("V1", [1., 1, 0, 0]), ("V3", [1., 1, 1, 0])):
        eps = {"switch_step": torch.tensor([25, 25, 50, 50]), "episode_len": torch.full((n,), 200),
               "capture": torch.tensor(cap), "opp_crash": torch.zeros(n), "opp_out_of_bounds": torch.zeros(n)}
        for s in (0, 100, 200):
            for d in ("f27_to_plain", "plain_to_f27"):
                (ev / f"{cond}_s{s}_switch_{d}.json").write_text(json.dumps({"matchups": {"x": {"neutralization_rate": 0.5}}}))
                torch.save({"episodes": eps}, ev / f"{cond}_s{s}_switch_{d}_episodes.pt")
            (ev / f"{cond}_s{s}_final_batch00.json").write_text(
                json.dumps({"matchups": {"c/evader:s25": {"neutralization_rate": 0.6, "episodes": 4096}}}))
    d = f39.decide()
    assert d["score"]["V1"] == pytest.approx((0.5 + 0.6) / 2) and d["score"]["V3"] == pytest.approx((0.75 + 0.6) / 2)
    assert d["winner"] == "gru"


def test_f36_overrides_follow_the_decision(mods, tmp_path, monkeypatch):
    import json
    import importlib
    import f39_gru_sp as f39
    f39 = importlib.reload(f39)                                                  # undo the fixture's stubs
    f34, _ = mods
    monkeypatch.setattr(f39, "DECISION", str(tmp_path / "decision.json"))
    monkeypatch.setattr(f39, "overrides", lambda freeze: {"pursuer": ["gru", str(freeze)]})
    with pytest.raises(RuntimeError):
        f39.f36_overrides()
    (tmp_path / "decision.json").write_text(json.dumps({"winner": "mlp"}))
    assert "task.adapt.freeze=false" in f39.f36_overrides()["pursuer"]
    (tmp_path / "decision.json").write_text(json.dumps({"winner": "gru"}))
    assert f39.f36_overrides(freeze=True)["pursuer"] == ["gru", "True"]


def test_f37_full_mlp_swap_conditions(mods):
    _, f37 = mods
    jobs = f37.jobs()
    evals = {Path(j[1]).name: j for j in jobs if j[0] == "eval"}
    for cond, camp, freeze, owner in (("V1_full", "thesis-F35-v7-est-fixed-s0", "true", "V1"),
                                      ("V2_full", "thesis-F36-v7-est-rls-s0", "false", "V2")):
        e = evals[f"{cond}_s0_exploiter_v7.json"]
        assert e[2].endswith(f"{owner}_s0_v7.pt")                                   # owner's exploiter, none new
        ov = e[3][3]
        assert any(o.endswith("F38_gru_estimator/models/nf_dvel_H10_full.pt") for o in ov)
        assert f"task.adapt.freeze={freeze}" in ov and "task.adapt.kind=nf" in ov
        sw = [j for j in jobs if j[0] == "switch" and Path(j[1]).name.startswith(f"{cond}_s0_")]
        assert len(sw) == 2 and sw[0][3][1] == f"/ck/{camp}/pursuer24.pt"


def test_f37_v1_live_is_f35_with_rls_on_at_test_only(mods):
    _, f37 = mods
    jobs = f37.jobs()
    v1 = {Path(j[1]).name.replace("V1_", "", 1): j for j in jobs if Path(j[1]).name.startswith("V1_s")}
    live = {Path(j[1]).name.replace("V1_live_", "", 1): j for j in jobs if Path(j[1]).name.startswith("V1_live_")}
    assert live.keys() == {k for k, j in v1.items() if j[0] != "exploiter"}          # no new exploiters
    for name, j in live.items():
        assert j[0] == v1[name][0] and j[3][1] == v1[name][3][1]                       # same checkpoint
        assert j[3][0] == v1[name][3][0]                                               # same opponents
        assert "task.adapt.freeze=false" in j[3][3] and "task.adapt.freeze=true" in v1[name][3][3]
        assert [o for o in j[3][3] if "freeze" not in o] == [o for o in v1[name][3][3] if "freeze" not in o]
    assert live["s0_exploiter_v7.json"][2].endswith("V1_s0_v7.pt")


def test_f37_v2_uniform_is_d4_gamma1_with_v2_evaluation(mods, monkeypatch):
    _, f37 = mods
    import f37_uniform_eval as uni
    camps, p_ov, e_ov, owner, _ = f37.arm("V2_uniform")
    v2 = f37.arm("V2")
    assert camps == tuple(f"thesis-D4-hedge-g10-s{s}" for s in (0, 100, 200))
    assert (p_ov, e_ov) == (v2[1], v2[2]) and owner == "V2_uniform"
    assert "V2_uniform" not in f37.CONDS
    jobs = uni.jobs()
    assert Counter(j[0] for j in jobs) == {"switch": 6, "fixed": 6, "exploiter": 6, "eval": 6, "pool": 45}
    assert all(os.path.basename(j[1]).startswith("V2_uniform_s") for j in jobs)
    cross = {e["id"].split("/")[0] for j in jobs if "_s0_cross_" in j[1] for e in j[3][0]}
    assert len(cross) == 15 and not any("D4" in c for c in cross)
    sw = [j for j in jobs if j[0] == "switch"]
    assert [e["id"] for e in sw[0][3][0]] == [e["id"] for e in f37.jobs(("V2",), ("switch",))[0][3][0]]


def test_d5_uniform_v1_b2_arms_match_v1_b2_evaluation(mods):
    _, f37 = mods
    import d5_uniform_v1_b2 as d5
    import f37_uniform_eval as uni
    for cond, base, tag in (("V1_uniform", "V1", "est-fixed"), ("B2_uniform", "B2", "plain")):
        camps, p_ov, e_ov, owner, plain = f37.arm(cond)
        b = f37.arm(base)
        assert camps == tuple(f"thesis-D5-uniform-{tag}-s{s}" for s in (0, 100, 200)) == d5.ARMS[cond][0]
        assert (p_ov, e_ov, plain) == (b[1], b[2], b[4]) and owner == cond and cond not in f37.CONDS
        jobs = uni.jobs(cond)
        assert Counter(j[0] for j in jobs) == {"switch": 6, "fixed": 6, "exploiter": 6, "eval": 6, "pool": 45}
        assert all(os.path.basename(j[1]).startswith(f"{cond}_s") for j in jobs)
        cross = {e["id"].split("/")[0] for j in jobs if "_s0_cross_" in j[1] for e in j[3][0]}
        assert len(cross) == 15 and not any("D5" in c for c in cross)
    assert d5.ARMS["V1_uniform"][1]() == f37.f34.estimator_overrides(True)
    assert d5.ARMS["B2_uniform"][1]() is None


def test_d6_uniform_gru_rls_jobs_and_banks(mods):
    _, f37 = mods
    import d6_uniform_gru_rls as d6
    import f37_uniform_eval as uni

    camps, p_ov, e_ov, owner, _ = f37.arm(d6.COND)
    assert camps == d6.CAMPAIGNS and owner == d6.COND and d6.COND not in f37.CONDS
    for role, ov in (("pursuer", p_ov), ("evader", e_ov)):
        assert "task.adapt.freeze=false" in ov
        assert "task.adapt.kind=gru" in ov and d6.THRUST in ov
        assert ("task.adapt.enabled=true" if role == "pursuer" else "task.adapt.opp_side=true") in ov
    jobs = uni.jobs(d6.COND)
    assert Counter(j[0] for j in jobs) == {"switch": 6, "fixed": 6, "exploiter": 6, "eval": 6, "pool": 45}
    for kind, _, _, args in jobs:
        assert d6.THRUST in (args[4] if kind == "exploiter" else args[3])
        assert "task.adapt.freeze=false" in (args[4] if kind == "exploiter" else args[3])
    bank_jobs = d6.bank_jobs()
    assert len(bank_jobs) == 12
    for seed, campaign in zip(d6.SEEDS, camps):
        variant = [p for j in bank_jobs if f"d6_s{seed}_cross_variant_" in j[1] for p in j[3][0]]
        cross_seed = [p for j in bank_jobs if f"d6_s{seed}_cross_seed_" in j[1] for p in j[3][0]]
        assert len(variant) == 9
        assert {p["id"].split("/")[0] for p in cross_seed} == set(camps) - {campaign}
        assert all(p["metadata"]["stage"] == 23 for p in variant + cross_seed)
        assert all(j[3][1] == f37._pursuer_ckpt(campaign) and d6.THRUST in j[3][3]
                   for j in bank_jobs if f"d6_s{seed}_" in j[1])


def test_d6_smoke_uses_uniform_live_gru_and_thrust(mods, monkeypatch):
    import d6_uniform_gru_rls as d6
    from types import SimpleNamespace

    calls = []
    monkeypatch.setattr(d6.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(d6, "run_campaign", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(d6, "wait_campaign", lambda name: None)
    monkeypatch.setattr(d6, "check_campaign_log", lambda name, stages: None)
    monkeypatch.setattr(d6, "log_progress", lambda message: None)
    d6.run_d6(SimpleNamespace(smoke=True))
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (d6.SMOKE, d6.THESIS_TASK, 0)
    assert kwargs["smoke_stages"] == 2
    assert kwargs["campaign_overrides"] == {"hedge_gamma": 1.0, "wandb_mode": "disabled"}
    assert all(d6.THRUST in ov and "task.adapt.freeze=false" in ov
               for ov in kwargs["role_overrides"].values())


def test_d6_campaign_log_requires_both_roles_and_modes(mods, monkeypatch, tmp_path):
    import d6_uniform_gru_rls as d6
    monkeypatch.setattr(d6.common, "SELFPLAY_OUT", str(tmp_path))
    path = tmp_path / "smoke_log.txt"
    entries = []
    for stage, role in ((0, "pursuer"), (1, "evader")):
        for mode in ("train", "eval"):
            entries.append(
                f"Passing the following args to the base kit application: stage{stage}_{role}_{mode}_out.json "
                f"{d6.THRUST} task.adapt.kind=gru task.adapt.freeze=false wandb.mode=disabled\n{d6.THRUST_LOG}\n"
            )
    path.write_text("".join(entries))
    d6.check_campaign_log("smoke", 2)
    path.write_text("".join(entries[:-1]))
    with pytest.raises(RuntimeError, match="missing verified"):
        d6.check_campaign_log("smoke", 2)


def test_d6_rejects_missing_or_short_evaluation_matchups(mods, tmp_path):
    import json
    import d6_uniform_gru_rls as d6

    path = tmp_path / "eval.json"
    job = ("pool", str(path), None, ([{"id": "evader"}], "checkpoint", 0, [], None))
    path.write_text(json.dumps({"matchups": {"evader": {"episodes": 2048}}}))
    d6.validate_jobs([job])
    path.write_text(json.dumps({"matchups": {"evader": {"episodes": 2047}}}))
    with pytest.raises(RuntimeError, match="only 2047"):
        d6.validate_jobs([job])
    path.write_text(json.dumps({"matchups": {"wrong": {"episodes": 2048}}}))
    with pytest.raises(RuntimeError, match="expected matchups"):
        d6.validate_jobs([job])


def test_d6_evaluation_log_requires_successful_configured_worker(mods, tmp_path):
    import d6_uniform_gru_rls as d6

    path = tmp_path / "eval.json"
    log = tmp_path / "eval_log.txt"
    job = ("pool", str(path), None, ())
    good = (f"### attempt 0\nrun_stage.py {d6.THRUST} task.adapt.kind=gru task.adapt.freeze=false wandb.mode=disabled\n"
            f"{d6.THRUST_LOG}\n### exit 0 after 1 s\n")
    log.write_text(good)
    d6.audit_job_logs([job])
    log.write_text(good + "### attempt 1\n### exit 1 after 1 s\n")
    with pytest.raises(RuntimeError, match="missing successful"):
        d6.audit_job_logs([job])


def test_d6_analysis_reports_matched_contrasts_and_banks(mods, monkeypatch, tmp_path):
    import json
    import d6_uniform_gru_rls as d6
    import final_results_figs as figs

    metrics = ("post_switch_j", "failure_penalized_time_s", "exploitability_thesis", "exploitability_roncero",
               "final_j", "cross_j", "common_j", "apf_j")
    baseline = {arm: {"per_seed": {str(s): {m: 0.1 for m in metrics} for s in d6.SEEDS}}
                for arm in ("V2_uniform", "V1_uniform", "B2_uniform")}
    (tmp_path / "final_results.json").write_text(json.dumps({"conditions": baseline}))
    monkeypatch.setattr(figs, "OUT", str(tmp_path))
    monkeypatch.setattr(d6, "ROOT", str(tmp_path))
    monkeypatch.setattr(d6, "RESULTS", str(tmp_path / "results.json"))
    monkeypatch.setattr(d6, "validate_jobs", lambda jobs: None)
    monkeypatch.setattr(d6, "audit_job_logs", lambda jobs: None)
    monkeypatch.setattr(figs, "pools", lambda cond, seed: {k: {"j": 0.5} for k in ("final", "cross", "common")})
    monkeypatch.setattr(figs, "switch_breakdown", lambda cond, seed: (
        {t: {"post_switch_j": 0.5, "failure_penalized_time_s": 1.0} for t in figs.SWITCH_STEPS}, {}))
    monkeypatch.setattr(figs, "exploiter", lambda cond, seed, rule: {"j": 0.5})
    monkeypatch.setattr(figs, "apf", lambda cond, seed: {"j": 0.5})
    matchup = {"neutralization_rate": 0.5, "capture_rate": 0.4, "outcomes": {"timeout": 0.5}, "episodes": 2048}
    monkeypatch.setattr(d6.banks, "_legacy_f25_records", lambda cond, seed, opps: {
        p["id"]: (matchup, "f25.json") for p in opps})
    jobs = []
    for seed in d6.SEEDS:
        for group, count in (("cross_variant", 9), ("cross_seed", 2)):
            path = tmp_path / f"d6_s{seed}_{group}_batch00.json"
            path.write_text(json.dumps({"matchups": {f"campaign{i}/evader:s23": matchup for i in range(count)}}))
            jobs.append(("pool", str(path), None, ()))
    d6.analyse(jobs)
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["contrasts"]["V2_uniform"]["common_j"]["per_seed"] == pytest.approx([0.4, 0.4, 0.4])
    assert len(result["per_seed"]["0"]["cross_variant"]["matchups"]) == 12
    assert len(result["per_seed"]["0"]["cross_seed"]["matchups"]) == 2
    assert (tmp_path / "summary.md").is_file()


def test_f37_uniform_bank_job_design(mods):
    _, f37 = mods
    import f37_uniform_banks as banks

    jobs = banks.jobs()
    assert len(jobs) == 45
    assert Counter(j[0] for j in jobs) == {"pool": 45}
    for cond in banks.ARMS:
        campaigns, p_ov, *_ = f37.arm(cond)
        for seed, campaign in zip(f37.SEEDS, campaigns):
            cross_variant, cross_seed = banks.banks(cond, seed)
            assert len(cross_variant) == 9
            assert len(cross_seed) == 2
            if cond == "B1":
                assert not any("F25" in opponent["id"] for opponent in cross_variant)
                expected_variant_campaigns = {
                    other_campaign
                    for other in banks.UNIFORM_ARMS
                    for other_campaign in f37.arm(other)[0]
                }
                assert {op["id"].split("/")[0] for op in cross_variant} == expected_variant_campaigns
                assert {op["id"].split("/")[0] for op in cross_seed} == set(f37.F25) - {campaign}
                expected_jobs = 3
            else:
                assert all("F25" in opponent["id"] for opponent in cross_variant[:3])
                expected_variant_campaigns = {
                    other_campaign
                    for other in banks.UNIFORM_ARMS if other != cond
                    for other_campaign in f37.arm(other)[0]
                }
                assert {op["id"].split("/")[0] for op in cross_variant[3:]} == expected_variant_campaigns
                assert {op["id"].split("/")[0] for op in cross_seed} == set(campaigns) - {campaign}
                expected_jobs = 4
            assert all(campaign not in opponent["id"] for opponent in cross_variant)
            target_jobs = [j for j in jobs if f"uvb_{cond}_s{seed}_" in j[1]]
            assert len(target_jobs) == expected_jobs
            assert all(j[3][1] == f37._pursuer_ckpt(campaign) and j[3][3] == p_ov for j in target_jobs)


def test_f37_uniform_bank_aggregation_keeps_campaigns_separate(mods, monkeypatch, tmp_path):
    _, f37 = mods
    import f37_uniform_banks as banks

    monkeypatch.setattr(f37, "SEEDS", (0, 100, 200))
    monkeypatch.setattr(banks, "ARMS", ("arm",))
    monkeypatch.setattr(banks, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(banks, "RESULTS_PATH", str(tmp_path / "results.json"))

    def matchup(j):
        return {"neutralization_rate": j, "capture_rate": j, "outcomes": {"timeout": 1 - j}, "episodes": 2048}

    for seed in f37.SEEDS:
        variant = [f"F25_s{i}/evader:s23" for i in range(3)]
        variant += [f"other{i}/evader:s23" for i in range(6)]
        cross_seed = [f"arm_s{i}/evader:s23" for i in range(2)]
        monkeypatch.setattr(banks, "banks", lambda cond, s, v=variant, cs=cross_seed: (
            [{"id": opponent} for opponent in v], [{"id": opponent} for opponent in cs]
        ))
        monkeypatch.setattr(banks, "_legacy_f25_records", lambda cond, s, opponents: {
            opponent["id"]: (matchup(1.0), "reused.json")
            for opponent in opponents if opponent["id"].startswith("F25_")
        })
        monkeypatch.setattr(banks, "_new_records", lambda cond, s, group, opponents: {
            opponent["id"]: (matchup(0.0), "new.json")
            for opponent in (opponents[3:] if group == "cross_variant" else opponents)
        })

    results = banks.analyse()
    aggregate = results["conditions"]["arm"]["per_seed"]["0"]["cross_variant"]
    assert aggregate["J"] == pytest.approx(1 / 3)
    assert len(aggregate["source_means"]) == 9
    assert set(aggregate["source_means"]) == {f"F25_s{i}" for i in range(3)} | {f"other{i}" for i in range(6)}
