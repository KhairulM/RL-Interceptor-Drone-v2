"""Design checks for D4's shared Hedge-gamma sweep and evaluation bank."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

THESIS = Path(__file__).resolve().parents[1] / "scripts/experiments/thesis"


@pytest.fixture
def d4mods(monkeypatch):
    monkeypatch.syspath_prepend(str(THESIS))
    monkeypatch.syspath_prepend(str(THESIS / "exps"))
    import common
    import d4_hedge_uniform_floor as d4
    import f33_plain_v7 as f33
    import f35_f36_estimator_sp as f3536

    def fake_rl(tag, role):
        stages = range(0, 25, 2) if role == "pursuer" else range(1, 26, 2)
        return [
            {"id": f"{tag}/{role}:s{stage}", "kind": "rl", "checkpoint_path": f"/ck/{tag}/{role}{stage}.pt",
             "metadata": {"campaign": tag, "stage": stage}}
            for stage in stages
        ]

    monkeypatch.setattr(common, "rl_policies", fake_rl)
    monkeypatch.setattr(common, "CAMPAIGNS", {})
    return common, d4, f33, f3536


def test_d4_gamma_arms_reuse_f36_at_point_seven(d4mods):
    _, d4, _, f3536 = d4mods
    assert d4.GAMMAS == (0.0, 0.3, 0.5, 0.7, 1.0)
    assert d4.SEEDS == (0, 100, 200)
    for seed, f36_campaign in zip(d4.SEEDS, f3536.campaigns("F36")):
        assert d4.campaign_name(0.7, seed) == f36_campaign
    assert d4.campaign_name(0.3, 100) == "thesis-D4-hedge-g03-s100"


def test_d4_bank_is_f25_f33_stages_23_and_25(d4mods):
    _, d4, _, _ = d4mods
    bank = d4.evaluation_bank()
    assert len(bank) == 12
    assert {p["metadata"]["family"] for p in bank} == {"F25", "F33"}
    assert {p["metadata"]["stage"] for p in bank} == {23, 25}
    assert all("F36" not in p["id"] for p in bank)
    assert sum(p["metadata"]["family"] == "F25" for p in bank) == 6
    assert sum(p["metadata"]["family"] == "F33" for p in bank) == 6


def test_d4_family_scores_are_equal_weighted(d4mods):
    _, d4, _, _ = d4mods
    bank = d4.evaluation_bank()
    values = {p["id"]: (0.2 if p["metadata"]["family"] == "F25" else 0.8) for p in bank}
    scores = d4.family_macro_scores(values, bank)
    assert scores == {"F25": 0.2, "F33": 0.8, "common_bank": 0.5}


def test_d4_only_waits_for_retained_f39_decision(d4mods, tmp_path, monkeypatch):
    _, d4, _, _ = d4mods
    decision = tmp_path / "decision.json"
    decision.write_text('{"winner": "mlp"}')
    monkeypatch.setattr(d4.f39, "DECISION", str(decision))
    monkeypatch.setattr(d4.f39, "winner", lambda: "mlp")
    monkeypatch.setattr(d4.time, "sleep", lambda _: pytest.fail("unexpectedly waited for other results"))

    d4.wait_for_prerequisites()


def test_d4_in_campaign_pair_is_p24_vs_e23(d4mods, monkeypatch):
    common, d4, _, _ = d4mods
    p24 = {"id": "p24", "kind": "rl", "metadata": {"stage": 24}}
    e23 = {"id": "e23", "kind": "rl", "metadata": {"stage": 23}}
    monkeypatch.setattr(common, "campaign_db", lambda _: ([p24], [e23], {
        "p24|e23": {"neutralization_rate": 0.625},
    }))
    assert d4.in_campaign_score("campaign") == pytest.approx(0.625)


def test_run_campaign_passes_campaign_override(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(THESIS))
    import common

    output = tmp_path / "selfplay"
    slot = tmp_path / "slot.lock"
    slot.write_text("test")
    monkeypatch.setattr(common, "SELFPLAY_OUT", str(output))
    monkeypatch.setattr(common, "_acquire_isaac_slot", lambda: str(slot))
    monkeypatch.setattr(common, "log_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(common, "_clean_env", lambda: {})
    captured = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(common.subprocess, "run", fake_run)
    common.run_campaign("test-campaign", "PursuitEvasion", 0, campaign_overrides={"hedge_gamma": 0.3})
    assert "hedge_gamma=0.3" in captured["args"]
    assert (output / "test-campaign" / "DONE").is_file()
