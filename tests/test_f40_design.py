"""F40 checks: switch-step reconstruction matches the opponent bank, grids and the recording job."""
from pathlib import Path

import pytest
import torch

THESIS = Path(__file__).resolve().parents[1] / "scripts/experiments/thesis"


@pytest.fixture
def f40(monkeypatch):
    monkeypatch.syspath_prepend(str(THESIS))
    monkeypatch.syspath_prepend(str(THESIS / "exps"))
    import f40_readout_rules
    return f40_readout_rules


def test_switch_steps_match_the_opponent_bank(f40):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "opponents", Path(__file__).resolve().parents[1] / "omni_drones/utils/selfplay/opponents.py")
    order = torch.randperm(f40.SWITCH_ENVS, generator=torch.Generator(device="cpu").manual_seed(f40.SWITCH_SEED))
    want = torch.ceil(torch.tensor(f40.SWITCH_TIMES)[order % 4] / 0.02).long()       # OpponentBank.assign / update_switch
    envs = torch.linspace(0, f40.SWITCH_ENVS - 1, f40.SWITCH_ENVS).long().unique()   # run_stage's recorded envs
    got = f40.switch_steps({"step_dt": 0.02, "envs": envs})
    assert torch.equal(got, want[envs]) and set(got.tolist()) == {25, 50, 75, 100}


def test_grids_and_kwargs(f40):
    assert len(f40.GRIDS["kf"]) == 16 and len(f40.GRIDS["bocpd"]) == 9 and len(f40.GRIDS["bank"]) == 9
    assert f40._kw("NF", "fixed", {})["freeze"] is True
    assert f40._kw("GRU_cap", "kf", {"kf_lambda": 0.01, "kf_q": 0.0})["update"] == "kf"
    assert f40._kw("NF", "rls", {})["forgetting"] == 0.999


def test_record_switch_uses_f37_v1_s0_pairs(f40, monkeypatch):
    import common
    import f34_estimator_v7 as f34

    def fake(tag, role):
        stages = range(0, 25, 2) if role == "pursuer" else range(1, 26, 2)
        return [{"id": f"{tag}/{role}:s{s}", "kind": "rl", "checkpoint_path": f"/ck/{tag}/{role}{s}.pt",
                 "metadata": {"campaign": tag, "stage": s}} for s in stages]

    monkeypatch.setattr(common, "rl_policies", fake)
    monkeypatch.setattr(f34, "estimator_overrides", lambda freeze: {"pursuer": [f"freeze={freeze}"], "evader": []})
    calls = []
    monkeypatch.setattr(f40, "evaluate", lambda out, opps, **kw: calls.append((out, [o["id"] for o in opps], kw)))
    monkeypatch.setattr(f40, "_switch_traj", lambda d: f"/nonexistent/{d}.pt")
    f40.record_switch()
    assert len(calls) == 2
    out, ids, kw = calls[0]
    assert ids == ["thesis-F27-v4-hedge-acc-rls-s100/evader:s25", "thesis-F33-v7-plain-s100/evader:s25"]
    assert kw["policy_ckpt"] == "/ck/thesis-F35-v7-est-fixed-s0/pursuer24.pt" and kw["num_envs"] == 1024
    assert kw["switch"]["seed"] == 401 and "freeze=True" in kw["extra"]
