import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
from hydra import compose, initialize_config_dir

_ROOT = Path(__file__).resolve().parents[1]
_THESIS = _ROOT / "scripts/experiments/thesis"
sys.path[:0] = [str(_THESIS), str(_THESIS / "exps")]
import f28_v5_survival as f28  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    """Keep design tests out of experiments/thesis/driver_log.txt."""
    monkeypatch.setattr(f28, "log_progress", lambda *a, **k: None)


def _task(name):
    with initialize_config_dir(config_dir=str(_ROOT / "cfg"), version_base=None):
        return compose(config_name=f"task/{name}").task


def test_v5_only_raises_evader_survival():
    v4, v5 = _task("PursuitEvasionV4"), _task("PursuitEvasionV5")
    assert v5.reward_step == 0.5 and v4.reward_step == 0.1
    v4.reward_step = 0.5
    assert v4 == v5


def test_pilot_matches_f27_s0_except_task_and_length():
    assert f28.CONTROL == "thesis-F27-v4-hedge-acc-rls-s0" and f28.CAMPAIGN not in f28.f27.CAMPAIGNS
    assert f28.RULES == f28.f27.RULES and f28.ROLE_OVERRIDES == f28.f27.ROLE_OVERRIDES
    assert f28._cfg(0, 12) == dict(f28.f27._cfg(0, 12), task="PursuitEvasionV5")
    cfg = f28._cfg(0, 12)
    assert (cfg["seed"], cfg["n_stages"], cfg["max_total_stages"], cfg["frames_per_stage"]) == (0, 12, 12, 50_000_000)
    assert cfg["pursuer_sampler"] == cfg["evader_sampler"] == "hedge"


@pytest.mark.parametrize("smoke", [True, False])
def test_smoke_gate_then_pilot_then_analysis(smoke):
    with patch.object(f28, "_smoke") as sm, patch.object(f28, "run_campaign") as run, \
            patch.object(f28.f14, "_wait_campaign") as wait, patch.object(f28, "analyse") as an:
        f28.run_f28(SimpleNamespace(smoke=smoke))
    sm.assert_called_once()
    c = f28.CAMPAIGN
    expected = [] if smoke else [call(c, f28.RULES + [f"wandb.group={c}"], dict(f28._cfg(0, 12), wandb_mode="online"),
                                      role_overrides=f28.ROLE_OVERRIDES)]
    assert run.call_args_list == expected
    assert wait.call_args_list == ([] if smoke else [call(c)])
    assert an.call_count == (0 if smoke else 1)


@pytest.mark.skipif(not os.path.isdir(os.path.join(f28.common.SELFPLAY_OUT, f28.CONTROL, "db")),
                    reason="F27 seed 0 outputs not present")
def test_measures_reproduce_registered_f27_reference():
    m = f28.campaign_measures(f28.CONTROL)
    assert [round(x, 2) for x in m["diag"][1:]] == [0.22, 0.23, 0.98, 0.96, 0.87]
    assert round(m["diag_gen4_6_mean"], 2) == 0.94
    assert round(m["upper_evader_gen4_6_mean"], 3) == 0.324
    assert round(m["evader_gen4_6_cost_per_step"], 3) == 0.397
    assert [round(x, 2) for x in m["diag_timeout"][1:]] == [0.77, 0.05, 0, 0, 0]
