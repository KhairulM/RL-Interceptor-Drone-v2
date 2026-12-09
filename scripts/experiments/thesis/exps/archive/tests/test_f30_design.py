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
import f30_v6_pilots as f30  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    """Keep design tests out of experiments/thesis/driver_log.txt."""
    monkeypatch.setattr(f30, "log_progress", lambda *a, **k: None)


def _task(name):
    with initialize_config_dir(config_dir=str(_ROOT / "cfg"), version_base=None):
        return compose(config_name=f"task/{name}").task


def test_v6a_only_neutralises_arena_exit():
    v5, v6a = _task("PursuitEvasionV5"), _task("PursuitEvasionV6a")
    assert v6a.ablation.oob_neutral and not v5.ablation.oob_neutral
    v5.ablation.oob_neutral = True
    assert v5 == v6a


def test_v6b_only_raises_survival_to_1():
    v5, v6b = _task("PursuitEvasionV5"), _task("PursuitEvasionV6b")
    assert v6b.reward_step == 1.0 and v5.reward_step == 0.5
    v5.reward_step = 1.0
    assert v5 == v6b


def test_arms_match_f28_except_task():
    assert f30.CONTROL == "thesis-F28-v5-surv05-hedge-acc-rls-s0"
    assert f30.RULES == f30.f28.RULES and f30.ROLE_OVERRIDES == f30.f28.ROLE_OVERRIDES
    for task, _ in f30.ARMS.values():
        assert f30._cfg(task, 0, 12) == dict(f30.f28._cfg(0, 12), task=task)


@pytest.mark.parametrize("smoke", [True, False])
def test_smoke_then_both_arms_then_analysis(smoke):
    with patch.object(f30, "_smoke") as sm, patch.object(f30, "run_campaign") as run, \
            patch.object(f30.f14, "_wait_campaign") as wait, patch.object(f30, "analyse") as an:
        f30.run_f30(SimpleNamespace(smoke=smoke))
    sm.assert_called_once()
    expected = [] if smoke else [
        call(c, f30.RULES + [f"wandb.group={c}"], dict(f30._cfg(t, 0, 12), wandb_mode="online"),
             role_overrides=f30.ROLE_OVERRIDES) for t, c in f30.ARMS.values()]
    assert run.call_args_list == expected
    assert wait.call_args_list == ([] if smoke else [call(c) for _, c in f30.ARMS.values()])
    assert an.call_count == (0 if smoke else 1)


@pytest.mark.skipif(not os.path.isfile(os.path.join(f30.common.SELFPLAY_OUT, f30.CONTROL, "DONE")),
                    reason="F28 outputs not present")
def test_control_measures_match_f28_pilot():
    m = f30.f28.campaign_measures(f30.CONTROL)
    assert round(m["diag_gen4_6_mean"], 3) == 0.847
