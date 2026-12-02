import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
from hydra import compose, initialize_config_dir

_ROOT = Path(__file__).resolve().parents[1]
_THESIS = _ROOT / "scripts/experiments/thesis"
sys.path[:0] = [str(_THESIS), str(_THESIS / "exps")]
import f32_v8_pilots as f32  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    monkeypatch.setattr(f32, "log_progress", lambda *a, **k: None)


def _task(name):
    with initialize_config_dir(config_dir=str(_ROOT / "cfg"), version_base=None):
        return compose(config_name=f"task/{name}").task


@pytest.mark.parametrize("name,step", [("PursuitEvasionV8a", 1.5), ("PursuitEvasionV8b", 2.0)])
def test_v8_only_changes_survival(name, step):
    v5, v8 = _task("PursuitEvasionV5"), _task(name)
    assert v8.reward_step == step
    v5.reward_step = step
    assert v5 == v8


@pytest.mark.parametrize("smoke", [True, False])
def test_both_arms_match_f30_setup(smoke):
    with patch.object(f32, "run_campaign") as run, patch.object(f32.f14, "_wait_campaign") as wait, \
            patch.object(f32, "analyse") as an:
        f32.run_f32(SimpleNamespace(smoke=smoke))
    expected = [] if smoke else [
        call(c, f32.f28.RULES + [f"wandb.group={c}"], dict(f32.f28._cfg(0, 12), task=t, wandb_mode="online"),
             role_overrides=f32.f28.ROLE_OVERRIDES) for t, c in f32.ARMS.values()]
    assert run.call_args_list == expected
    assert wait.call_args_list == ([] if smoke else [call(c) for _, c in f32.ARMS.values()])
    assert an.call_count == (0 if smoke else 1)
    assert set(f32.CONTROLS) == {"v5", "v6b", "v7"}
