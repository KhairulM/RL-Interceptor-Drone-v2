import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
from hydra import compose, initialize_config_dir

_ROOT = Path(__file__).resolve().parents[1]
_THESIS = _ROOT / "scripts/experiments/thesis"
sys.path[:0] = [str(_THESIS), str(_THESIS / "exps")]
import f31_v7_pilot as f31  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    monkeypatch.setattr(f31, "log_progress", lambda *a, **k: None)


def _task(name):
    with initialize_config_dir(config_dir=str(_ROOT / "cfg"), version_base=None):
        return compose(config_name=f"task/{name}").task


def test_v7_only_raises_survival_to_1_25():
    v5, v7 = _task("PursuitEvasionV5"), _task("PursuitEvasionV7")
    assert v7.reward_step == 1.25
    v5.reward_step = 1.25
    assert v5 == v7


@pytest.mark.parametrize("smoke", [True, False])
def test_campaign_matches_f30_setup(smoke):
    with patch.object(f31, "run_campaign") as run, patch.object(f31.f14, "_wait_campaign") as wait, \
            patch.object(f31, "analyse") as an:
        f31.run_f31(SimpleNamespace(smoke=smoke))
    c = f31.CAMPAIGN
    cfg = dict(f31.f28._cfg(0, 12), task="PursuitEvasionV7", wandb_mode="online")
    assert run.call_args_list == ([] if smoke else [
        call(c, f31.f28.RULES + [f"wandb.group={c}"], cfg, role_overrides=f31.f28.ROLE_OVERRIDES)])
    assert wait.call_args_list == ([] if smoke else [call(c)])
    assert an.call_count == (0 if smoke else 1)
    assert f31.CONTROLS == {"v5": "thesis-F28-v5-surv05-hedge-acc-rls-s0",
                            "v6b": "thesis-F30-v6b-surv10-hedge-acc-rls-s0"}
