import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_THESIS = _ROOT / "scripts/experiments/thesis"
sys.path[:0] = [str(_THESIS), str(_THESIS / "exps")]
import f29_v3b_plain as f29  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    """Keep design tests out of experiments/thesis/driver_log.txt."""
    monkeypatch.setattr(f29, "log_progress", lambda *a, **k: None)


def test_matches_f24_s0_without_estimator():
    assert f29.CONTROL == "thesis-F24-v3b-hedge-acc-rls-s0" and f29.CAMPAIGN not in f29.f24.CAMPAIGNS
    assert f29.TASK == "PursuitEvasionV3b" and f29.RULES == f29.f24.V3_RULES
    cfg = f29._cfg(0, 26)
    assert cfg == f29.f24._cfg(0, 26)
    assert (cfg["seed"], cfg["n_stages"], cfg["max_total_stages"], cfg["frames_per_stage"]) == (0, 26, 26, 50_000_000)
    assert cfg["pursuer_sampler"] == cfg["evader_sampler"] == "hedge"


@pytest.mark.parametrize("smoke", [True, False])
def test_smoke_then_campaign_without_role_overrides(smoke):
    with patch.object(f29, "_smoke") as sm, patch.object(f29, "run_campaign") as run, \
            patch.object(f29.f14, "_wait_campaign") as wait, patch.object(f29, "analyse") as an:
        f29.run_f29(SimpleNamespace(smoke=smoke))
    sm.assert_called_once()
    c = f29.CAMPAIGN
    expected = [] if smoke else [call(c, f29.RULES + [f"wandb.group={c}"], dict(f29._cfg(0, 26), wandb_mode="online"))]
    assert run.call_args_list == expected          # no role_overrides: no estimator, no RLS
    assert wait.call_args_list == ([] if smoke else [call(c)])
    assert an.call_count == (0 if smoke else 1)


@pytest.mark.skipif(not os.path.isdir(os.path.join(f29.common.SELFPLAY_OUT, f29.CONTROL, "db")),
                    reason="F24 seed 0 outputs not present")
def test_control_matrix_is_13x13():
    m = f29.win_matrix(f29.CONTROL)
    assert len(m["pursuer_win_roncero"]) == 13 and len(m["pursuer_win_roncero"][0]) == 13
