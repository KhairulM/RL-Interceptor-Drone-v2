import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest

_THESIS = Path(__file__).resolve().parents[1] / "scripts/experiments/thesis"
sys.path[:0] = [str(_THESIS), str(_THESIS / "exps")]
import f25_roncero_z22 as f25  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    """Keep design tests out of experiments/thesis/driver_log.txt."""
    monkeypatch.setattr(f25, "log_progress", lambda *a, **k: None)


def test_campaign_settings():
    rules = dict(item.split("=", 1) for item in f25.RULES)
    assert rules == {
        "task.reward_mode": "roncero",
        "algo.gae_cut_at_truncation": "true",
        "task.arena.half_xy": "2.0",
        "task.arena.z_min": "0.1",
        "task.arena.z_max": "2.2",
        "task.env.max_episode_length": "750",
        "task.adapt.enabled": "false",
        "task.adapt.opp_side": "false",
    }
    cfg = f25.f11.cfg(f25.SEED, f25.f8.STAGES)
    assert cfg["pursuer_sampler"] == cfg["evader_sampler"] == "hedge"
    assert (cfg["seed"], cfg["n_stages"], cfg["max_total_stages"], cfg["frames_per_stage"]) == (
        0, 26, 26, 50_000_000)


@pytest.mark.parametrize("smoke", [True, False])
def test_smoke_gate_and_campaign_sequence(smoke):
    with patch.object(f25, "run_campaign") as run, patch.object(f25.f14, "_wait_campaign") as wait:
        f25.run_f25(SimpleNamespace(smoke=smoke))
    expected = [call(f25.SMOKE, f25.RULES, f25.f11.cfg(0, 2), smoke_stages=2)]
    if not smoke:
        expected += [call(f"thesis-F25-roncero-z22-15s-s{s}", f25.RULES, f25.f11.cfg(s, 26)) for s in (0, 100, 200)]
    assert run.call_args_list == expected
    assert wait.call_args_list == [call(f25.SMOKE)] + ([] if smoke else [call(c) for c in f25.CAMPAIGNS])


def test_failed_smoke_prevents_main_campaign():
    with patch.object(f25, "run_campaign") as run, \
            patch.object(f25.f14, "_wait_campaign", side_effect=RuntimeError("smoke failed")):
        with pytest.raises(RuntimeError, match="smoke failed"):
            f25.run_f25(SimpleNamespace(smoke=False))
    assert run.call_count == 1
