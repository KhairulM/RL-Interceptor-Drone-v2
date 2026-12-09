"""F26 driver tests (archived with exps/archive/f26_reward_scales.py; split from tests/test_reward_diagnostics.py)."""
import csv
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest


def _f26(monkeypatch):
    thesis = Path(__file__).resolve().parents[5] / "scripts/experiments/thesis"
    monkeypatch.syspath_prepend(str(thesis))
    monkeypatch.syspath_prepend(str(thesis / "exps" / "archive"))
    return importlib.import_module("f26_reward_scales")


def test_short_run_uses_unchanged_v3_without_estimator(monkeypatch, tmp_path):
    f26 = _f26(monkeypatch)
    monkeypatch.setattr(f26, "log_progress", lambda *a, **k: None)
    monkeypatch.setattr(f26, "F26", str(tmp_path))
    (tmp_path / "diagnostics").mkdir()
    for stage in range(4):
        role = "pursuer" if stage % 2 == 0 else "evader"
        (tmp_path / "diagnostics" / f"stage{stage}_{role}_train.json").write_text("{}")
    with patch.object(f26, "run_campaign") as run, patch.object(f26.f14, "_wait_campaign"), \
            patch.object(f26, "summarize") as summarize:
        f26.run_f26(SimpleNamespace(smoke=False))
    cfg = run.call_args.args[2]
    assert cfg["task"] == "PursuitEvasionV3"
    assert cfg["num_envs"] == 1024
    assert cfg["frames_per_stage"] == 2_000_000
    assert cfg["n_stages"] == cfg["max_total_stages"] == 4
    assert cfg["pursuer_sampler"] == cfg["evader_sampler"] == "hedge"
    assert "role_overrides" not in run.call_args.kwargs
    assert run.call_args.args[1][0] == "algo.gae_cut_at_truncation=true"
    summarize.assert_called_once()


def test_csv_preserves_separate_stage_and_window_distributions(monkeypatch, tmp_path):
    f26 = _f26(monkeypatch)
    monkeypatch.setattr(f26, "log_progress", lambda *a, **k: None)
    monkeypatch.setattr(f26, "F26", str(tmp_path))
    monkeypatch.setattr(f26, "SELFPLAY_OUT", str(tmp_path / "outputs"))
    eval_dir = tmp_path / "outputs" / f26.CAMPAIGN / "stages"
    eval_dir.mkdir(parents=True)
    for stage in range(4):
        role = "pursuer" if stage % 2 == 0 else "evader"
        recorder = RewardDiagnostics({"role": role, "stage": stage})
        _step(recorder, [stage + 1., stage + 2.], [True, False], capture=True)
        recorder.write(tmp_path / "diagnostics" / f"stage{stage}_{role}_train.json")
        (eval_dir / f"stage{stage}_{role}_eval_out.json").write_text(
            json.dumps({"matchups": {"opponent": {"capture_rate": 0.25}}}))
    summary = f26.summarize()
    assert len(summary["stages"]) == 4
    assert len(summary["evaluations"]) == 4
    assert summary["evaluations"][3]["matchups"]["opponent"]["capture_rate"] == 0.25
    with open(tmp_path / "components.csv", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * 3 * len(COMPONENTS)
    row = next(r for r in rows if r["stage"] == "3" and r["window"] == "all"
               and r["component"] == "approach")
    assert float(row["weighted_min"]) == 4.
    assert float(row["weighted_max"]) == 5.
