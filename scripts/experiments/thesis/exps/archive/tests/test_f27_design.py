import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
from hydra import compose, initialize_config_dir

_ROOT = Path(__file__).resolve().parents[1]
_THESIS = _ROOT / "scripts/experiments/thesis"
sys.path[:0] = [str(_THESIS), str(_THESIS / "exps")]
import f27_v4_nobounds as f27  # noqa: E402


@pytest.fixture(autouse=True)
def _no_driver_log(monkeypatch):
    """Keep design tests out of experiments/thesis/driver_log.txt."""
    monkeypatch.setattr(f27, "log_progress", lambda *a, **k: None)


def _task(name):
    with initialize_config_dir(config_dir=str(_ROOT / "cfg"), version_base=None):
        return compose(config_name=f"task/{name}").task


def test_v4_only_removes_the_boundary_penalty():
    v3, v4 = _task("PursuitEvasionV3"), _task("PursuitEvasionV4")
    assert v4.reward_bounds_weight == 0.0 and v3.reward_bounds_weight == 1.0
    v3.reward_bounds_weight = 0.0
    assert v3 == v4


def test_campaign_matches_f24_except_task():
    assert f27.TASK == "PursuitEvasionV4"
    assert f27.SEEDS == (0, 100, 200) and f27.STAGES == 26
    assert f27.RULES == f27.f24.V3_RULES == ["algo.gae_cut_at_truncation=true"]
    assert f27.ROLE_OVERRIDES == f27.f24.ROLE_OVERRIDES
    for seed in f27.SEEDS:
        assert f27._cfg(seed, 26) == dict(f27.f24._cfg(seed, 26), task="PursuitEvasionV4")
    cfg = f27._cfg(0, 26)
    assert cfg["pursuer_sampler"] == cfg["evader_sampler"] == "hedge"
    assert set(f27.CAMPAIGNS).isdisjoint(f27.f24.CAMPAIGNS)


@pytest.mark.parametrize("smoke", [True, False])
def test_smoke_gate_and_campaign_sequence(smoke):
    with patch.object(f27, "_smoke") as sm, patch.object(f27, "run_campaign") as run, \
            patch.object(f27.f14, "_wait_campaign") as wait:
        f27.run_f27(SimpleNamespace(smoke=smoke, seeds=3))
    sm.assert_called_once()
    expected = [] if smoke else [
        call(c, f27.RULES + [f"wandb.group={c}"], dict(f27._cfg(s, 26), wandb_mode="online"),
             role_overrides=f27.ROLE_OVERRIDES)
        for s, c in zip(f27.SEEDS, f27.CAMPAIGNS)]
    assert run.call_args_list == expected
    assert wait.call_args_list == ([] if smoke else [call(c) for c in f27.CAMPAIGNS])


def test_f27c_runs_f24c_jobs_on_f27_under_v4(tmp_path):
    f24 = f27.f24
    before = {k: getattr(f24, k) for k in ("F24", "TASK", "CAMPAIGNS", "PREFIX", "ID", "R015")}
    evals, trains, opps = [], [], []

    def fake_eval(path, opponents, **kw):
        evals.append((path, kw))
        opps.append((path, [o["id"] for o in opponents]))
        return {"matchups": {o["id"]: {"episodes": 4096} for o in opponents}}

    def fake_train(path, opponents, frames, **kw):
        trains.append((path, opponents, kw))
        return path

    evader = lambda c, i: {"id": f"{c}/evader:{i}", "kind": "rl", "checkpoint_path": "x", "metadata": {}}  # noqa: E731
    jobs = [{"seed": s, "group": g, "kind": k, "policies": [evader("sw", 0)], "rng_seed": 1, "switch": "x"}
            for s in f27.SEEDS for g, k in (("switch_a", "switch"), ("fixed_a", "fixed"))]
    with patch.object(f24, "evaluate", side_effect=fake_eval), patch.object(f24, "train", side_effect=fake_train), \
            patch.object(f24, "_wait"), patch.object(f27.f14, "_wait_campaign"), \
            patch.object(f24.f14, "_ck", side_effect=lambda c, s: f"{c}/pursuer_stage{s}.pt"), \
            patch.object(f24.f8d, "_finals", return_value=[evader(f24.f8d.COMMON[0], 0)]), \
            patch.object(f24.f8, "all_stages", side_effect=lambda c, role: [evader(c, 0), evader(c, 1)]), \
            patch.object(f24.f15, "_baseline_jobs", return_value=jobs), \
            patch.object(f24.f23, "_summarize") as summarize:
        f27.run_f27c(SimpleNamespace(smoke=False, seeds=3))
    assert {k: getattr(f24, k) for k in before} == before          # F24 globals restored
    assert evals and trains
    for path, kw in evals:
        assert path.startswith(f27.F27 + "/evals/v4_s") and kw["task_config"] == "PursuitEvasionV4"
        assert kw["policy_ckpt"].startswith("thesis-F27-v4-hedge-acc-rls-s")
    tasks = sorted(kw["task_config"] for _, _, kw in trains)
    assert tasks == ["PursuitEvasion"] * 3 + ["PursuitEvasionV4"] * 3    # thesis-lure + own-rule (V4) per seed
    for path, opponents, _ in trains:
        assert path.startswith(f27.F27 + "/ckpt/thesis-F27-") and opponents[0]["id"].startswith("f27/pursuer:")
    # cross bank excludes the target's own campaign; switch jobs get live and frozen RLS
    cross0 = [o for p, ids in opps  # 2 other campaigns x 2 stages, 0.10 m only
               if "/v4_s0_cross" in p for o in ids]
    assert len(cross0) == 4 and not any(o.startswith("thesis-F27-v4-hedge-acc-rls-s0/") for o in cross0)
    assert sum("_rls_frozen" in p for p, _ in evals) == 3     # one switch job per seed, live + frozen
    assert not any("_r015" in p for p, _ in evals)                # amendment 1: 0.10 m only
    assert summarize.call_args[0][0] == f27.F27 + "/results.json"
    assert set(summarize.call_args[0][1]) == {"0", "100", "200"}
