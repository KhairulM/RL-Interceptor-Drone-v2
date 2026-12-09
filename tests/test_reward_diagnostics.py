import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from omni_drones.utils.reward_diagnostics import COMPONENTS, ENDINGS, RewardDiagnostics


def _step(recorder, values, done, capture=False, reconstruct=True):
    raw = {k: torch.zeros(2, 1) for k in COMPONENTS}
    weighted = {k: torch.zeros(2, 1) for k in COMPONENTS}
    raw["body_rate"][:] = -12.0
    weighted["approach"][:] = torch.tensor(values).reshape(2, 1)
    raw["approach"] = weighted["approach"] / 7
    endings = {k: torch.zeros(2, 1, dtype=torch.bool) for k in ENDINGS}
    endings["capture" if capture else "timeout"][:] = torch.tensor(done).reshape(2, 1)
    reward = weighted["approach"] if reconstruct else weighted["approach"] + 1
    recorder.record(raw, weighted, reward, torch.tensor(done).reshape(2, 1), endings)


def test_exact_ranges_zero_weights_and_episode_resets():
    recorder = RewardDiagnostics({"role": "pursuer"})
    _step(recorder, [1.0, -2.0], [True, False], capture=True)
    _step(recorder, [3.0, 4.0], [True, True])
    report = recorder.summary()
    assert report["transitions"] == 4
    assert report["completed_episodes"] == 3
    assert report["unfinished_episodes"] == 0
    values = report["windows"]["all"]
    assert values["weighted"]["approach"]["min"] == -2
    assert values["weighted"]["approach"]["max"] == 4
    assert values["weighted"]["approach"]["mean"] == 1.5
    assert values["raw"]["body_rate"]["mean"] == -12
    assert values["weighted"]["body_rate"]["mean"] == 0
    assert values["weighted"]["body_rate"]["nonzero_mean"] is None
    assert report["endings"]["capture"]["mean_return"] == 1
    assert report["endings"]["timeout"]["mean_return"] == 2.5
    assert report["endings"]["timeout"]["mean_steps"] == 1.5
    assert report["windows"]["early_quarter"]["weighted"]["approach"]["mean"] == 1
    assert report["windows"]["late_quarter"]["weighted"]["approach"]["mean"] == 4


def test_reconstruction_failure_is_explicit():
    recorder = RewardDiagnostics({})
    _step(recorder, [0.0, 0.0], [False, False], reconstruct=False)
    with pytest.raises(ValueError, match="reconstruct"):
        recorder.summary()


def test_nonfinite_values_are_not_silently_discarded():
    recorder = RewardDiagnostics({})
    _step(recorder, [float("nan"), 0.0], [False, False])
    with pytest.raises(ValueError, match="Non-finite"):
        recorder.summary()


def test_missing_ending_is_rejected():
    recorder = RewardDiagnostics({})
    values = {k: torch.zeros(1, 1) for k in COMPONENTS}
    endings = {k: torch.zeros(1, 1, dtype=torch.bool) for k in ENDINGS}
    with pytest.raises(ValueError, match="no ending"):
        recorder.record(values, values, torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool), endings)


def test_empty_recording_is_rejected():
    with pytest.raises(ValueError, match="no transitions"):
        RewardDiagnostics({}).summary()


@pytest.mark.parametrize("role", ["pursuer", "evader"])
def test_instrumenting_actual_reward_method_preserves_rewards(role):
    root = Path(__file__).resolve().parents[1]
    source = ast.parse((root / "omni_drones/envs/single/pursuit_evasion.py").read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "PursuitEvasion")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ("_compute_reward_and_done", "_shaping")]
    namespace = {"torch": torch, "TensorDict": TensorDict, "PURSUER": "pursuer", "EVADER": "evader"}
    exec(compile(ast.Module(body=methods, type_ignores=[]), "<actual reward methods>", "exec"), namespace)

    def make_env(recorder):
        false = torch.zeros(2, 1, dtype=torch.bool)
        return SimpleNamespace(
            agent_drone=SimpleNamespace(pos=torch.tensor([[[0., 0., 1.]], [[1.9, 0., 1.]]]),
                                        vel_b=torch.ones(2, 1, 6)),
            _distance=torch.tensor([[0.2], [0.5]]), prev_distance=torch.tensor([[0.3], [0.6]]),
            reward_approach_weight=7., reward_precision_weight=10., reward_precision_scale=5.,
            progress_buf=torch.ones(2), reward_body_rate_weight=0.,
            reward_action_smoothness_weight=0.5, action_error_order1=torch.tensor([[0.2], [0.3]]),
            reward_cmd_rate_weight=0.2, current_action=torch.full((2, 1, 4), 0.5),
            _truncated=false.clone(), _terminated=false.clone(), _terminal_reward=torch.zeros(2, 1),
            role=role, device="cpu", num_envs=2, reward_mode="thesis",
            reward_step=0.1, stats=defaultdict(lambda: torch.zeros(2, 1)), alpha=0.9,
            global_step=0, active_capture_radius=0.1, batch_size=torch.Size([2]),
            _update_success_radius=lambda: None, reward_diagnostics=recorder,
            _win=false.clone(), _loss=false.clone(), _timeout=false.clone(), _captured=false.clone(),
            _agent_crash=false.clone(), _opp_crash=false.clone(), _agent_oob=false.clone(),
            _opp_oob=false.clone(),
        )

    plain, recorded = make_env(None), make_env(RewardDiagnostics({"role": role}))
    for env in (plain, recorded):
        env._shaping = lambda *a, env=env: namespace["_shaping"](env, *a)
    expected = namespace["_compute_reward_and_done"](plain)
    actual = namespace["_compute_reward_and_done"](recorded)
    assert torch.equal(expected["agents", "reward"], actual["agents", "reward"])
    report = recorded.reward_diagnostics.summary()["windows"]["all"]
    assert report["raw"]["body_rate"]["mean"] < 0
    assert report["weighted"]["body_rate"]["mean"] == 0
    if role == "pursuer":
        assert report["raw"]["approach"]["mean"] == pytest.approx(0.1)
        assert report["weighted"]["approach"]["mean"] == pytest.approx(0.7)
    else:
        assert report["raw"]["survival"]["mean"] == 1
        assert report["weighted"]["survival"]["mean"] == pytest.approx(0.1)

