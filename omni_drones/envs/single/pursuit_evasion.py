# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Population-based self-play pursuit-evasion task.

A single shared environment with a ``role`` flag: the RL agent is the ``role``
side (``pursuer`` or ``evader``) and the opponent is a frozen policy drawn from a
pool (RL checkpoints and/or scripted heuristics), assigned per-environment for
the whole run. Both drones share a symmetric observation layout so a frozen
policy trained as one role can be replayed as the opponent of the other.

The outer generational driver (``scripts/selfplay/train_selfplay.py``) alternates
which side trains, samples opponents from the policy database with a
temperature-scaled multi-metric softmax, and records matchup metrics
(win rate, time-to-capture, distance, motor effort) back into the database.
"""

import json
import math
import os

import torch
import torch.distributions as D
from tensordict.tensordict import TensorDict, TensorDictBase
from torchrl.data import Composite, UnboundedContinuous, Binary

import omni_drones.utils.kit as kit_utils
from omni_drones.controllers import ControllerBase
from omni_drones.controllers.apf_controller import APFController
from omni_drones.controllers.intercept_baseline_common import GeometricCTBR
from omni_drones.envs.isaac_env import AgentSpec, IsaacEnv
from omni_drones.envs.single import roncero_reward, shaping
from omni_drones.robots.drone import MultirotorBase
from omni_drones.utils.selfplay.opponents import FrozenPolicyBank
from omni_drones.utils.torch import (
    ROT_OBS_DIMS,
    euler_to_quaternion,
    normalize,
    quaternion_to_rotation_matrix,
    quat_canonical,
    quat_log,
    quat_rotate_inverse,
)

PURSUER = "pursuer"
EVADER = "evader"
PURSUIT_HEURISTICS = ("pure_pursuit", "apf")
# Legacy heuristic names still stored in older policy DBs.
HEURISTIC_ALIASES = {"pursue": "pure_pursuit"}


class PursuitEvasion(IsaacEnv):
    r"""1v1 pursuit-evasion with a frozen opponent pool.

    The ``role`` side is trained with RL; the opponent is stepped internally
    from frozen policies. Observation (per side, symmetric so a frozen policy
    replays as either role's opponent): own position (3), flattened rotation
    matrix (9), body-frame linear velocity (3), body-frame angular velocity (3),
    opponent relative distance in the agent body frame (3), and opponent
    relative linear velocity in the agent body frame (3).
    """

    def __init__(self, cfg, headless):
        self.cfg = cfg
        task_cfg = cfg.task
        self._headless = headless

        self.role = str(task_cfg.get("role", PURSUER)).lower()
        if self.role not in (PURSUER, EVADER):
            raise ValueError(f"role must be 'pursuer' or 'evader', got {self.role}")
        self.opp_role = EVADER if self.role == PURSUER else PURSUER

        # Arena (confined 3D box, env-local coordinates centred on env origin).
        arena = task_cfg.get("arena", {})
        self.arena_half_xy = float(arena.get("half_xy", 5.0))
        self.arena_z_min = float(arena.get("z_min", 0.5))
        self.arena_z_max = float(arena.get("z_max", 4.5))
        self.arena_visualize = bool(arena.get("visualize", False))

        # Capture-radius curriculum (shrinks the capture threshold during
        # training, like Intercept). Fixed at the eval radius outside training.
        self.success_radius_init = float(task_cfg.get("success_radius_init", 0.3))
        self.success_radius_end = float(task_cfg.get("success_radius_end", 0.1))
        self.success_radius_lr = float(task_cfg.get("success_radius_lr", 2e-6))
        self.success_radius_eval = float(task_cfg.get("success_radius_eval", 0.1))
        self.global_step = 0  # cross-episode curriculum step
        self.success_radius = self.success_radius_init
        self._update_success_radius()
        self.minimum_altitude = float(task_cfg.get("minimum_altitude", 0.1))

        # Reward weights (role picks the sign pattern).
        self.reward_approach_weight = float(task_cfg.get("reward_approach_weight", 10.0))
        self.reward_precision_weight = float(task_cfg.get("reward_precision_weight", 10.0))
        self.reward_precision_scale = float(task_cfg.get("reward_precision_scale", 5.0))
        # Thesis v2 (2026-11-11): gamma for potential-based shaping (shaping.py); None = plain differences.
        _g = task_cfg.get("shaping_gamma", None)
        self.shaping_gamma = None if _g is None else float(_g)
        self.reward_body_rate_weight = float(task_cfg.get("reward_body_rate_weight", 0.0005))
        # Penalty on the step-to-step action jerk (norm of the CTBR action delta).
        # Directly discourages the bang-bang command oscillation that tumbles the
        # drone on the real/CrazySim firmware rate loop.
        self.reward_action_smoothness_weight = float(
            task_cfg.get("reward_action_smoothness_weight", 0.0))
        # Penalty on the MAGNITUDE of the commanded body rate (|tanh action| of
        # the 3 rate channels, in [0, sqrt(3)]). This is the term the other two
        # miss: in the 50 Hz training sim the rate loop never fully realises a
        # saturated command within a step, so the actual-angular-velocity penalty
        # (reward_body_rate) barely fires, and a *sustained* saturated command is
        # ~free under the step-to-step jerk penalty (reward_action_smoothness).
        # The real / CrazySim firmware rate loop (~10x faster) tracks those crisp
        # saturated setpoints and tumbles. Penalising commanded magnitude teaches
        # the policy to chase with gentle rates that deploy cleanly.
        self.reward_cmd_rate_weight = float(
            task_cfg.get("reward_cmd_rate_weight", 0.0))
        # Single magnitude for every terminal outcome (capture / arena violation /
        # timeout), so no ending is a cheap escape from another.
        self.reward_terminal_weight = float(task_cfg.get(
            "reward_terminal_weight", task_cfg.get("reward_capture_weight", 100.0)))
        self.reward_bounds_weight = float(task_cfg.get("reward_bounds_weight", 1.0))
        self.pursuer_bounds_penalty = bool(task_cfg.get("pursuer_bounds_penalty", False))
        # Pursuer-only floor penalty: the evader's floor term (same ramp over bounds_margin), no walls or ceiling.
        # 0 = off (default), so runs without it are unchanged.
        self.reward_floor_weight = float(task_cfg.get("reward_floor_weight", 0.0))
        self.bounds_margin = float(task_cfg.get("bounds_margin", 1.0))
        self.reward_step = float(task_cfg.get("reward_step", 0.005))
        self.reward_diagnostics = None
        # Thesis F8: "roncero" = Sanchez Roncero et al. 2026 Eqs. (8)-(11) and endings (roncero_reward.py) instead of
        # the thesis rewards / endings above. Default "thesis": unchanged.
        self.reward_mode = str(task_cfg.get("reward_mode", "thesis"))
        assert self.reward_mode in ("thesis", "roncero"), self.reward_mode
        self.roncero_k = dict(roncero_reward.DEFAULTS, **dict(task_cfg.get("roncero", {}) or {}))
        # Thesis F16 (eval only): also accumulate both roles' discounted Roncero returns (the meta-game payoffs) in
        # stats; the opponent's reward uses its own body rate, commanded-rate jerk and out-of-bounds flag. Off: unchanged.
        self.payoff_returns = bool(task_cfg.get("payoff_returns", False))
        self.payoff_gamma = float(task_cfg.get("payoff_gamma", 0.99))
        if self.payoff_returns and self.reward_mode != "roncero":
            raise ValueError("payoff_returns needs reward_mode=roncero")
        # Thesis F9: single Roncero components on top of the thesis rules (roncero_reward.ablate); all off by default.
        abl = dict(task_cfg.get("ablation", {}) or {})
        self.abl_no_timeout = bool(abl.get("no_timeout", False))
        self.abl_no_timeout_evader = bool(abl.get("no_timeout_evader", False))   # thesis v2d: evader bonus only
        self.abl_closing_discount = bool(abl.get("closing_discount", False))
        self.abl_truncate_failures = bool(abl.get("truncate_failures", False))
        self.abl_truncate_pursuer_oob = bool(abl.get("truncate_pursuer_oob", False))
        self.abl_oob_neutral = bool(abl.get("oob_neutral", False))   # thesis v6a: own arena exit gives 0, not -W
        # Dense per-step distance penalty (pursuer only; matches Intercept's
        # _reward_distance_to_evader = reward_distance_weight * distance). With a
        # negative weight it penalizes being far from the evader. Disabled by
        # default via use_distance.
        self.use_distance = bool(task_cfg.get("use_distance", False))
        self.reward_distance_weight = float(task_cfg.get("reward_distance_weight", -0.1))

        self.obs_cfg = task_cfg.get("observation", {})
        # Agent only: drop the opponent's relative velocity from the observation (thesis A3, positions-only).
        self.agent_rel_vel = bool(self.obs_cfg.get("agent_rel_vel", True))
        self.include_obs_noise = bool(self.obs_cfg.get("include_noise", False))
        # Estimated evader velocity in place of the true one, from positions only (thesis A3d / F4): "truth" | "nf" |
        # "fd_ema". rel_vel_source: the agent (pursuer role); opp_rel_vel_source: frozen pursuer opponents (clean inputs).
        self.rel_vel_source = str(self.obs_cfg.get("rel_vel_source", "truth"))
        self.opp_rel_vel_source = str(self.obs_cfg.get("opp_rel_vel_source", "truth"))
        self.use_previous_action = bool(self.obs_cfg.get("use_previous_action", True))
        self.use_time_encoding = bool(self.obs_cfg.get("use_time_encoding", True))
        self.time_encoding_dim = int(self.obs_cfg.get("time_encoding_dim", 4))
        self.rot_repr = self.obs_cfg.get("rot_repr", "matrix")
        if self.rot_repr not in ROT_OBS_DIMS:
            raise ValueError(f"observation.rot_repr must be one of {list(ROT_OBS_DIMS)}, got {self.rot_repr!r}")

        self.esn_cfg = task_cfg.get("esn", {})
        esn_roles = [str(r).lower() for r in self.esn_cfg.get("roles", [PURSUER, EVADER])]
        esn_enabled = bool(self.esn_cfg.get("enabled", False))
        # Per role: the obs layout (and so the frozen opponent's policy input) depends on its role.
        self.use_esn = esn_enabled and self.role in esn_roles
        self.opp_use_esn = esn_enabled and self.opp_role in esn_roles
        self._any_esn = self.use_esn or self.opp_use_esn
        self.esn_output_dim = 6  # opponent rel distance (3) + rel lin vel (3), own body frame

        # Per-component Gaussian noise stds (sensor-matched defaults, from Intercept).
        noise_cfg = self.obs_cfg.get("noise", {})
        self.obs_noise_pos_std = float(noise_cfg.get("pos_std", 0.02))            # ~2 cm position
        self.obs_noise_rot_std = float(noise_cfg.get("rot_std", 0.01))            # ~1° orientation
        self.obs_noise_lin_vel_std = float(noise_cfg.get("lin_vel_std", 0.05))    # ~5 cm/s (IMU)
        self.obs_noise_rot_vel_std = float(noise_cfg.get("rot_vel_std", 0.02))    # ~2°/s gyro
        self.obs_noise_rel_dist_std = float(noise_cfg.get("rel_dist_std", 0.02))  # relative position
        self.obs_noise_rel_lin_vel_std = float(noise_cfg.get("rel_lin_vel_std", 0.08))  # relative vel

        # Drone models (both sides). PIDRateController for CTBR on both.
        self.pursuer_cfg = task_cfg.get("pursuer", {})
        self.evader_cfg = task_cfg.get("evader", {})
        self.pursuer_model_name = self.pursuer_cfg.get("model", "Crazyflie")
        self.evader_model_name = self.evader_cfg.get("model", "Crazyflie")

        # Heuristic opponent motion params.
        heur = task_cfg.get("heuristic", {})
        self.heur_circular_radius = float(heur.get("circular_radius", 1.5))
        self.heur_circular_omega = float(heur.get("circular_omega", 1.0))
        self.heur_speed = float(heur.get("speed", 2.0))
        self.heur_lookahead = float(heur.get("lookahead", 0.5))
        # Keep-out band the scripted evader respects: the wall-avoidance push
        # starts this far from a wall, and every heuristic target is clamped
        # into the arena shrunk by `heur_safe_margin`. Sized so the evader's
        # ~1.3 m/s flee speed (stopping distance ~0.15 m under the geometric
        # outer loop) can never carry it through a wall or into the floor.
        self.heur_wall_margin = float(heur.get("wall_margin", 1.5))
        self.heur_safe_margin = float(heur.get("safe_margin", 0.75))
        # Distance over which the flee step fades to zero as the drone
        # approaches the keep-in edge (arena_half - wall_margin). Sized so the
        # drone decelerates to a stop before the wall instead of overshooting it.
        self.heur_brake_zone = float(heur.get("brake_zone", 1.0))
        # Strength of the always-on inward push (as a fraction of the full flee
        # step), which curls the evader along the wall and returns it from the
        # edge; kept separate from the faded outward drive.
        self.heur_wall_gain = float(heur.get("wall_gain", 2.0))

        self.alpha = 0.8  # EMA for logged stats

        # Privileged "oracle" inputs appended to the agent obs (diagnostic experiment X4; all off by default):
        # opponent acceleration (finite difference, agent body frame, x0.1), opponent's latest CTBR command,
        # and a fixed behaviour descriptor of the assigned opponent ({opponent_id: [floats]} JSON).
        oracle = task_cfg.get("oracle", {}) or {}
        self.oracle_opp_accel = bool(oracle.get("opp_accel", False))
        self.oracle_opp_command = bool(oracle.get("opp_command", False))
        self.oracle_accel_ema = float(oracle.get("accel_ema", 0.0))
        self.oracle_accel_source = str(oracle.get("accel_source", "vel"))
        if self.oracle_accel_source not in ("vel", "pos"):
            raise ValueError("oracle.accel_source must be 'vel' or 'pos'")
        self.oracle_desc_table = None
        if oracle.get("descriptor_path", None):
            with open(oracle["descriptor_path"]) as f:
                self.oracle_desc_table = json.load(f)
        self.oracle_desc_dim = (
            len(next(iter(self.oracle_desc_table.values()))) if self.oracle_desc_table else 0)
        self.oracle_dim = (3 * self.oracle_opp_accel + 4 * self.oracle_opp_command
                           + self.oracle_desc_dim)
        # Frozen RL opponents trained with opp_accel (velocity source) also need it: append the agent's acceleration
        # to the opponent obs (thesis F2: exploiters vs acceleration-input pursuers, self-play campaigns).
        self.oracle_opp_side_accel = bool(oracle.get("opp_side_accel", False))

        # Online opponent adaptation module for the agent (thesis A1; omni_drones/utils/opponent_adapt.py).
        self.adapt_cfg = task_cfg.get("adapt", {}) or {}
        self.use_adapt = bool(self.adapt_cfg.get("enabled", False))
        if self.use_adapt and self.role != PURSUER:
            raise ValueError("adapt is implemented for the pursuer only")
        self.adapt_out_dim = 0
        self.adapt_z_mode = str(self.adapt_cfg.get("z_mode", "vel"))
        if self.use_adapt and self.adapt_z_mode == "pos" and not (
                self.adapt_cfg.get("freeze", False) and self.adapt_cfg.get("target", "disp") == "dvel"):
            raise ValueError("adapt.z_mode=pos needs freeze=true and target=dvel (evader velocity is not observed)")
        if self.use_adapt:
            self.adapt_out_dim = (int(self.adapt_cfg.get("history", 10)) * 9
                                  if self.adapt_cfg.get("kind", "nf") == "stack" else 3)
        # Frozen pursuer opponents trained with the adapter (and without evader velocity) need the same inputs
        # (thesis F4 campaigns). The opponent-side adapter sees clean inputs, like all frozen-opponent observations.
        self.opp_adapt = bool(self.adapt_cfg.get("opp_side", False))
        if self.opp_adapt and (self.role != EVADER or self.adapt_cfg.get("kind", "nf") == "stack"):
            raise ValueError("adapt.opp_side needs role=evader (frozen pursuer) and a non-stack adapter")
        self.opp_drop_rel_vel = bool(self.obs_cfg.get("opp_drop_rel_vel", False))
        if self.rel_vel_source != "truth" and (self.role != PURSUER or not self.agent_rel_vel):
            raise ValueError("observation.rel_vel_source needs role=pursuer and agent_rel_vel=true")
        if self.opp_rel_vel_source != "truth" and (self.role != EVADER or self.opp_drop_rel_vel):
            raise ValueError("observation.opp_rel_vel_source needs role=evader and opp_drop_rel_vel=false")

        super().__init__(cfg, headless)

        self.pursuer.initialize()
        self.evader.initialize()

        # Domain randomization
        randomization = self.cfg.task.get("randomization", {})
        self.pursuer.setup_randomization(randomization)
        self.evader.setup_randomization(randomization)

        # Spawn distributions (env-local, inside the arena).
        self._build_spawn_dists()

        # State buffers.
        self.agent_local_pos = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.opp_local_pos = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # Per-episode tie-break heading for the `flee` heuristic (used only when
        # the pursuer is almost directly above/below it, where the horizontal
        # flee direction is undefined).
        self.flee_fallback_dir = torch.zeros(self.num_envs, 1, 2, device=self.device)
        # "This env was just reset" latch, consumed by the opponent controllers.
        # The tensordict handed to _pre_sim_step is the *action* td and carries
        # no "done" key, so the opponent's rate-PID and the geometric outer
        # loop's altitude integrator both saw a constant False and never reset:
        # their integral state leaked straight across episode boundaries. The
        # env has to signal the reset itself.
        self._just_reset = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self.prev_distance = torch.zeros(self.num_envs, 1, device=self.device)
        self._distance = torch.zeros(self.num_envs, 1, device=self.device)
        self._captured = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        # A "crash" is hitting the ground (or a NaN state). Leaving the arena
        # through the walls/ceiling is NOT terminal anymore; only the dense
        # boundary penalty discourages it.
        self._agent_crash = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._opp_crash = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        # Leaving the arena (walls/ceiling): terminal loss for the leaver, but
        # NOT a win for the other drone.
        self._agent_oob = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._opp_oob = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._truncated = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._terminated = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._timeout = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._win = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._loss = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)
        self._terminal_reward = torch.zeros(self.num_envs, 1, device=self.device)
        self.current_action = torch.zeros(
            self.num_envs, 1, self.agent_drone.action_spec.shape[-1], device=self.device)
        # The frozen opponent's own previous action (never the agent's).
        self.opp_prev_action = torch.zeros(
            self.num_envs, 1, self.agent_drone.action_spec.shape[-1], device=self.device)
        self.action_error_order1 = torch.zeros(self.num_envs, 1, device=self.device)
        self._prev_rate_action = torch.zeros(self.num_envs, 3, device=self.device)   # F8 (roncero) smoothness term
        self._opp_prev_rate_action = torch.zeros(self.num_envs, 3, device=self.device)   # F16 payoff returns
        self._payoff_disc = torch.ones(self.num_envs, 1, device=self.device)
        self._rate_jerk_sq = torch.zeros(self.num_envs, 1, device=self.device)
        self.agent_effort = torch.zeros(self.num_envs, 1, device=self.device)
        self._opp_obs = torch.zeros(
            self.num_envs, 1, self._opp_obs_dim, device=self.device)

        self.esn = self._make_esn() if self.use_esn else None
        self.opp_esn = self._make_esn() if self.opp_use_esn else None
        if self._any_esn:
            # IsaacEnv._reset recomputes obs for ALL envs; only unstepped envs may advance.
            self._esn_stepped = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device)

        # Frozen opponent bank built from cfg (driver injects the pool/probs).
        self._opp_rl_raw = None    # F16: one stochastic opponent action per control step (cleared with the obs)
        self._build_opponent_bank(task_cfg)
        if self._any_esn:
            self._load_esn_readouts()

        # Oracle buffers. The acceleration finite difference only advances when an env's step counter does,
        # because IsaacEnv._reset recomputes the obs of every env when any env resets.
        self._oracle_vel_prev = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._oracle_vel_curr = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._oracle_vel_step = torch.full_like(self.progress_buf, -1)
        self._oracle_acc_f = torch.zeros(self.num_envs, 1, 3, device=self.device)
        # Position-based acceleration: last three evader position estimates and the samples taken this episode.
        self._oracle_p = torch.zeros(3, self.num_envs, 1, 3, device=self.device)
        self._oracle_pos_step = torch.full_like(self.progress_buf, -1)
        self._oracle_pos_n = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Same finite difference for the opponent-side input (agent velocity), gated the same way.
        self._oside_vel_prev = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._oside_vel_curr = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._oside_vel_step = torch.full_like(self.progress_buf, -1)
        if self.oracle_desc_table is not None:
            self._oracle_desc = torch.zeros(
                self.num_envs, 1, self.oracle_desc_dim, device=self.device)
            for pid, idx in self.opponent_bank.assignment.items():
                if pid not in self.oracle_desc_table:
                    raise KeyError(f"oracle descriptor missing for opponent {pid}")
                self._oracle_desc[idx] = torch.tensor(
                    self.oracle_desc_table[pid], dtype=torch.float32, device=self.device)

        self.adapter = None
        if self.use_adapt:
            from omni_drones.utils.opponent_adapt import OpponentAdapter
            a = self.adapt_cfg
            self.adapter = OpponentAdapter(
                self.num_envs, kind=a.get("kind", "nf"), history=a.get("history", 10),
                horizon=a.get("horizon", 15), forgetting=a.get("forgetting", 0.98), delta=a.get("delta", 10.0),
                model_path=a.get("model_path", None), reservoir_size=a.get("reservoir_size", 128),
                freeze=bool(a.get("freeze", False)), reset_on_episode=bool(a.get("reset_on_episode", True)),
                p_max_ratio=a.get("p_max_ratio", 1.0), target=a.get("target", "disp"),
                seed=a.get("seed", 0), device=self.device)
            self._adapt_step = torch.full_like(self.progress_buf, -1)
        self.opp_adapter = None
        if self.opp_adapt:
            from omni_drones.utils.opponent_adapt import OpponentAdapter
            a = self.adapt_cfg
            self.opp_adapter = OpponentAdapter(
                self.num_envs, kind=a.get("kind", "nf"), history=a.get("history", 10),
                horizon=a.get("horizon", 15), forgetting=a.get("forgetting", 0.98), delta=a.get("delta", 10.0),
                model_path=a.get("model_path", None), reservoir_size=a.get("reservoir_size", 128),
                freeze=bool(a.get("freeze", False)), reset_on_episode=bool(a.get("reset_on_episode", True)),
                p_max_ratio=a.get("p_max_ratio", 1.0), target=a.get("target", "disp"),
                seed=a.get("seed", 0), device=self.device)
            self._opp_adapt_step = torch.full_like(self.progress_buf, -1)
        self.vel_est = self._make_vel_est(self.rel_vel_source)
        self.opp_vel_est = self._make_vel_est(self.opp_rel_vel_source)
        self._vel_est_step = torch.full_like(self.progress_buf, -1)
        self._opp_vel_est_step = torch.full_like(self.progress_buf, -1)

        # Draw the confined arena boundary (visible only when not headless).
        self._init_arena_draw()

    # --------------------------------------------------------------- setup
    def _make_vel_est(self, source):
        if source == "truth":
            return None
        from omni_drones.utils.opponent_adapt import EvaderVelEstimator
        return EvaderVelEstimator(self.num_envs, source, self.dt * self.substeps,
                                  model_path=self.obs_cfg.get("rel_vel_model", None),
                                  history=int(self.obs_cfg.get("rel_vel_history", 10)),
                                  ema_alpha=float(self.obs_cfg.get("rel_vel_ema", 0.1)), device=self.device)

    def _make_esn(self):
        from omni_drones.utils.esn import BatchedESN

        return BatchedESN(
            num_envs=self.num_envs,
            input_dim=self.esn_input_dim,
            output_dim=self.esn_output_dim,
            reservoir_size=self.esn_cfg.get("reservoir_size", 500),
            spectral_radius=self.esn_cfg.get("spectral_radius", 0.9),
            leak_rate=self.esn_cfg.get("leak_rate", 0.3),
            input_scale=self.esn_cfg.get("input_scale", 0.1),
            forgetting_factor=self.esn_cfg.get("forgetting_factor", 0.99),
            delta=self.esn_cfg.get("delta", 100.0),
            p_trace_max=self.esn_cfg.get("p_trace_max", 1.0e6),
            use_bias=self.esn_cfg.get("use_bias", True),
            seed=self.esn_cfg.get("seed", 0),
            readout=self.esn_cfg.get("readout", "per_env"),
            fit_interval=self.esn_cfg.get("fit_interval", 50),
            fit_forgetting=self.esn_cfg.get("fit_forgetting", 0.999),
            ridge=self.esn_cfg.get("ridge", 1.0e-4),
            device=self.device,
        )

    def _load_esn_readouts(self):
        """Agent: optional warm-start readout. Opponent: each frozen RL policy's saved readout."""
        from omni_drones.utils.esn import readout_sidecar_path

        readout_path = self.esn_cfg.get("readout_path", None)
        if self.esn is not None and readout_path:
            self.esn.load_readout_state(torch.load(readout_path, map_location=self.device))

        if self.opp_esn is None or self.opp_esn.readout == "per_env":
            return
        for p in self.opponent_bank.policies:
            idx = self.opponent_bank.assignment.get(p["id"])
            if p["kind"] != "rl" or idx is None or idx.numel() == 0:
                continue
            path = readout_sidecar_path(p["checkpoint_path"])
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"ESN readout {path} for opponent {p['id']} is missing; "
                    "shared-readout opponents need the readout saved with their checkpoint.")
            state = torch.load(path, map_location=self.device)
            self.opp_esn.set_shared_readout(state["W_shared"], idx)
            self.opp_esn.reset(idx)

    def _build_spawn_dists(self):
        margin = 0.5
        low = torch.tensor(
            [-self.arena_half_xy + margin, -self.arena_half_xy + margin,
             self.arena_z_min + margin],
            device=self.device)
        high = torch.tensor(
            [self.arena_half_xy - margin, self.arena_half_xy - margin,
             self.arena_z_max - margin],
            device=self.device)
        self.spawn_pos_dist = D.Uniform(low, high)
        rpy_min = torch.tensor([-0.1, -0.1, -1.0], device=self.device) * torch.pi
        rpy_max = torch.tensor([0.1, 0.1, 1.0], device=self.device) * torch.pi
        self.spawn_rpy_dist = D.Uniform(rpy_min, rpy_max)
        self.min_spawn_separation = float(
            self.cfg.task.get("min_spawn_separation", 2.0))

    def _build_opponent_bank(self, task_cfg):
        from omegaconf import OmegaConf

        opp_cfg = task_cfg.get("opponent", {})
        policies = opp_cfg.get("policies", None)
        if policies is not None:
            policies = OmegaConf.to_container(policies, resolve=True)
        if not policies:
            # Default single hover heuristic so the task runs standalone.
            policies = [{
                "id": f"{self.opp_role}:heuristic0",
                "kind": "heuristic",
                "checkpoint_path": None,
                "metadata": {"heuristic": "hover"},
            }]
        probs = opp_cfg.get("probs", None)
        if probs is not None:
            probs = OmegaConf.to_container(probs, resolve=True)
        if not probs:
            probs = {p["id"]: 1.0 / len(policies) for p in policies}

        # Frozen RL opponents are PPO policies built for the opponent role's obs
        # layout, which differs from the agent's when only one role uses ESN.
        algo_cfg = opp_cfg.get("algo_cfg", None)
        opp_obs_spec = self.observation_spec.clone()
        opp_obs_spec[("agents", "observation")] = UnboundedContinuous(
            torch.Size([self.num_envs, 1, self._opp_obs_dim]), device=self.device)
        opp_obs_spec[("agents", "state")] = UnboundedContinuous(
            torch.Size([self.num_envs, 1, self._opp_state_dim]), device=self.device)
        self.opponent_bank = FrozenPolicyBank(
            policies,
            opp_obs_spec,
            self.action_spec,
            self.reward_spec,
            algo_cfg,
            self.device,
            switch=OmegaConf.to_container(opp_cfg.get("switch"), resolve=True)
            if opp_cfg.get("switch", None) is not None else None,
            resample=OmegaConf.to_container(opp_cfg.get("resample"), resolve=True)
            if opp_cfg.get("resample", None) is not None else None,
            stochastic=bool(opp_cfg.get("stochastic", False)),
        )
        if self.opponent_bank.resample is not None and self.oracle_desc_table is not None:
            raise ValueError("episode-reset opponent resampling is incompatible with the per-env oracle descriptor")
        self.opponent_bank.assign(probs, self.num_envs)

    def _init_arena_draw(self):
        """Acquire the debug-draw interface and draw the arena box (non-headless)."""
        self.draw = None
        if self._headless or not self.arena_visualize:
            return
        try:
            from isaacsim.util.debug_draw import _debug_draw
            self.draw = _debug_draw.acquire_debug_draw_interface()
        except Exception:
            self.draw = None
            return
        self._draw_arena(torch.arange(self.num_envs, device=self.device))

    def _draw_arena(self, env_ids: torch.Tensor):
        if getattr(self, "draw", None) is None:
            return
        lo = [-self.arena_half_xy, -self.arena_half_xy, self.arena_z_min]
        hi = [self.arena_half_xy, self.arena_half_xy, self.arena_z_max]
        color = (0.1, 0.9, 0.2, 1.0)
        width = 2.0

        def _rect(z, off):
            c = [
                [lo[0] + off[0], lo[1] + off[1], z + off[2]],
                [hi[0] + off[0], lo[1] + off[1], z + off[2]],
                [hi[0] + off[0], hi[1] + off[1], z + off[2]],
                [lo[0] + off[0], hi[1] + off[1], z + off[2]],
                [lo[0] + off[0], lo[1] + off[1], z + off[2]],
            ]
            self.draw.draw_lines(c[:-1], c[1:], [color] * 4, [width] * 4)

        for env_id in env_ids.tolist():
            off = self.envs_positions[env_id].tolist()
            _rect(lo[2], off)   # floor
            _rect(hi[2], off)   # ceiling
            floor = [
                [lo[0] + off[0], lo[1] + off[1], lo[2] + off[2]],
                [hi[0] + off[0], lo[1] + off[1], lo[2] + off[2]],
                [hi[0] + off[0], hi[1] + off[1], lo[2] + off[2]],
                [lo[0] + off[0], hi[1] + off[1], lo[2] + off[2]],
            ]
            ceil = [[x, y, hi[2] + off[2]] for x, y, _ in floor]
            self.draw.draw_lines(floor, ceil, [color] * 4, [width] * 4)

    def _design_scene(self):
        self.pursuer, self.pursuer_controller = MultirotorBase.make(
            self.pursuer_model_name, "PIDRateController",
            device=str(self.device), name="pursuer",
        )
        self.evader, self.evader_controller = MultirotorBase.make(
            self.evader_model_name, "PIDRateController",
            device=str(self.device), name="evader",
        )
        kit_utils.create_ground_plane(
            "/World/defaultGroundPlane",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        )
        self.pursuer.spawn(translations=[(0.0, 0.0, 1.0)])
        self.evader.spawn(translations=[(1.0, 0.0, 1.0)])

        # Role -> (agent drone / controller, opponent drone / controllers).
        # Done here (before _set_specs) so the specs can read the agent drone.
        if self.role == PURSUER:
            self.agent_drone, self.opp_drone = self.pursuer, self.evader
            self.controller = self.pursuer_controller  # RL CTBR controller
            self.opp_rate_controller = self.evader_controller
        else:
            self.agent_drone, self.opp_drone = self.evader, self.pursuer
            self.controller = self.evader_controller
            self.opp_rate_controller = self.pursuer_controller
        self.opp_ctbr = self._make_heuristic_ctbr(self.opp_drone, self.opp_rate_controller)
        # Flies the agent itself with a heuristic (eval of heuristic-vs-heuristic matchups).
        self.agent_ctbr = self._make_heuristic_ctbr(self.agent_drone, self.controller)
        self.apf = APFController(self.opp_ctbr, self.cfg.task)

        return ["/World/defaultGroundPlane"]

    def _make_heuristic_ctbr(self, drone, rate_controller):
        # Heuristic opponents are flown through the proven CTBR + on-board rate
        # PID stack; LeePositionController is only marginally stable and sinks on
        # the motor-lagged Crazyflie.
        g = 9.81
        mass = float(drone.params["mass"])
        per_rotor_max = float(rate_controller.max_thrusts.reshape(-1)[0])
        hover_throttle = math.sqrt(mass * g / (4.0 * per_rotor_max))
        # max_tilt_deg is the dominant knob for scripted-opponent survival: at
        # 42 deg a quarter of the thrust vector points sideways (cos42=0.74), so
        # on the T/W~1.4 Crazyflie any reactive horizontal maneuver -- near a
        # wall OR dodging in open space -- dumped the lift needed to hold
        # altitude and the drone dived (diagnostic: crashes 45% at walls, 25%
        # interior, none a spawn transient). Capping tilt at 22 deg (cos=0.93)
        # keeps a comfortable vertical margin so the opponent cannot fly itself
        # into the ground; it also gentles horizontal accel, which curbs the
        # near-wall momentum that caused the wall overshoots.
        opp_max_tilt = float(self.cfg.task.get("heuristic", {}).get(
            "max_tilt_deg", 22.0))
        return GeometricCTBR(
            mass=mass, g=g, hover_throttle=hover_throttle,
            target_clip=float(rate_controller.target_clip),
            min_ratio=float(rate_controller.min_thrust_ratio),
            max_ratio=float(rate_controller.max_thrust_ratio),
            kp=8.0, kv=6.0, k_att=12.0, k_yaw=2.0, max_tilt_deg=opp_max_tilt,
        )

    def _set_specs(self):
        # pos(3) + rotation (matrix 9 / quat 4 / log 3) + body lin vel(3) + body ang vel(3)
        # + opponent rel distance(3) + opponent rel lin vel(3)
        # + previous action (4, optional)
        obs_dim = 3 + ROT_OBS_DIMS[self.rot_repr] + 3 + 3 + 3 + 3
        if self.use_previous_action:
            obs_dim += self.agent_drone.action_spec.shape[-1]

        self.esn_input_dim = obs_dim
        time_dim = self.time_encoding_dim if self.use_time_encoding else 0
        self._opp_obs_dim = (obs_dim + (self.esn_output_dim if self.opp_use_esn else 0)
                             + 3 * self.oracle_opp_side_accel - 3 * self.opp_drop_rel_vel + 3 * self.opp_adapt)
        self._opp_state_dim = self._opp_obs_dim + time_dim
        if not self.agent_rel_vel:
            if self.use_esn:
                raise ValueError("observation.agent_rel_vel=false is not supported with the agent ESN")
            obs_dim -= 3
        if self.use_esn:
            obs_dim += self.esn_output_dim
        obs_dim += self.oracle_dim + self.adapt_out_dim

        state_dim = obs_dim + time_dim

        self.observation_spec = Composite({
            "agents": {
                "observation": UnboundedContinuous(torch.Size([1, obs_dim])),
                "state": UnboundedContinuous(torch.Size([1, state_dim])),
                "intrinsics": self.agent_drone.intrinsics_spec_flattened.unsqueeze(0),
            }
        }).expand(self.num_envs).to(self.device)
        self.action_spec = Composite({
            "agents": {
                "action": self.agent_drone.action_spec.unsqueeze(0),
            }
        }).expand(self.num_envs).to(self.device)
        self.reward_spec = Composite({
            "agents": {"reward": UnboundedContinuous(torch.Size([1, 1]))}
        }).expand(self.num_envs).to(self.device)
        self.agent_spec["drone"] = AgentSpec(
            "drone", 1,
            observation_key=("agents", "observation"),
            action_key=("agents", "action"),
            state_key=("agents", "state"),
            reward_key=("agents", "reward"),
        )

        self.stats_spec = Composite({
            "return": UnboundedContinuous(torch.Size([1]), device=self.device),
            # exact per-episode sums (thesis F11 pilot): pursuer approach + precision, and the regularisation penalties
            "sum_shaping": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_regularisation": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_approach": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_precision": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_distance": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_survival": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_boundary": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_body_rate": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_action_smoothness": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_cmd_rate": UnboundedContinuous(torch.Size([1]), device=self.device),
            "sum_reward_terminal": UnboundedContinuous(torch.Size([1]), device=self.device),
            "episode_len": UnboundedContinuous(torch.Size([1]), device=self.device),
            "distance": UnboundedContinuous(torch.Size([1]), device=self.device),
            "min_distance": UnboundedContinuous(torch.Size([1]), device=self.device),
            "capture": UnboundedContinuous(torch.Size([1]), device=self.device),
            "time_to_capture": UnboundedContinuous(torch.Size([1]), device=self.device),
            "motor_effort": UnboundedContinuous(torch.Size([1]), device=self.device),
            "crash": UnboundedContinuous(torch.Size([1]), device=self.device),
            "opp_crash": UnboundedContinuous(torch.Size([1]), device=self.device),
            "out_of_bounds": UnboundedContinuous(torch.Size([1]), device=self.device),
            "opp_out_of_bounds": UnboundedContinuous(torch.Size([1]), device=self.device),
            "timeout": UnboundedContinuous(torch.Size([1]), device=self.device),
            "capture_radius": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_approach": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_precision": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_distance": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_body_rate": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_action_smoothness": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_cmd_rate": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_survival": UnboundedContinuous(torch.Size([1]), device=self.device),
            "reward_terminal": UnboundedContinuous(torch.Size([1]), device=self.device),
            "esn_pred_err": UnboundedContinuous(torch.Size([1]), device=self.device),
            "adapt_pred_err": UnboundedContinuous(torch.Size([1]), device=self.device),
        }).expand(self.num_envs).to(self.device)
        if self.payoff_returns:
            for k in ("payoff_return_pursuer", "payoff_return_evader"):
                self.stats_spec[k] = UnboundedContinuous(torch.Size([self.num_envs, 1]), device=self.device)

        self.info_spec = Composite({
            "drone_state": UnboundedContinuous(torch.Size([1, 13]), device=self.device),
            "prev_action": self.agent_drone.action_spec.unsqueeze(0),
            "policy_action": self.agent_drone.action_spec.unsqueeze(0),
        }).expand(self.num_envs).to(self.device)

        self.observation_spec["stats"] = self.stats_spec
        self.observation_spec["info"] = self.info_spec
        self.stats = self.stats_spec.zero()
        self.info = self.info_spec.zero()

    # --------------------------------------------------------------- reset
    def _reset_idx(self, env_ids: torch.Tensor):
        self.stats[env_ids] = 0.0
        if getattr(self, "opponent_bank", None) is not None:
            self.opponent_bank.on_reset(env_ids)   # thesis F16 episode-level opponent sampling (no-op otherwise)
        num_env = len(env_ids)
        self.pursuer._reset_idx(env_ids, self.training)
        self.evader._reset_idx(env_ids, self.training)

        if self.esn is not None:
            self.esn.reset(env_ids)
        if self.opp_esn is not None:
            self.opp_esn.reset(env_ids)
        if self._any_esn:
            self._esn_stepped[env_ids] = False

        agent_pos = self.spawn_pos_dist.sample(torch.Size([num_env, 1]))
        opp_pos = self.spawn_pos_dist.sample(torch.Size([num_env, 1]))
        # Push apart until at least min_spawn_separation.
        for _ in range(8):
            sep = torch.norm(opp_pos - agent_pos, dim=-1, keepdim=True)
            close = (sep < self.min_spawn_separation).squeeze(-1)
            if not bool(close.any()):
                break
            resample = self.spawn_pos_dist.sample(torch.Size([num_env, 1]))
            opp_pos = torch.where(close.unsqueeze(-1), resample, opp_pos)

        agent_rpy = self.spawn_rpy_dist.sample(torch.Size([num_env, 1]))
        opp_rpy = self.spawn_rpy_dist.sample(torch.Size([num_env, 1]))
        agent_rot = euler_to_quaternion(agent_rpy)
        opp_rot = euler_to_quaternion(opp_rpy)

        self.agent_local_pos[env_ids] = agent_pos
        self.opp_local_pos[env_ids] = opp_pos
        theta = torch.rand(num_env, 1, device=self.device) * (2 * torch.pi)
        self.flee_fallback_dir[env_ids] = torch.stack(
            [torch.cos(theta), torch.sin(theta)], dim=-1)

        self.agent_drone.set_world_poses(
            self.envs_positions[env_ids].unsqueeze(1) + agent_pos, agent_rot, env_ids)
        self.opp_drone.set_world_poses(
            self.envs_positions[env_ids].unsqueeze(1) + opp_pos, opp_rot, env_ids)
        zero_vel = torch.zeros(num_env, 1, 6, device=self.device)
        self.agent_drone.set_velocities(zero_vel, env_ids)
        self.opp_drone.set_velocities(zero_vel.clone(), env_ids)

        rel0 = opp_pos - agent_pos
        self.prev_distance[env_ids] = torch.norm(rel0, dim=-1)
        self.stats["min_distance"][env_ids] = self.prev_distance[env_ids]
        self.opp_prev_action[env_ids] = 0.0
        self._prev_rate_action[env_ids] = 0.0
        self._opp_prev_rate_action[env_ids] = 0.0
        self._payoff_disc[env_ids] = 1.0
        self._just_reset[env_ids] = True
        self._oracle_vel_prev[env_ids] = 0.0
        self._oracle_vel_curr[env_ids] = 0.0
        self._oracle_vel_step[env_ids] = 0
        self._oracle_acc_f[env_ids] = 0.0
        self._oracle_pos_step[env_ids] = -1
        self._oracle_pos_n[env_ids] = 0
        self._oside_vel_prev[env_ids] = 0.0
        self._oside_vel_curr[env_ids] = 0.0
        self._oside_vel_step[env_ids] = 0
        if self.adapter is not None:
            self.adapter.reset(env_ids)
            self._adapt_step[env_ids] = -1
        if self.opp_adapter is not None:
            self.opp_adapter.reset(env_ids)
            self._opp_adapt_step[env_ids] = -1
        for est, step in ((self.vel_est, self._vel_est_step), (self.opp_vel_est, self._opp_vel_est_step)):
            if est is not None:
                est.reset(env_ids)
                step[env_ids] = -1

    # ------------------------------------------------------------ sim step
    def _pre_sim_step(self, tensordict: TensorDictBase):
        # RL agent: action arrives already converted to motor commands.
        agent_action = tensordict[("agents", "action")].reshape(self.num_envs, 1, -1)
        self.agent_effort = self.agent_drone.apply_action(agent_action)
        self.current_action = tensordict[("info", "policy_action")]
        self.action_error_order1 = tensordict[("stats", "action_error_order1")]

        if self._any_esn:
            self._esn_stepped[:] = False

        # Frozen opponent: combine RL (CTBR->motor) and heuristic (pos->motor).
        opp_cmds = self._compute_opponent_motor_commands(tensordict)
        self.opp_drone.apply_action(opp_cmds)

    def _compute_opponent_motor_commands(self, tensordict: TensorDictBase) -> torch.Tensor:
        opp_state = self.opp_drone.get_state()[..., :13]  # [N,1,13]
        # Envs that were reset since the last sim step. Latched by _reset_idx
        # because the action tensordict has no "done" key; cleared here so only
        # the first substep after a reset clears the controllers' integral state.
        done = self._just_reset.clone()
        td_done = tensordict.get("done", None)
        if td_done is not None:
            done = done | td_done.reshape(self.num_envs, 1).bool()
        self._just_reset[:] = False

        # Pre-tanh CTBR action [wx,wy,wz,T] per env: RL opponents from the bank,
        # heuristic opponents from the geometric outer loop.
        raw = torch.zeros(
            self.num_envs, 1, self.agent_drone.action_spec.shape[-1], device=self.device)

        self.opponent_bank.update_switch(self.progress_buf, self.dt * self.substeps)
        rl_mask = self.opponent_bank.rl_mask
        if bool(rl_mask.any()):
            if self.opponent_bank.stochastic:
                # _pre_sim_step runs once per physics substep: sample a stochastic opponent once per control step,
                # as the agent's action is (thesis F16); the cache is cleared when the observation is recomputed.
                if self._opp_rl_raw is None:
                    self._opp_rl_raw = self.opponent_bank.rl_raw_actions(self._opp_obs)
                rl_raw = self._opp_rl_raw
            else:
                rl_raw = self.opponent_bank.rl_raw_actions(self._opp_obs)
            raw = torch.where(rl_mask.reshape(-1, 1, 1), rl_raw, raw)

        masks = self.opponent_bank.heuristic_masks()
        if masks:
            target_pos, target_yaw, target_vel = self._heuristic_targets()
            # `done` must be forwarded: GeometricCTBR holds a per-env altitude
            # integrator (ki_z) to null the Crazyflie's steady-state height
            # droop, and it is reset on `done`. Without it the accumulator
            # carried up to +/-i_limit_z of stale error straight into the next
            # episode -- a large persistent thrust bias that pinned the scripted
            # opponent to the floor or pushed it through the ceiling, regardless
            # of what the heuristic geometry commanded.
            heur_raw = self.opp_ctbr.compute(
                opp_state.squeeze(1), target_pos.squeeze(1), target_vel.squeeze(1),
                target_yaw.squeeze(1), done=done,
            ).reshape(self.num_envs, 1, -1)
            any_heur = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            for mask in masks.values():
                any_heur |= mask
            raw = torch.where(any_heur.reshape(-1, 1, 1), heur_raw, raw)

        # Single CTBR -> motor conversion through the on-board rate PID.
        action = torch.tanh(raw)
        self.opp_prev_action = action.detach().clone()
        target_rate, target_thrust = action.split([3, 1], dim=-1)
        ctrl = self.opp_rate_controller
        target_thrust = torch.clamp(
            (target_thrust + 1) / 2,
            min=ctrl.min_thrust_ratio, max=ctrl.max_thrust_ratio) * 2 ** 16
        target_rate = target_rate * 180.0 * ctrl.target_clip
        cmds, _ = ctrl(
            opp_state, target_rate=target_rate, target_thrust=target_thrust,
            reset_pid=done.expand(-1, opp_state.shape[1]))
        torch.nan_to_num_(cmds, 0.0)
        return cmds.reshape(self.num_envs, 1, -1)

    def _resolve_heuristic_masks(self, t: torch.Tensor):
        """Bank masks with switch heuristics ("a>b@T": a before T seconds, b after) expanded to base kinds."""
        t = t.reshape(-1)
        out = {}
        for name, m in self.opponent_bank.heuristic_masks().items():
            if ">" in name:
                pair, switch_t = name.split("@")
                first, second = pair.split(">")
                parts = [(first, m & (t < float(switch_t))), (second, m & (t >= float(switch_t)))]
            else:
                parts = [(name, m)]
            for k, mk in parts:
                k = HEURISTIC_ALIASES.get(k, k)
                out[k] = out[k] | mk if k in out else mk
        return out

    def _heuristic_targets(self):
        """Env-local target position, yaw and target velocity for each heuristic type, blended by mask."""
        opp_pos = self.opp_drone.pos  # [N,1,3] env-local (refreshed in get_state)
        agent_pos = self.agent_drone.pos
        t = (self.progress_buf.float() * self.cfg.sim.dt).reshape(self.num_envs, 1, 1)

        # Default target: hold current position.
        target = opp_pos.clone()
        yaw = torch.zeros(self.num_envs, 1, device=self.device)
        vel = torch.zeros_like(opp_pos)

        masks = self._resolve_heuristic_masks(t)

        if "hover" in masks:
            m = masks["hover"].reshape(-1, 1, 1)
            target = torch.where(m, self.opp_local_pos, target)

        if "circular" in masks:
            # Clamp the orbit centre inward so the whole circle stays in bounds.
            r = min(self.heur_circular_radius, self.arena_half_xy - 0.5)
            cx = self.opp_local_pos[..., 0:1].clamp(
                -self.arena_half_xy + r, self.arena_half_xy - r)
            cy = self.opp_local_pos[..., 1:2].clamp(
                -self.arena_half_xy + r, self.arena_half_xy - r)
            center = torch.cat([cx, cy, self.opp_local_pos[..., 2:3]], dim=-1)
            angle = self.heur_circular_omega * t
            offset = torch.cat([
                r * torch.cos(angle),
                r * torch.sin(angle),
                torch.zeros_like(angle),
            ], dim=-1)
            circ = center + offset
            m = masks["circular"].reshape(-1, 1, 1)
            target = torch.where(m, circ, target)
            circ_yaw = (angle.reshape(self.num_envs, 1) + torch.pi / 2)
            yaw = torch.where(masks["circular"].reshape(-1, 1), circ_yaw, yaw)

        for kind in PURSUIT_HEURISTICS:
            if kind not in masks:
                continue
            p_target, p_vel, p_yaw = self._pursuit_guidance(
                kind, opp_pos, self.opp_drone.vel_w[..., :3],
                agent_pos, self.agent_drone.vel_w[..., :3])
            m = masks[kind].reshape(-1, 1, 1)
            target = torch.where(m, p_target, target)
            vel = torch.where(m, p_vel, vel)
            yaw = torch.where(masks[kind].reshape(-1, 1), p_yaw, yaw)

        flee_kinds = [k for k in ("flee", "weave", "zigzag", "fast_flee") if k in masks]
        if flee_kinds:
            flee_mask = torch.stack([masks[k] for k in flee_kinds]).any(0)
            # Per-env speed multiplier and lateral (perpendicular) oscillation of the flee drive.
            speed_mult = torch.ones(self.num_envs, 1, 1, device=self.device)
            lat_wave = torch.zeros(self.num_envs, 1, 1, device=self.device)
            if "fast_flee" in masks:
                speed_mult = torch.where(masks["fast_flee"].reshape(-1, 1, 1), 1.5, speed_mult)
            if "weave" in masks:
                lat_wave = torch.where(masks["weave"].reshape(-1, 1, 1), torch.sin(2.0 * t), lat_wave)
            if "zigzag" in masks:
                zig = torch.sign(torch.sin(torch.pi * t / 0.75))
                lat_wave = torch.where(masks["zigzag"].reshape(-1, 1, 1), zig, lat_wave)
            # Flee HORIZONTALLY away from the pursuer at a held altitude.
            #
            # The previous version fled along the full 3D `opp_pos - agent_pos`,
            # so whenever the pursuer was above the evader (half of all spawns,
            # both drones spawning uniformly in z) "flee" was a dive command and
            # the motor-lagged Crazyflie flew itself into the floor within a few
            # seconds. Restricting the flee direction to the xy-plane and
            # servoing z back to the spawn altitude makes the evader
            # self-correcting in altitude: it can never descend on purpose, and
            # any sink is actively climbed out of.
            rel_xy = (opp_pos - agent_pos)[..., :2]
            # Directly-overhead tie-break: as the horizontal separation vanishes
            # the flee direction is undefined, so blend in this episode's fixed
            # escape heading instead of letting the evader park under the pursuer.
            d_xy = torch.norm(rel_xy, dim=-1, keepdim=True)
            blend = 1.0 - (d_xy / 0.5).clamp(max=1.0)
            rel_xy = rel_xy + blend * self.flee_fallback_dir
            away_xy = torch.cat(
                [rel_xy, torch.zeros_like(opp_pos[..., 2:3])], dim=-1)
            away = normalize(away_xy)
            # Wall handling has two SEPARATE parts, because coupling them was
            # the bug in the first fix:
            #
            #  * OUTWARD flee drive -- faded to zero as the drone nears the
            #    keep-in edge. A target that recedes outward at full speed right
            #    up to the wall builds momentum a position push cannot brake: the
            #    drone overshot |xy|=arena_half (out of bounds) and the hard tilt
            #    needed to reverse dumped the lift the thrust-limited Crazyflie
            #    needs, so it simultaneously dived into the floor (diagnostic:
            #    49% crash / 45% wall-OOB, both at the walls, descent to -9 m/s).
            #    Fading the outward step lets the CTBR's velocity damping (kv)
            #    coast the drone to a stop inside the arena.
            #  * INWARD push -- ALWAYS active (never faded). This is what curls
            #    the evader along the wall and pulls it back from the edge. The
            #    first fix multiplied the push into the same step as the outward
            #    drive, so fading the step also killed the push and the drone
            #    simply drifted into the wall with nothing pulling it in.
            push = self._boundary_push(opp_pos, margin=self.heur_wall_margin)
            push_xy = torch.cat(
                [push[..., :2], torch.zeros_like(push[..., 2:3])], dim=-1)
            edge = self.arena_half_xy - self.heur_wall_margin
            dist_in = (edge - opp_pos[..., :2].abs().amax(dim=-1, keepdim=True))
            speed_scale = (dist_in / self.heur_brake_zone).clamp(0.0, 1.0)
            full_step = self.heur_speed * self.heur_lookahead * speed_mult
            perp = torch.stack(
                [-away[..., 1], away[..., 0], torch.zeros_like(away[..., 2])], dim=-1)
            outward = away * (full_step * speed_scale) + perp * (0.5 * full_step * lat_wave * speed_scale)
            inward = push_xy * (full_step * self.heur_wall_gain)
            flee = opp_pos + outward + inward
            # Hold the spawn altitude rather than tracking the (possibly sunk)
            # current one, so the evader always has a positive climb setpoint.
            flee = torch.cat([flee[..., :2], self.opp_local_pos[..., 2:3]], dim=-1)
            m = flee_mask.reshape(-1, 1, 1)
            target = torch.where(m, flee, target)
            move = outward + inward
            f_yaw = torch.atan2(move[..., 1], move[..., 0])
            yaw = torch.where(flee_mask.reshape(-1, 1), f_yaw, yaw)

        return self._clamp_heuristic_target(target), yaw, vel

    def _pursuit_guidance(self, name, self_pos, self_vel, other_pos, other_vel):
        """Target position, target velocity and yaw for a scripted pursuer chasing `other`."""
        to_other = other_pos - self_pos
        yaw = torch.atan2(to_other[..., 1], to_other[..., 0])
        if name == "apf":
            target, vel = self.apf.guidance(self_pos, self_vel, other_pos, other_vel, None)
        else:
            target, vel = other_pos, torch.zeros_like(other_pos)
        return target.clone(), vel, yaw

    def _clamp_heuristic_target(self, target: torch.Tensor) -> torch.Tensor:
        # Keep every heuristic target inside the arena shrunk by a safety band,
        # so tracking overshoot can never put the scripted opponent through a
        # wall or below the crash altitude.
        sm = self.heur_safe_margin
        lim = max(self.arena_half_xy - sm, 0.0)
        target[..., 0] = target[..., 0].clamp(-lim, lim)
        target[..., 1] = target[..., 1].clamp(-lim, lim)
        target[..., 2] = target[..., 2].clamp(
            self.arena_z_min + max(sm, 0.5), self.arena_z_max - sm)
        return target

    def agent_heuristic_raw_action(self, name: str, done: torch.Tensor) -> torch.Tensor:
        """Pre-tanh CTBR action flying the agent with a scripted heuristic."""
        name = HEURISTIC_ALIASES.get(name, name)
        if name not in PURSUIT_HEURISTICS or self.role != PURSUER:
            raise NotImplementedError(
                f"agent heuristic {name!r} is only supported as one of "
                f"{PURSUIT_HEURISTICS} for the pursuer")
        agent_state = self.agent_drone.get_state()[..., :13]
        target, vel, yaw = self._pursuit_guidance(
            name, self.agent_drone.pos, self.agent_drone.vel_w[..., :3],
            self.opp_drone.pos, self.opp_drone.vel_w[..., :3])
        target = self._clamp_heuristic_target(target)
        return self.agent_ctbr.compute(
            agent_state.squeeze(1), target.squeeze(1), vel.squeeze(1), yaw.squeeze(1),
            done=done.reshape(self.num_envs, 1),
        ).reshape(self.num_envs, 1, -1)

    def _boundary_push(self, pos: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
        """Inward push per axis that grows within `margin` of each arena wall."""
        margin = max(float(margin), 1e-6)
        half = self.arena_half_xy

        def axis(coord, lo, hi):
            near_lo = (lo + margin - coord).clamp(min=0.0) / margin  # push toward +
            near_hi = (coord - (hi - margin)).clamp(min=0.0) / margin  # push toward -
            return near_lo - near_hi

        px = axis(pos[..., 0:1], -half, half)
        py = axis(pos[..., 1:2], -half, half)
        pz = axis(pos[..., 2:3], self.arena_z_min, self.arena_z_max)
        return torch.cat([px, py, pz], dim=-1)

    # ------------------------------------------------------ obs and reward
    def _agent_observation(self, self_drone, other_drone, prev_action, obs_config,
                           esn=None, esn_mask=None, esn_fit=False, drop_rel_vel=False, rel_vel_w=None):
        """Symmetric observation for ``self_drone``, in its own body frame."""
        self_pos = self_drone.pos
        self_rot_quat = self_drone.rot
        self_vel_b = self_drone.vel_b
        self_vel_w = self_drone.vel_w
        self_previous_action = prev_action
        other_pos = other_drone.pos
        other_vel_w = other_drone.vel_w

        rel_dist = quat_rotate_inverse(self_rot_quat, other_pos - self_pos)
        rel_hdg = normalize(rel_dist)
        rel_vel = quat_rotate_inverse(
            self_rot_quat, other_vel_w[..., :3] - self_vel_w[..., :3])
        if self.rot_repr == "quat":
            rot_mat = quat_canonical(self_rot_quat)
        elif self.rot_repr == "log":
            rot_mat = quat_log(self_rot_quat)
        else:
            rot_mat = quaternion_to_rotation_matrix(self_rot_quat).reshape(
                self.num_envs, 1, 9)

        self_pos_obs = self_pos
        lin_vel = self_vel_b[..., :3]
        ang_vel = self_vel_b[..., 3:6]

        # Additive Gaussian sensor noise (agent only; frozen opponents observe clean).
        if obs_config.get("include_noise", False):
            self_pos_obs = self_pos_obs + torch.randn_like(self_pos_obs) * self.obs_noise_pos_std
            rot_mat = rot_mat + torch.randn_like(rot_mat) * self.obs_noise_rot_std
            if self.rot_repr == "quat":
                rot_mat = quat_canonical(normalize(rot_mat))
            lin_vel = lin_vel + torch.randn_like(lin_vel) * self.obs_noise_lin_vel_std
            ang_vel = ang_vel + torch.randn_like(ang_vel) * self.obs_noise_rot_vel_std
            rel_dist = rel_dist + torch.randn_like(rel_dist) * self.obs_noise_rel_dist_std
            rel_hdg = normalize(rel_dist)
            rel_vel = rel_vel + torch.randn_like(rel_vel) * self.obs_noise_rel_lin_vel_std
        if rel_vel_w is not None:      # estimated relative velocity (already from noisy inputs when noise is on)
            rel_vel = quat_rotate_inverse(self_rot_quat, rel_vel_w)

        obs = [
            self_pos_obs,
            rot_mat,
            lin_vel,
            ang_vel,
            rel_dist if obs_config.get("use_rel_dist", True) else rel_hdg,
        ]
        if not drop_rel_vel:
            obs.append(rel_vel)

        if self.use_previous_action:
            obs.append(self_previous_action)

        if esn is not None:
            target = torch.cat([rel_dist, rel_vel], dim=-1).squeeze(1)
            pred = esn.step(torch.cat(obs, dim=-1).squeeze(1), target, esn_mask, fit=esn_fit)
            obs.append(pred.unsqueeze(1))

        return torch.cat(obs, dim=-1)

    def opponent_z(self, mode: str = "vel") -> torch.Tensor:
        """[N, 9] adapter input (world frame, rel = evader - pursuer).

        vel: [rel_pos, rel_vel, own_vel]; pos: [rel_pos, own_pos, own_vel] (no evader velocity, thesis A3).
        """
        p, e = self.pursuer, self.evader
        second = (e.vel_w[..., :3] - p.vel_w[..., :3])[:, 0] if mode == "vel" else p.pos[:, 0]
        return torch.cat([(e.pos - p.pos)[:, 0], second, p.vel_w[:, 0, :3]], dim=-1)

    def _pos_z_noise_std(self) -> torch.Tensor:
        return torch.tensor([self.obs_noise_rel_dist_std] * 3 + [self.obs_noise_pos_std] * 3
                            + [self.obs_noise_lin_vel_std] * 3, device=self.device)

    def _est_rel_vel(self, est, step_attr, noisy, z=None):
        """Advance a velocity estimator; returns (estimated evader - pursuer velocity [N, 1, 3] world, z used)."""
        if z is None:
            z = self.opponent_z("pos")
            if noisy:
                z = z + torch.randn_like(z) * self._pos_z_noise_std()
        mask = self.progress_buf != getattr(self, step_attr)
        v_e = est.step(z, mask)
        setattr(self, step_attr, self.progress_buf.clone())
        return (v_e - z[:, 6:9]).unsqueeze(1), z

    def _adapt_features(self, z_noisy=None) -> torch.Tensor:
        """Advance the opponent adapter for envs that stepped; returns its output, [N, 1, adapt_out_dim].

        ``z_noisy``: pos-mode input already drawn this step (shared with the velocity estimator)."""
        mask = self.progress_buf != self._adapt_step
        z = self.opponent_z(self.adapt_z_mode) if z_noisy is None else z_noisy
        if self.include_obs_noise and z_noisy is None:
            second = self.obs_noise_rel_lin_vel_std if self.adapt_z_mode == "vel" else self.obs_noise_pos_std
            std = torch.tensor([self.obs_noise_rel_dist_std] * 3 + [second] * 3
                               + [self.obs_noise_lin_vel_std] * 3, device=self.device)
            z = z + torch.randn_like(z) * std
        # pos mode (frozen only): the true evader velocity is used only for the logged error statistic.
        tgt = self.evader.vel_w[:, 0, :3] if self.adapt_z_mode == "pos" else None
        out = self.adapter.step(z, mask, tgt=tgt)
        self._adapt_step = self.progress_buf.clone()
        valid = self.adapter.err_valid & mask
        err = self.stats["adapt_pred_err"]
        self.stats["adapt_pred_err"][:] = torch.where(
            valid.unsqueeze(-1), torch.lerp(err, self.adapter.err.unsqueeze(-1), 1 - self.alpha), err)
        if self.adapter.kind == "stack":
            return out.unsqueeze(1)
        if self.adapter.target == "dvel":
            # Predicted mean evader acceleration over the horizon, scaled like the O2a oracle (x0.1).
            out = out * (0.1 / (self.adapter.H * self.dt * self.substeps))
        return quat_rotate_inverse(self.agent_drone.rot, out.unsqueeze(1))

    def _opp_adapt_features(self) -> torch.Tensor:
        """Adapter output for the frozen pursuer (clean inputs), same scaling and frame as _adapt_features."""
        mask = self.progress_buf != self._opp_adapt_step
        mode = self.adapt_z_mode
        tgt = self.evader.vel_w[:, 0, :3] if mode == "pos" else None
        out = self.opp_adapter.step(self.opponent_z(mode), mask, tgt=tgt)
        self._opp_adapt_step = self.progress_buf.clone()
        if self.opp_adapter.target == "dvel":
            out = out * (0.1 / (self.opp_adapter.H * self.dt * self.substeps))
        return quat_rotate_inverse(self.opp_drone.rot, out.unsqueeze(1))

    def _oracle_features(self) -> torch.Tensor:
        """Privileged opponent information for the X4 oracle diagnostics, [N, 1, oracle_dim]."""
        feats = []
        if self.oracle_opp_accel and self.oracle_accel_source == "pos":
            # Second difference of the evader position estimate (own position + relative position).
            new = self.progress_buf != self._oracle_pos_step
            p = self.opp_drone.pos.clone()
            if self.include_obs_noise:
                p = p + torch.randn_like(p) * self.obs_noise_pos_std + torch.randn_like(p) * self.obs_noise_rel_dist_std
            n3 = new.reshape(1, -1, 1, 1)
            shifted = torch.stack([p, self._oracle_p[0], self._oracle_p[1]])
            self._oracle_p = torch.where(n3, shifted, self._oracle_p)
            self._oracle_pos_n = self._oracle_pos_n + new.long()
            self._oracle_pos_step = self.progress_buf.clone()
            dt = self.dt * self.substeps
            acc_w = (self._oracle_p[0] - 2 * self._oracle_p[1] + self._oracle_p[2]) / dt ** 2
            acc_w = torch.where((self._oracle_pos_n >= 3).reshape(-1, 1, 1), acc_w, torch.zeros_like(acc_w))
            if self.oracle_accel_ema > 0:
                nn = new.reshape(-1, 1, 1)
                self._oracle_acc_f = torch.where(
                    nn, self._oracle_acc_f + self.oracle_accel_ema * (acc_w - self._oracle_acc_f), self._oracle_acc_f)
                acc_w = self._oracle_acc_f
            feats.append(0.1 * quat_rotate_inverse(self.agent_drone.rot, acc_w))
        elif self.oracle_opp_accel:
            new = (self.progress_buf != self._oracle_vel_step).reshape(-1, 1, 1)
            v = self.opp_drone.vel_w[..., :3]
            if self.include_obs_noise:
                v = v + torch.randn_like(v) * self.obs_noise_rel_lin_vel_std
            self._oracle_vel_prev = torch.where(new, self._oracle_vel_curr, self._oracle_vel_prev)
            self._oracle_vel_curr = torch.where(new, v, self._oracle_vel_curr)
            self._oracle_vel_step = self.progress_buf.clone()
            acc_w = (self._oracle_vel_curr - self._oracle_vel_prev) / (self.dt * self.substeps)
            if self.oracle_accel_ema > 0:
                self._oracle_acc_f = torch.where(
                    new, self._oracle_acc_f + self.oracle_accel_ema * (acc_w - self._oracle_acc_f),
                    self._oracle_acc_f)
                acc_w = self._oracle_acc_f
            feats.append(0.1 * quat_rotate_inverse(self.agent_drone.rot, acc_w))
        if self.oracle_opp_command:
            feats.append(self.opp_prev_action)
        if self.oracle_desc_table is not None:
            feats.append(self._oracle_desc)
        return torch.cat(feats, dim=-1)

    def _opp_side_accel(self) -> torch.Tensor:
        """The agent's acceleration as seen by the frozen opponent: same finite difference and scaling as the
        velocity-source opp_accel oracle, in the opponent's body frame, noise-free. [N, 1, 3]"""
        new = (self.progress_buf != self._oside_vel_step).reshape(-1, 1, 1)
        v = self.agent_drone.vel_w[..., :3]
        self._oside_vel_prev = torch.where(new, self._oside_vel_curr, self._oside_vel_prev)
        self._oside_vel_curr = torch.where(new, v, self._oside_vel_curr)
        self._oside_vel_step = self.progress_buf.clone()
        acc_w = (self._oside_vel_curr - self._oside_vel_prev) / (self.dt * self.substeps)
        return 0.1 * quat_rotate_inverse(self.opp_drone.rot, acc_w)

    def _compute_state_and_obs(self):
        self.agent_drone.get_state()
        self.opp_drone.get_state()

        esn_mask = ~self._esn_stepped if self._any_esn else None

        rel_vel_w, z_noisy = None, None
        if self.vel_est is not None:
            rel_vel_w, z_noisy = self._est_rel_vel(self.vel_est, "_vel_est_step", self.include_obs_noise)
        opp_rel_vel_w = None
        if self.opp_vel_est is not None:
            opp_rel_vel_w, _ = self._est_rel_vel(self.opp_vel_est, "_opp_vel_est_step", False)
        obs = self._agent_observation(
            self.agent_drone, self.opp_drone, self.current_action, self.obs_cfg,
            self.esn, esn_mask,
            esn_fit=self.training and self.esn is not None and self.esn.readout != "per_env",
            drop_rel_vel=not self.agent_rel_vel, rel_vel_w=rel_vel_w)
        # Opponent observation for the frozen policy on the next pre-sim step.
        self._opp_rl_raw = None
        self._opp_obs = self._agent_observation(
            self.opp_drone, self.agent_drone, self.opp_prev_action, self.obs_cfg,
            self.opp_esn, esn_mask, drop_rel_vel=self.opp_drop_rel_vel, rel_vel_w=opp_rel_vel_w)
        if self.opp_adapter is not None:
            self._opp_obs = torch.cat([self._opp_obs, self._opp_adapt_features()], dim=-1)
        if self.oracle_opp_side_accel:
            self._opp_obs = torch.cat([self._opp_obs, self._opp_side_accel()], dim=-1)

        if self._any_esn:
            self._esn_stepped[:] = True
        if self.use_esn:
            err = self.stats["esn_pred_err"]
            self.stats["esn_pred_err"][:] = torch.where(
                esn_mask.unsqueeze(-1),
                torch.lerp(err, self.esn.err.unsqueeze(-1), 1 - self.alpha),
                err,
            )

        state = obs
        if self.adapter is not None:
            share = z_noisy if (self.adapt_z_mode == "pos" and self.include_obs_noise) else None
            obs = torch.cat([obs, self._adapt_features(share)], dim=-1)
            state = obs
        if self.oracle_dim:
            obs = torch.cat([obs, self._oracle_features()], dim=-1)
            state = obs
        if self.use_time_encoding:
            t = (self.progress_buf / self.max_episode_length).unsqueeze(-1)
            state = torch.cat(
                [obs, t.expand(-1, self.time_encoding_dim).unsqueeze(1)], dim=-1)

        drone_state = self.agent_drone.get_state()[..., :13]
        self.info["drone_state"][:] = drone_state

        # Capture and arena violations. Computed here (before
        # _compute_reward_and_done) so the terminal snapshot is latched into the
        # stats that get cloned below; otherwise the episode resets first and
        # every terminal stat logs as zero.
        agent_pos = self.agent_drone.pos
        opp_pos = self.opp_drone.pos
        distance = torch.norm(opp_pos - agent_pos, dim=-1)  # [N,1]
        self._distance = distance
        self._captured = distance <= self.active_capture_radius  # [N,1]
        # CRASH (ground/NaN): full loss for the crasher, neutral for the other.
        # LEAVE ARENA: terminal loss for the evader only; neutral for the pursuer.
        self._agent_crash = (
            self._crashed(agent_pos) | torch.isnan(agent_pos).any(-1))
        self._opp_crash = (
            self._crashed(opp_pos) | torch.isnan(opp_pos).any(-1))
        self._agent_oob = self._out_of_arena(agent_pos)
        self._opp_oob = self._out_of_arena(opp_pos)

        captured = self._captured.float()
        newly = ((captured > 0) & (self.stats["capture"] <= 0)).float()
        self.stats["capture"][:] = torch.maximum(self.stats["capture"], captured)
        cap_time = self.progress_buf.unsqueeze(1).float() * self.cfg.sim.dt
        self.stats["time_to_capture"][:] = torch.where(
            newly > 0, cap_time, self.stats["time_to_capture"])
        self.stats["motor_effort"] += self.agent_effort
        self.stats["distance"].lerp_(distance, 1 - self.alpha)
        self.stats["min_distance"][:] = torch.minimum(
            self.stats["min_distance"], distance)
        self.stats["crash"][:] = torch.maximum(
            self.stats["crash"], self._agent_crash.float())
        self.stats["opp_crash"][:] = torch.maximum(
            self.stats["opp_crash"], self._opp_crash.float())
        self.stats["out_of_bounds"][:] = torch.maximum(
            self.stats["out_of_bounds"], self._agent_oob.float())
        self.stats["opp_out_of_bounds"][:] = torch.maximum(
            self.stats["opp_out_of_bounds"], self._opp_oob.float())

        # Resolve the episode outcome here too, so the terminal snapshot is
        # latched before these stats are cloned into the observation below.
        self._truncated = (self.progress_buf >= self.max_episode_length - 1).reshape(
            self.num_envs, 1)
        if self.reward_mode == "roncero":
            # F8: capture terminal; any crash / out-of-arena (either agent) and the timeout are truncations.
            self._terminated, self._truncated, self._timeout = roncero_reward.outcome(
                self._captured, self._agent_crash, self._opp_crash, self._agent_oob, self._opp_oob, self._truncated)
            own_end = self._agent_crash | self._agent_oob
            self._win = self._captured if self.role == PURSUER else self._timeout
            self._loss = (own_end | self._timeout if self.role == PURSUER else self._captured | own_end) & ~self._win
            self._terminal_reward = torch.zeros(self.num_envs, 1, device=self.device)   # Eq. (9)-(11) have none
            self.stats["reward_terminal"][:] = self._terminal_reward
            self.stats["timeout"][:] = torch.maximum(self.stats["timeout"], self._timeout.float())
            return self._finish_state(obs, state)
        # Only the evader is confined to the arena by default; v3 also ends on pursuer OOB.
        evader_oob = self._agent_oob if self.role == EVADER else self._opp_oob
        pursuer_oob = self._agent_oob if self.role == PURSUER else self._opp_oob
        self._terminated = (
            self._captured | self._agent_crash | self._opp_crash | evader_oob)
        if self.abl_truncate_pursuer_oob:
            self._terminated |= pursuer_oob
        self._timeout = self._truncated & ~self._terminated
        if self.role == PURSUER:
            win = self._captured                      # only an actual capture wins
            loss = self._agent_crash | self._timeout  # crashed, or ran out of time
            if self.abl_truncate_pursuer_oob:
                loss = loss | self._agent_oob
        else:
            win = self._timeout                       # survived the full episode
            loss = self._captured | self._agent_crash | self._agent_oob
        self._win = win
        self._loss = loss & ~win
        # The opponent crashing or (evader) leaving the arena is neutral for the agent.
        self._terminal_reward = self.reward_terminal_weight * (
            self._win.float() - self._loss.float())
        if (self.abl_no_timeout or self.abl_closing_discount or self.abl_truncate_failures
                or self.abl_no_timeout_evader or self.abl_truncate_pursuer_oob or self.abl_oob_neutral):
            pursuer = self.role == PURSUER
            pd, ed = (self.agent_drone, self.opp_drone) if pursuer else (self.opp_drone, self.agent_drone)
            v_close = roncero_reward.closing_speed(pd.pos[:, 0], pd.vel_w[:, 0, :3], ed.pos[:, 0], ed.vel_w[:, 0, :3])
            beta = torch.exp(-self.roncero_k["alpha_close"] * torch.relu(v_close - self.roncero_k["v_safe"]))
            self._terminal_reward, self._terminated, self._truncated = roncero_reward.ablate(
                self._terminal_reward, self._terminated, self._truncated, self._timeout, self._captured, beta,
                self.reward_terminal_weight, pursuer, self.abl_no_timeout, self.abl_closing_discount,
                self.abl_truncate_failures,
                self.abl_no_timeout_evader, self.abl_truncate_pursuer_oob, pursuer_oob,
                self.abl_oob_neutral, self._agent_oob & ~self._agent_crash)
        self.stats["reward_terminal"][:] = self._terminal_reward
        self.stats["timeout"][:] = torch.maximum(
            self.stats["timeout"], self._timeout.float())
        return self._finish_state(obs, state)

    def _finish_state(self, obs, state):
        intrinsics = self.agent_drone.intrinsics
        intrinsics_flat = torch.cat([
            intrinsics["mass"], intrinsics["inertia"], intrinsics["com"],
            intrinsics["KF"], intrinsics["KM"], intrinsics["tau_up"],
            intrinsics["tau_down"], intrinsics["drag_coef"],
        ], dim=-1)

        return TensorDict({
            "agents": {
                "observation": obs,
                "state": state,
                "intrinsics": intrinsics_flat,
            },
            "stats": self.stats.clone(),
            "info": self.info.clone(),
        }, self.batch_size)

    def _compute_reward_and_done(self):
        agent_pos = self.agent_drone.pos
        agent_vel_b = self.agent_drone.vel_b

        # distance and capture were computed in _compute_state_and_obs.
        distance = self._distance
        previous_distance = self.prev_distance
        delta = previous_distance - distance
        # Approach + precision potential (shaping.py; gamma None = the original plain differences).
        approach_shaping, precision = shaping.shaping(
            self.prev_distance, distance, self.reward_approach_weight, self.reward_precision_weight,
            self.reward_precision_scale, self.shaping_gamma, self._terminated)
        first_step = (self.progress_buf == 0).reshape(self.num_envs, 1).float()
        precision = precision * (1.0 - first_step)
        self.prev_distance = distance.detach().clone()

        body_rate = agent_vel_b[..., 3:6]
        body_rate_pen = self.reward_body_rate_weight * torch.norm(
            body_rate, dim=-1)  # [N,1]

        # Action-jerk penalty: norm of the CTBR action delta this step (already
        # computed by the PIDRateController transform and latched in
        # _pre_sim_step). Bang-bang commands -> large jerk every step.
        smoothness_pen = (self.reward_action_smoothness_weight
                          * self.action_error_order1)  # [N,1]

        # Commanded body-rate magnitude (tanh action, rate channels only).
        cmd_rate = self.current_action[..., :3].reshape(self.num_envs, -1)
        cmd_rate_pen = self.reward_cmd_rate_weight * torch.norm(
            cmd_rate, dim=-1, keepdim=True)  # [N,1]

        # Outcome was resolved (and latched into stats) in _compute_state_and_obs.
        truncated = self._truncated
        terminated = self._terminated
        done_mask = terminated | truncated
        terminal = self._terminal_reward

        # Dense inward push so the boundary is learned before it is hit.
        if self.role == EVADER:
            bounds_pen = self.reward_bounds_weight * self._bounds_proximity(agent_pos)
        elif self.pursuer_bounds_penalty:
            bounds_pen = self.reward_bounds_weight * self._bounds_proximity(agent_pos)
        elif self.reward_floor_weight > 0:
            bounds_pen = self.reward_floor_weight * self._floor_proximity(agent_pos)
        else:
            bounds_pen = torch.zeros(self.num_envs, 1, device=self.device)

        zero = torch.zeros_like(body_rate_pen)
        if self.reward_mode == "roncero":
            pursuer = self.role == PURSUER
            pd, ed = (self.agent_drone, self.opp_drone) if pursuer else (self.opp_drone, self.agent_drone)
            v_close = roncero_reward.closing_speed(pd.pos[:, 0], pd.vel_w[:, 0, :3], ed.pos[:, 0], ed.vel_w[:, 0, :3])
            rate = self.current_action[..., :3].reshape(self.num_envs, 3)       # once per control step
            self._rate_jerk_sq, self._prev_rate_action = roncero_reward.rate_jerk(rate, self._prev_rate_action)
            reward = roncero_reward.reward(pursuer, self._captured, delta, body_rate, self._rate_jerk_sq,
                                           self._agent_crash | self._agent_oob, v_close, self.roncero_k)
            if self.payoff_returns:
                opp_rate = self.opp_prev_action[..., :3].reshape(self.num_envs, 3)
                opp_jerk, self._opp_prev_rate_action = roncero_reward.rate_jerk(opp_rate, self._opp_prev_rate_action)
                opp_reward = roncero_reward.reward(not pursuer, self._captured, delta, self.opp_drone.vel_b[..., 3:6],
                                                   opp_jerk, self._opp_crash | self._opp_oob, v_close, self.roncero_k)
                r_p, r_e = (reward, opp_reward) if pursuer else (opp_reward, reward)
                self.stats["payoff_return_pursuer"] += self._payoff_disc * r_p
                self.stats["payoff_return_evader"] += self._payoff_disc * r_e
                self._payoff_disc *= self.payoff_gamma
            zero = torch.zeros_like(reward)
            self.stats["reward_approach"].lerp_(self.roncero_k["k_app"] * delta if pursuer else zero, 1 - self.alpha)
            self.stats["reward_precision"].lerp_(zero, 1 - self.alpha)
            self.stats["reward_survival"].lerp_(zero if pursuer else zero + self.roncero_k["k_s"], 1 - self.alpha)
            self.stats["return"] += reward
            self.stats["episode_len"][:] = self.progress_buf.unsqueeze(1)
            self.stats["capture_radius"][:] = self.active_capture_radius
            self.global_step += 1
            self._update_success_radius()
            return TensorDict({
                "agents": {"reward": reward.unsqueeze(-1)},
                "done": done_mask,
                "terminated": terminated,
                "truncated": truncated,
            }, self.batch_size)

        # Optional dense distance penalty (pursuer shaping; see __init__).
        if self.role == PURSUER and self.use_distance:
            reward_distance = self._reward_distance(distance)
        else:
            reward_distance = torch.zeros(self.num_envs, 1, device=self.device)

        self.stats["sum_reward_approach"] += approach_shaping if self.role == PURSUER else zero
        self.stats["sum_reward_precision"] += precision if self.role == PURSUER else zero
        self.stats["sum_reward_distance"] += reward_distance
        self.stats["sum_reward_survival"] += self.reward_step if self.role == EVADER else zero
        self.stats["sum_reward_boundary"] -= bounds_pen
        self.stats["sum_reward_body_rate"] -= body_rate_pen
        self.stats["sum_reward_action_smoothness"] -= smoothness_pen
        self.stats["sum_reward_cmd_rate"] -= cmd_rate_pen
        self.stats["sum_reward_terminal"] += self._terminal_reward

        if self.role == PURSUER:
            approach = approach_shaping
            reward = (approach + precision + reward_distance - body_rate_pen
                      - smoothness_pen - cmd_rate_pen - bounds_pen + terminal)
            self.stats["reward_approach"].lerp_(approach, 1 - self.alpha)
            self.stats["reward_precision"].lerp_(precision, 1 - self.alpha)
            self.stats["reward_survival"].lerp_(torch.zeros_like(reward), 1 - self.alpha)
        else:
            survival = torch.full_like(body_rate_pen, self.reward_step)
            reward = (survival - body_rate_pen - smoothness_pen
                      - cmd_rate_pen - bounds_pen + terminal)
            self.stats["reward_approach"].lerp_(torch.zeros_like(reward), 1 - self.alpha)
            self.stats["reward_precision"].lerp_(torch.zeros_like(reward), 1 - self.alpha)
            self.stats["reward_survival"].lerp_(survival, 1 - self.alpha)

        self.stats["reward_distance"].lerp_(reward_distance, 1 - self.alpha)
        self.stats["reward_body_rate"].lerp_(-body_rate_pen, 1 - self.alpha)
        self.stats["reward_action_smoothness"].lerp_(-smoothness_pen, 1 - self.alpha)
        self.stats["reward_cmd_rate"].lerp_(-cmd_rate_pen, 1 - self.alpha)
        self.stats["return"] += reward
        if self.role == PURSUER:
            self.stats["sum_shaping"] += approach + precision
        self.stats["sum_regularisation"] -= body_rate_pen + smoothness_pen + cmd_rate_pen
        self.stats["episode_len"][:] = self.progress_buf.unsqueeze(1)
        self.stats["capture_radius"][:] = self.active_capture_radius

        if self.reward_diagnostics is not None:
            raw_approach, raw_precision = shaping.shaping(
                previous_distance, distance, 1.0, 1.0,
                self.reward_precision_scale, self.shaping_gamma, self._terminated)
            raw_precision *= 1.0 - first_step
            event = self._win.float() - self._loss.float()
            event = torch.where(self._timeout, torch.zeros_like(event), event)
            raw = {
                "approach": raw_approach if self.role == PURSUER else zero,
                "precision": raw_precision if self.role == PURSUER else zero,
                "distance": distance if self.role == PURSUER else zero,
                "survival": torch.ones_like(zero) if self.role == EVADER else zero,
                "boundary": -self._bounds_proximity(agent_pos),
                "body_rate": -torch.norm(body_rate, dim=-1),
                "action_smoothness": -self.action_error_order1,
                "cmd_rate": -torch.norm(cmd_rate, dim=-1, keepdim=True),
                "terminal": event,
            }
            weighted = {
                "approach": approach_shaping if self.role == PURSUER else zero,
                "precision": precision if self.role == PURSUER else zero,
                "distance": reward_distance,
                "survival": torch.full_like(zero, self.reward_step) if self.role == EVADER else zero,
                "boundary": -bounds_pen, "body_rate": -body_rate_pen,
                "action_smoothness": -smoothness_pen, "cmd_rate": -cmd_rate_pen,
                "terminal": terminal,
            }
            self.reward_diagnostics.record(raw, weighted, reward, done_mask, {
                "capture": self._captured, "own_crash": self._agent_crash,
                "opponent_crash": self._opp_crash, "own_oob": self._agent_oob,
                "opponent_oob": self._opp_oob, "timeout": self._timeout,
            })

        # Advance the global capture-radius curriculum once per simulator step.
        self.global_step += 1
        self._update_success_radius()

        return TensorDict({
            "agents": {"reward": reward.unsqueeze(-1)},
            "done": done_mask,
            "terminated": terminated,
            "truncated": truncated,
        }, self.batch_size)

    def _reward_distance(self, distance: torch.Tensor) -> torch.Tensor:
        """Negative reward scaled by distance to the opponent (pursuer shaping).

        Mirrors Intercept._reward_distance_to_evader: reward_distance_weight is
        negative, so being far from the evader is penalized.
        """
        return self.reward_distance_weight * distance

    @property
    def active_capture_radius(self) -> float:
        """Fixed eval radius outside training, else the current curriculum radius."""
        if not self.training:
            return self.success_radius_eval
        return self.success_radius

    def _update_success_radius(self):
        """Linearly shrink the capture radius from init toward end with global step."""
        radius = self.success_radius_init - self.success_radius_lr * float(
            self.global_step)
        self.success_radius = max(radius, self.success_radius_end)

    def _crashed(self, pos: torch.Tensor) -> torch.Tensor:
        """True where the drone has hit the ground (altitude below the crash threshold)."""
        z = pos[..., 2]  # [N,1]
        return z < self.minimum_altitude

    def _out_of_arena(self, pos: torch.Tensor) -> torch.Tensor:
        """True where the drone has left the arena through a wall or the ceiling
        (floor excluded: that is a crash). Only terminal for the evader."""
        x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]  # each [N,1]
        return (
            (x.abs() > self.arena_half_xy)
            | (y.abs() > self.arena_half_xy)
            | (z > self.arena_z_max)
        )

    def _out_of_bounds(self, pos: torch.Tensor) -> torch.Tensor:
        x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]  # each [N,1]
        return (
            (x.abs() > self.arena_half_xy)
            | (y.abs() > self.arena_half_xy)
            | (z < self.arena_z_min)
            | (z > self.arena_z_max)
        )

    def _bounds_proximity(self, pos: torch.Tensor) -> torch.Tensor:
        """0 deep inside the arena, ramping to 1 at each wall."""
        m = max(self.bounds_margin, 1e-6)
        half = self.arena_half_xy

        def axis(coord, lo, hi):
            return torch.maximum(
                (lo + m - coord).clamp(min=0.0), (coord - (hi - m)).clamp(min=0.0)
            ) / m

        px = axis(pos[..., 0], -half, half)
        py = axis(pos[..., 1], -half, half)
        pz = axis(pos[..., 2], self.arena_z_min, self.arena_z_max)
        return torch.maximum(torch.maximum(px, py), pz).clamp(0.0, 1.0)  # [N,1]

    def _floor_proximity(self, pos: torch.Tensor) -> torch.Tensor:
        """The floor part of _bounds_proximity: 0 above arena_z_min + bounds_margin, ramping to 1 at arena_z_min."""
        m = max(self.bounds_margin, 1e-6)
        return ((self.arena_z_min + m - pos[..., 2]).clamp(min=0.0) / m).clamp(0.0, 1.0)  # [N,1]
