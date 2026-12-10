# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, subject to the conditions in the LICENSE
# file at the repository root.
"""Shared, dependency-light building blocks for deploying an Intercept policy.

This module intentionally depends **only** on ``torch`` and the Python standard
library so that it can be imported both inside the Isaac Sim training
environment (Python 3.11 ``.venv``, used by :mod:`export_policy`) and inside the
Crazyswarm2 environment (Python 3.10 ``.venv-crazyswarm``, used by
:mod:`intercept_controller`).

It must **not** import ``omni_drones``, ``torchrl``, ``isaacsim`` or ``rclpy``.

The two pieces of task-specific logic that have to match the training pipeline
bit-for-bit live here:

* :func:`build_observation` reproduces
  ``Intercept._compute_state_and_obs`` in
  ``omni_drones/envs/single/intercept.py``.
* :func:`decode_action_to_ctbr` reproduces the command half of the
  ``PIDRateController`` action transform in
  ``omni_drones/utils/torchrl/transforms.py``.

Keeping these in one small, unit-testable module avoids silent drift between
training and deployment.
"""
from __future__ import annotations

import dataclasses
import json
import os
import numpy as np
from dataclasses import dataclass
from dataclasses import field
from typing import Optional

import torch

# Format identifier written into ``metadata.json`` so the controller can refuse
# to load artifacts produced by an incompatible exporter.
# v2: observation reordered and body-rate component made unconditional.
# v3: relative heading is expressed in the pursuer body frame. The evader
#     direction slot optionally carries the raw relative-distance vector
#     (``use_relative_distance``) instead of the normalized heading; old v3
#     metadata without that key defaults to the heading, so it stays readable.
ARTIFACT_VERSION = 3


# ---------------------------------------------------------------------------
# Configuration payloads (serialised into metadata.json alongside the policy)
# ---------------------------------------------------------------------------
@dataclass
class ObsConfig:
    """Observation layout for the Intercept task.

    Mirrors the flags read in ``Intercept.__init__`` / ``_set_specs`` that
    determine the observation composition. The defaults match
    ``cfg/task/Intercept.yaml`` (``obs_dim == 19`` without previous action,
    ``obs_dim == 23`` with it).

    The component order is fixed by ``Intercept._compute_state_and_obs``:
    altitude/position, rotation matrix, body linear velocity, body angular
    velocity, evader direction slot (body-frame relative heading, or the raw
    relative-distance vector when ``use_relative_distance`` is set),
    [relative linear velocity], [previous action].
    """

    use_ab_world_frame: bool = False
    use_relative_distance: bool = False
    use_relative_velocity: bool = False
    use_previous_action: bool = False
    # Attitude slot: 'matrix' (vec(R), 9-D), 'quat' (w >= 0, 4-D) or 'log' (log(R), 3-D).
    rot_repr: str = 'matrix'
    # ESN-OA: 6-D prediction (rel distance + rel lin vel) appended after the base obs.
    use_esn: bool = False
    esn_dim: int = 6
    obs_dim: int = 19
    action_dim: int = 4

    def base_obs_dim(self) -> int:
        """Observation dimension before the ESN prediction is appended."""
        return self.obs_dim - (self.esn_dim if self.use_esn else 0)

    def expected_obs_dim(self) -> int:
        """Recompute the observation dimension from the layout flags."""
        # rotation + body lin vel + body rot vel
        pursuer_state_dim = rotation_obs_dim(self.rot_repr) + 3 + 3
        pursuer_state_dim += 3 if self.use_ab_world_frame else 1

        # Evader direction slot: heading or raw relative distance, both 3D.
        evader_state_dim = 3
        if self.use_relative_velocity:
            evader_state_dim += 3

        result = pursuer_state_dim + evader_state_dim
        if self.use_previous_action:
            result += self.action_dim
        if self.use_esn:
            result += self.esn_dim
        return result


@dataclass
class CTBRConfig:
    """Parameters needed to decode a raw policy action into a CTBR command.

    Mirrors the attributes read by the ``PIDRateController`` action transform
    and controller. Only the values required to reproduce the *command* (not
    the on-board PID, which the firmware performs itself) are kept.
    """

    target_clip: float = 1.0
    min_thrust_ratio: float = 0.0
    max_thrust_ratio: float = 0.9
    # ``LPF_coef`` is kept for completeness / diagnostics only; it does not
    # influence the command sent to the drone (see decode_action_to_ctbr).
    lpf_coef: float = 1.0
    dt: float = 0.02


@dataclass
class PolicyMetadata:
    """Everything the controller needs besides the TorchScript weights."""

    artifact_version: int
    algo: str
    obs: ObsConfig = field(default_factory=ObsConfig)
    ctbr: CTBRConfig = field(default_factory=CTBRConfig)
    sim_dt: float = 0.02
    # Free-form provenance (checkpoint path, task name, git hash, ...).
    notes: dict = field(default_factory=dict)

    # -- (de)serialisation ---------------------------------------------------
    def to_dict(self) -> dict:
        return {
            'artifact_version': self.artifact_version,
            'algo': self.algo,
            'obs': dataclasses.asdict(self.obs),
            'ctbr': dataclasses.asdict(self.ctbr),
            'sim_dt': self.sim_dt,
            'notes': self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'PolicyMetadata':
        return cls(
            artifact_version=int(data['artifact_version']),
            algo=str(data['algo']),
            obs=ObsConfig(**data['obs']),
            ctbr=CTBRConfig(**data['ctbr']),
            sim_dt=float(data.get('sim_dt', 0.02)),
            notes=dict(data.get('notes', {})),
        )


def save_metadata(metadata: PolicyMetadata, path: str) -> None:
    """Write ``metadata`` to ``path`` as pretty-printed JSON."""
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(metadata.to_dict(), handle, indent=2, sort_keys=True)


def load_metadata(path: str) -> PolicyMetadata:
    """Read :class:`PolicyMetadata` from a JSON file, validating the version."""
    with open(path, 'r', encoding='utf-8') as handle:
        data = json.load(handle)
    # Checked before parsing: older payloads carry fields this version dropped.
    version = int(data.get('artifact_version', -1))
    if version != ARTIFACT_VERSION:
        raise ValueError(
            f'Incompatible artifact version {version} '
            f'(expected {ARTIFACT_VERSION}). Re-run export_policy.py.'
        )
    return PolicyMetadata.from_dict(data)


# ---------------------------------------------------------------------------
# Math helpers (kept byte-compatible with omni_drones/utils/torch.py)
# ---------------------------------------------------------------------------
def normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalise along the last dim, matching ``omni_drones`` (eps=1e-6)."""
    return x / (torch.norm(x, dim=-1, keepdim=True) + eps)


def quaternion_to_rotation_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Convert a ``(w, x, y, z)`` quaternion to a rotation matrix.

    Row-major flattening of the returned ``[..., 3, 3]`` matrix matches the
    ``pursuer_rot`` observation component. Copied verbatim from
    ``omni_drones/utils/torch.py`` to avoid importing the (Isaac-coupled)
    package at deploy time.
    """
    w, x, y, z = torch.unbind(quaternion, dim=-1)
    tx = 2.0 * x
    ty = 2.0 * y
    tz = 2.0 * z
    twx = tx * w
    twy = ty * w
    twz = tz * w
    txx = tx * x
    txy = ty * x
    txz = tz * x
    tyy = ty * y
    tyz = tz * y
    tzz = tz * z

    matrix = torch.stack(
        [
            1 - (tyy + tzz),
            txy - twz,
            txz + twy,
            txy + twz,
            1 - (txx + tzz),
            tyz - twx,
            txz - twy,
            tyz + twx,
            1 - (txx + tyy),
        ],
        dim=-1,
    )
    return matrix.unflatten(matrix.dim() - 1, (3, 3))


def quaternion_to_rotation_matrix_np(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a ``(w, x, y, z)`` quaternion to a 3x3 rotation matrix as a NumPy array."""
    w, x, y, z = quat_wxyz
    tx, ty, tz = 2.0 * x, 2.0 * y, 2.0 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    return np.array([
        [1 - (tyy + tzz), txy - twz, txz + twy],
        [txy + twz, 1 - (txx + tzz), tyz - twx],
        [txz - twy, tyz + twx, 1 - (txx + tyy)],
    ], dtype=np.float64)


def quat_rotate_inverse(quat_wxyz: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate a vector by the inverse of a quaternion (world -> body frame).

    Equivalent to ``R^T @ v`` where ``R`` is the rotation matrix for ``quat_wxyz``.
    Matches ``omni_drones/utils/torch.py::quat_rotate_inverse`` so that the
    deployment observation pipeline produces bit-identical values to training.

    Args:
        quat_wxyz: ``[..., 4]`` quaternion in ``(w, x, y, z)`` convention.
        vec: ``[..., 3]`` vector expressed in world frame.

    Returns:
        ``[..., 3]`` vector rotated into the body frame.
    """
    q_vec = quat_wxyz[..., 1:]          # (x, y, z)
    q_imag_sq = (q_vec * q_vec).sum(-1, keepdim=True)

    # Inverse (world -> body) rotation: R^T v. The cross-product term is
    # SUBTRACTED (the forward rotation adds it). This mirrors
    # omni_drones/utils/torch.py::quat_rotate_inverse (a - b + c).
    factor0 = quat_wxyz[..., :1] ** 2 - q_imag_sq
    dot = (q_vec * vec).sum(-1, keepdim=True)
    cross = torch.cross(q_vec, vec, dim=-1)
    return factor0 * vec + 2.0 * dot * q_vec - 2.0 * quat_wxyz[..., :1] * cross


def rotation_obs_dim(rot_repr: str) -> int:
    dims = {'matrix': 9, 'quat': 4, 'log': 3}
    if rot_repr not in dims:
        raise ValueError(f"rot_repr must be one of {list(dims)}, got {rot_repr!r}")
    return dims[rot_repr]


def rotation_obs(quat_wxyz: torch.Tensor, rot_repr: str, eps: float = 1e-6) -> torch.Tensor:
    """Attitude observation slot, matching training (omni_drones/utils/torch.py quat_canonical/quat_log)."""
    dim = rotation_obs_dim(rot_repr)
    if dim == 9:
        rot = quaternion_to_rotation_matrix(quat_wxyz)
        return rot.reshape(*rot.shape[:-2], 9)
    q = torch.where(quat_wxyz[..., :1] < 0, -quat_wxyz, quat_wxyz)
    if dim == 4:
        return q
    w, v = q[..., :1], q[..., 1:]
    n = v.norm(dim=-1, keepdim=True)
    scale = torch.where(n > eps, 2.0 * torch.atan2(n, w) / n.clamp(min=eps), 2.0 / w.clamp(min=eps))
    return scale * v


# ---------------------------------------------------------------------------
# Observation construction
# ---------------------------------------------------------------------------
def build_observation(
    cfg: ObsConfig,
    pursuer_pos: torch.Tensor,
    pursuer_quat_wxyz: torch.Tensor,
    pursuer_lin_vel: torch.Tensor,
    pursuer_ang_vel: torch.Tensor,
    evader_pos: torch.Tensor,
    previous_action: Optional[torch.Tensor] = None,
    evader_lin_vel_world: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Assemble the Intercept observation vector from raw states.

    All tensors have a trailing feature dimension and may carry arbitrary
    leading batch dimensions. Rotational quantities follow Isaac conventions:
    the quaternion is ``(w, x, y, z)``. Pursuer linear/angular velocities are
    already expressed in the **body** frame (as returned by
    ``drone.get_state()``), so no further rotation is applied for those.

    The relative heading and evader velocity (when provided via
    ``use_relative_velocity``) are expressed in the pursuer body frame, matching
    :meth:`Intercept._compute_state_and_obs`. When ``cfg.use_relative_distance``
    is set, the evader direction slot carries the *raw* (unnormalized)
    body-frame relative-distance vector instead of the normalized heading, so
    the policy can perceive range. Evader velocity is expected in the world
    frame and *is* rotated into the pursuer body frame before computing the
    relative difference, so that the observation matches what training sees
    (see :meth:`Intercept._compute_state_and_obs`).

    Args:
        cfg: Observation layout flags (must match the trained policy).
        pursuer_pos: ``[..., 3]`` pursuer position in world frame.
        pursuer_quat_wxyz: ``[..., 4]`` pursuer orientation as ``(w, x, y, z)``.
        pursuer_lin_vel: ``[..., 3]`` pursuer linear velocity (body frame).
        pursuer_ang_vel: ``[..., 3]`` pursuer angular velocity (body frame).
        evader_pos: ``[..., 3]`` evader (target) position in world frame.
        previous_action: ``[..., 4]`` previous action of the pursuer [-1, 1],
            required only when ``cfg.use_previous_action`` is True.
        evader_lin_vel_world: ``[..., 3]`` evader linear velocity (world frame),
            required only when ``cfg.use_relative_velocity`` is True.

    Returns:
        ``[..., obs_dim]`` observation tensor.
    """
    # Body-frame relative position; raw vector encodes range, normalized gives
    # heading only. Mirrors Intercept._compute_state_and_obs' either/or slot.
    evader_rel = quat_rotate_inverse(
        pursuer_quat_wxyz, evader_pos - pursuer_pos
    )  # (3), pursuer body frame
    evader_slot = evader_rel if cfg.use_relative_distance else normalize(evader_rel)
    pursuer_rot = rotation_obs(pursuer_quat_wxyz, cfg.rot_repr)  # (9), (4) or (3)

    if cfg.use_ab_world_frame:
        components = [pursuer_pos]  # (3)
    else:
        components = [pursuer_pos[..., 2:3]]  # altitude only (1)

    components += [
        pursuer_rot,      # (9), (4) or (3)
        pursuer_lin_vel,  # (3)
        pursuer_ang_vel,  # (3)
        evader_slot,      # (3) heading or raw relative distance
    ]

    if cfg.use_relative_velocity:
        if evader_lin_vel_world is None:
            raise ValueError(
                'use_relative_velocity=True requires evader_lin_vel_world.'
            )
        # R^T v_e - v_p_body == R^T (v_e - v_p), matching the env formulation.
        evader_lin_vel_body = quat_rotate_inverse(
            pursuer_quat_wxyz, evader_lin_vel_world)
        components.append(evader_lin_vel_body - pursuer_lin_vel)  # (3)

    if cfg.use_previous_action:
        if previous_action is None:
            raise ValueError(
                'use_previous_action=True requires previous_action.'
            )
        components.append(previous_action)  # (4)

    obs = torch.cat(components, dim=-1)
    if obs.shape[-1] != cfg.base_obs_dim():
        raise ValueError(
            f'Assembled observation has dim {obs.shape[-1]} but metadata '
            f'declares base obs_dim={cfg.base_obs_dim()}. Check the ObsConfig flags.'
        )
    return obs


def build_esn_target(
    pursuer_pos: torch.Tensor,
    pursuer_quat_wxyz: torch.Tensor,
    pursuer_lin_vel: torch.Tensor,
    evader_pos: torch.Tensor,
    evader_lin_vel_world: torch.Tensor,
) -> torch.Tensor:
    """ESN RLS target: body-frame evader rel distance (3) + rel lin vel (3),
    matching ``Intercept._compute_state_and_obs`` (pursuer_lin_vel is body frame)."""
    rel_dist = quat_rotate_inverse(pursuer_quat_wxyz, evader_pos - pursuer_pos)
    rel_vel = quat_rotate_inverse(pursuer_quat_wxyz, evader_lin_vel_world) - pursuer_lin_vel
    return torch.cat([rel_dist, rel_vel], dim=-1)


# ---------------------------------------------------------------------------
# Action decoding: raw policy action -> collective-thrust / body-rate command
# ---------------------------------------------------------------------------
@dataclass
class CTBRCommand:
    """A collective-thrust + body-rate setpoint.

    ``body_rate_deg`` is ``[roll_rate, pitch_rate, yaw_rate]`` in deg/s (the
    unit the on-board rate controller expects). ``thrust_ratio`` is the
    normalised collective thrust in ``[0, 1]``; ``thrust_pwm`` is the same value
    mapped to the firmware's ``[0, 65535]`` motor-command range.
    """

    body_rate_deg: torch.Tensor  # [..., 3]
    thrust_ratio: torch.Tensor   # [..., 1]
    thrust_pwm: torch.Tensor     # [..., 1]


def decode_action_to_ctbr(raw_action: torch.Tensor, cfg: CTBRConfig) -> CTBRCommand:
    """Decode a raw policy action into a CTBR command.

    This reproduces the *command* computation of the ``PIDRateController``
    action transform (``omni_drones/utils/torchrl/transforms.py``). Note that
    in the reference implementation the low-pass filter only affects a logged
    action-error statistic and the ``prev_action`` buffer; the command itself
    is computed from the raw ``tanh`` outputs. The decoding is therefore
    **stateless**, and the on-board firmware performs the rate PID that turns
    this CTBR setpoint into motor commands.

    Args:
        raw_action: ``[..., 4]`` unbounded network output ``[wx, wy, wz, thr]``.
        cfg: Decoding parameters (must match the trained controller).

    Returns:
        A :class:`CTBRCommand`.
    """
    action = torch.tanh(raw_action)  # -> [-1, 1]
    target_rate, target_thrust = action.split([3, 1], dim=-1)

    # Body-rate target in deg/s.
    body_rate_deg = target_rate * 180.0 * cfg.target_clip

    # Collective thrust: map [-1, 1] -> [0, 1] then clamp to the trained range.
    thrust_ratio = torch.clamp(
        (target_thrust + 1.0) / 2.0,
        min=cfg.min_thrust_ratio,
        max=cfg.max_thrust_ratio,
    )
    thrust_pwm = thrust_ratio * (2 ** 16)

    return CTBRCommand(
        body_rate_deg=body_rate_deg,
        thrust_ratio=thrust_ratio,
        thrust_pwm=thrust_pwm,
    )


# ---------------------------------------------------------------------------
# Motion-capture (OptiTrack / NatNet) pose transformation
# ---------------------------------------------------------------------------
# These helpers deliberately use plain Python floats (not torch) so they add
# negligible per-frame overhead at mocap streaming rates (100-360 Hz) and keep
# this module importable in every deployment environment.

# Default body-frame correction (qx, qy, qz, qw) mapping the rigid-body axes as
# defined in Motive onto the ROS FLU body convention (X forward, Y left, Z up).
# Tune per rigid-body definition; override via MocapConfig.body_to_flu_quat_xyzw.
DEFAULT_MOCAP_BODY_TO_FLU_QUAT_XYZW = (
    0.0, 0.0, -0.7071067811865476, 0.7071067811865476,
)


def _read_yaml(path: str) -> dict:
    """Parse a YAML file into a plain ``dict`` (``yaml`` imported lazily)."""
    import yaml  # type: ignore[import]

    with open(path, 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


@dataclass
class MocapConfig:
    """Network + frame-convention settings for a NatNet mocap stream.

    Quaternions here follow the NatNet/ROS ``(qx, qy, qz, qw)`` ordering (note
    that this differs from the Isaac ``(w, x, y, z)`` order used by the
    observation helpers above).
    """

    enabled: bool = True
    server_ip: str = '127.0.0.1'
    # None => auto-detect the local interface that routes to ``server_ip``.
    local_ip: Optional[str] = None
    multicast_address: str = '239.255.42.99'
    command_port: int = 1510
    data_port: int = 1511
    pursuer_rigid_body_id: int = 31
    evader_rigid_body_id: int = 32
    # Maximum forwarding rate for extpose updates to the drone.
    mocap_send_rate_hz: float = 30.0
    body_to_flu_quat_xyzw: tuple = DEFAULT_MOCAP_BODY_TO_FLU_QUAT_XYZW
    publish_tf: bool = True
    world_frame: str = 'world'
    orientation_align_time: float = 2.0  # seconds to align mocap orientation with EKF


def load_mocap_config_from_yaml(path: str) -> MocapConfig:
    """Load a :class:`MocapConfig` from the ``mocap`` section of a YAML file.

    Extra keys are ignored; missing optional fields fall back to their defaults.
    """
    return MocapConfig(**_read_yaml(path)['mocap'])


@dataclass
class MocapPose:
    """A transformed rigid-body pose ready to feed a Crazyflie / ROS TF tree."""

    rigid_body_id: int
    position: tuple            # (x, y, z) metres, world frame (Z up)
    quat_xyzw: tuple           # (qx, qy, qz, qw) ROS FLU body-in-world
    tracking_valid: bool

    @property
    def quat_wxyz(self) -> tuple:
        """Return the orientation in Isaac ``(w, x, y, z)`` order."""
        x, y, z, w = self.quat_xyzw
        return (w, x, y, z)


def quat_multiply_xyzw(q1: tuple, q2: tuple) -> tuple:
    """Hamilton product of two ``(x, y, z, w)`` quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def quat_normalize_xyzw(q: tuple, eps: float = 1e-12) -> tuple:
    """Return the unit quaternion for ``(x, y, z, w)`` (identity if degenerate)."""
    x, y, z, w = q
    norm = (x * x + y * y + z * z + w * w) ** 0.5
    if norm < eps:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / norm
    return (x * inv, y * inv, z * inv, w * inv)


def transform_mocap_pose(
    cfg: MocapConfig,
    rigid_body_id: int,
    position,
    quat_xyzw,
    tracking_valid: bool,
) -> MocapPose:
    """Transform a raw NatNet rigid-body pose into the ROS FLU convention.

    The fixed ``cfg.body_to_flu_quat_xyzw`` correction is applied on the right
    of the measured orientation so that the reported body axes coincide with the
    ROS FLU convention (X forward, Y left, Z up). Position is passed through
    unchanged (configure Motive for a Z-up world to match ROS REP-103).

    Args:
        cfg: Mocap configuration carrying the body-frame correction.
        rigid_body_id: Motive streaming id of the rigid body.
        position: ``(x, y, z)`` world-frame position (metres).
        quat_xyzw: ``(qx, qy, qz, qw)`` orientation as reported by NatNet.
        tracking_valid: Motive's per-body tracking-valid flag.

    Returns:
        A :class:`MocapPose` with the corrected orientation.
    """
    corrected = quat_normalize_xyzw(
        quat_multiply_xyzw(tuple(quat_xyzw), tuple(cfg.body_to_flu_quat_xyzw)))
    return MocapPose(
        rigid_body_id=int(rigid_body_id),
        position=(float(position[0]), float(position[1]), float(position[2])),
        quat_xyzw=corrected,
        tracking_valid=bool(tracking_valid),
    )


# Standard artifact file names, referenced by both scripts.
POLICY_TS_FILENAME = 'policy_ts.pt'
METADATA_FILENAME = 'metadata.json'
ESN_FILENAME = 'esn.pt'
_ESN_MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'omni_drones', 'utils', 'esn.py',
)


def load_esn(artifact_dir: str, device: torch.device = torch.device('cpu')):
    """Build a single-env ``BatchedESN`` from ``esn.pt`` (reservoir weights + hparams)."""
    import importlib.util

    # Loaded by file path: importing the omni_drones package would pull in Isaac Sim.
    spec = importlib.util.spec_from_file_location('_omni_drones_esn', _ESN_MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = torch.load(os.path.join(artifact_dir, ESN_FILENAME), map_location='cpu')
    return module.BatchedESN.from_export(data, num_envs=1, device=device)


def esn_augment(esn, obs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """One ESN-OA tick: RLS update on ``target``, reservoir step on ``obs``, append prediction."""
    pred = esn.step(obs.reshape(1, -1), target.reshape(1, -1))
    return torch.cat([obs.reshape(1, -1), pred], dim=-1)


def artifact_paths(output_dir: str) -> 'tuple[str, str]':
    """Return ``(torchscript_path, metadata_path)`` inside ``output_dir``."""
    return (
        os.path.join(output_dir, POLICY_TS_FILENAME),
        os.path.join(output_dir, METADATA_FILENAME),
    )


# ---------------------------------------------------------------------------
# Drone representation
# ---------------------------------------------------------------------------
@dataclass
class DroneConfig:
    """Configuration for a single drone, used to instantiate a :class:`Drone`."""

    name: str
    uri: str
    cache_dir: Optional[str] = None
    control_dt: float = 0.02
    max_thrust_pwm: float = 65535.0
    rate_sign: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    log_period_ms: int = 20
    state_timeout: float = 0.5
    min_altitude: float = 0.15


def load_drone_config_from_yaml(path: str, drone_name: str) -> DroneConfig:
    """Load a :class:`DroneConfig` from the ``drone_name`` section of a YAML file.

    Extra keys are ignored; missing optional fields fall back to their defaults.
    """
    return DroneConfig(**_read_yaml(path)[drone_name])


@dataclass
class DroneState:
    """Live drone state with an Isaac-style ``(w, x, y, z)`` quaternion."""

    pos: np.ndarray                 # (3,)
    quat_wxyz: np.ndarray           # (4,)
    lin_vel: np.ndarray             # (3,) world frame
    ang_vel: np.ndarray             # (3,) body frame (rad/s)
    stamp: float                    # seconds (wall clock)
    motor_pwm: Optional[np.ndarray] = None   # (4,) motor.m1-m4 (0-65535), Crazyflie only; for flight logs
    vbat: Optional[float] = None             # pm.vbat (V), Crazyflie only; for flight logs
    fw_ctrl: Optional[np.ndarray] = None     # (6,) firmware PID controller: controller.rollRate/pitchRate/yawRate
                                             # (rate setpoint, deg/s) and controller.cmd_roll/cmd_pitch/cmd_yaw
                                             # (rate PID outputs); Crazyflie only; for flight logs
