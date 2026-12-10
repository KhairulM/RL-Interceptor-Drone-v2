import logging
import struct
import threading
import time
import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod

from typing import Optional

import rclpy
from geometry_msgs.msg import TransformStamped, PoseStamped

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncLogger import SyncLogger
from cflib.crtp.crtpstack import CRTPPacket, CRTPPort

import intercept_common as ic

logger = logging.getLogger(__name__)

# CTBR setpoints go out as the generic commander's cppmEmu packet in rate mode. The legacy RPYT packet
# (cflib commander.send_setpoint) is capped at thrust 60000 of 65535 in the firmware (crtp_commander_rpyt.c
# MAX_THRUST), about 8 % below the full-range thrust the policies are trained with; cppmEmu maps 0-65535.
CPPM_SETPOINT_TYPE = 3
CPPM_RATE_RP_DPS = 720.0     # cppm.rateRoll / cppm.ratePitch, set in _setup_params (persistent params)
CPPM_RATE_YAW_DPS = 400.0    # cppm.rateYaw
# Pre-flight: largest allowed difference between the estimator's heading and the mocap heading after the reset.
HEADING_TOLERANCE_DEG = 10.0


def yaw_from_quat_xyzw(q) -> float:
    """Heading (rad, about world z) of an (x, y, z, w) quaternion."""
    x, y, z, w = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def cppm_rate_setpoint(roll_rate: float, pitch_rate: float, yaw_rate: float, thrust_pwm: float) -> bytes:
    """cppmEmu payload (rate mode) giving the firmware the same setpoint as send_setpoint(roll, pitch, yaw, thrust)
    in rate mode, without its thrust cap: attitudeRate = (roll, -pitch, -yaw) deg/s, thrust = thrust_pwm.

    Channels are 1000-2000 (firmware: rate = -(ch - 1500) / 500 * max_rate, thrust = (ch - 1000) / 1000 * 65535);
    aux channel 0 below 1500 turns self-levelling off (rate mode). Resolution: 1.4 deg/s roll/pitch, 0.8 deg/s yaw,
    66 PWM thrust.
    """
    def channel(value: float) -> int:
        return int(round(min(2000.0, max(1000.0, value))))
    return struct.pack(
        '<BBHHHHH', CPPM_SETPOINT_TYPE, 1,                         # type, header: one aux channel
        channel(1500.0 - 500.0 * roll_rate / CPPM_RATE_RP_DPS),
        channel(1500.0 + 500.0 * pitch_rate / CPPM_RATE_RP_DPS),
        channel(1500.0 + 500.0 * yaw_rate / CPPM_RATE_YAW_DPS),
        channel(1000.0 + 1000.0 * thrust_pwm / 65535.0),
        1000)                                                      # aux 0: self-levelling off

STAB_MODE_ROLL_PARAM = 'flightmode.stabModeRoll'
STAB_MODE_PITCH_PARAM = 'flightmode.stabModePitch'
STAB_ESTIMATOR_PARAM = 'stabilizer.estimator'
STAB_MODE_RATE = 0
STAB_MODE_ANGLE = 1
STAB_ESTIMATOR_DEFAULT = 1
STAB_ESTIMATOR_KALMAN = 2


class DronePosePublisher:
    def __init__(self, world_frame: str = 'world', node_name: str = 'intercept_drone_pose') -> None:
        self._world_frame = world_frame
        self._node_name = node_name
        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init()
        self._node = rclpy.create_node(node_name)
        self._pub = self._node.create_publisher(PoseStamped, 'drone_pose', 10)
        self._pubs: dict[str, rclpy.publisher.Publisher] = {}
        self._connected = True

    def register(self, drone_id: str) -> None:
        if drone_id not in self._pubs:
            self._pubs[drone_id] = self._node.create_publisher(PoseStamped, f'drone_pose/{drone_id}', 10)

    def publish(self, drone_id: str, drone: ic.DroneState) -> None:
        if not self._connected or not rclpy.ok():
            return

        publisher = self._pubs.get(drone_id)
        if publisher is None:
            logger.warning('No publisher registered for drone_id: %s', drone_id)
            return

        msg = PoseStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = self._world_frame
        px, py, pz = drone.pos
        msg.pose.position.x = float(px)
        msg.pose.position.y = float(py)
        msg.pose.position.z = float(pz)
        qw, qx, qy, qz = drone.quat_wxyz
        msg.pose.orientation.x = float(qx)
        msg.pose.orientation.y = float(qy)
        msg.pose.orientation.z = float(qz)
        msg.pose.orientation.w = float(qw)
        publisher.publish(msg)


class StateBuffer:
    """Accumulates the latest state from several cflib log blocks.

    Log callbacks run on a background thread, so all reads/writes go through a
    lock and consumers take an immutable :class:`ic.DroneState` snapshot.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pos = np.zeros(3)
        self._vel = np.zeros(3)
        self._quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
        self._ang_vel_body_rad = np.zeros(3)
        self._motor_pwm: Optional[np.ndarray] = None
        self._vbat: Optional[float] = None
        self._fw_ctrl: Optional[np.ndarray] = None
        self._pos_stamp = 0.0
        self._att_stamp = 0.0

    def update_pos_vel(self, x, y, z, vx, vy, vz) -> None:
        with self._lock:
            self._pos = np.array([x, y, z], dtype=np.float64)
            self._vel = np.array([vx, vy, vz], dtype=np.float64)
            self._pos_stamp = time.time()

    def update_quat(self, qw, qx, qy, qz) -> None:
        with self._lock:
            self._quat_wxyz = np.array([qw, qx, qy, qz], dtype=np.float64)
            self._att_stamp = time.time()

    def update_gyro_deg(self, gx, gy, gz) -> None:
        with self._lock:
            self._ang_vel_body_rad = np.radians(
                np.array([gx, gy, gz], dtype=np.float64))

    def update_motors(self, m1, m2, m3, m4, vbat) -> None:
        with self._lock:
            self._motor_pwm = np.array([m1, m2, m3, m4], dtype=np.float64)
            self._vbat = float(vbat)

    def update_fw_ctrl(self, roll_rate, pitch_rate, yaw_rate, out_roll, out_pitch, out_yaw) -> None:
        with self._lock:
            self._fw_ctrl = np.array([roll_rate, pitch_rate, yaw_rate, out_roll, out_pitch, out_yaw],
                                     dtype=np.float64)

    def snapshot(self) -> Optional[ic.DroneState]:
        """Return the latest state, or ``None`` if no pose has arrived yet."""
        with self._lock:
            if self._pos_stamp == 0.0 or self._att_stamp == 0.0:
                return None
            return ic.DroneState(
                pos=self._pos.copy(),
                quat_wxyz=self._quat_wxyz.copy(),
                lin_vel=self._vel.copy(),
                ang_vel=self._ang_vel_body_rad.copy(),
                stamp=min(self._pos_stamp, self._att_stamp),
                motor_pwm=None if self._motor_pwm is None else self._motor_pwm.copy(),
                vbat=self._vbat,
                fw_ctrl=None if self._fw_ctrl is None else self._fw_ctrl.copy(),
            )


class Drone(ABC):

    @abstractmethod
    def connect(self):
        raise NotImplementedError

    @abstractmethod
    def setup(self):
        raise NotImplementedError

    @abstractmethod
    def disconnect(self):
        raise NotImplementedError

    @abstractmethod
    def arm(self):
        raise NotImplementedError

    @abstractmethod
    def disarm(self):
        raise NotImplementedError

    @abstractmethod
    def takeoff(self, height, duration: float = 3.0):
        raise NotImplementedError

    @abstractmethod
    def land(self):
        raise NotImplementedError

    @abstractmethod
    def get_state(self) -> Optional[ic.DroneState]:
        raise NotImplementedError

    @abstractmethod
    def set_param(self, group, name, value):
        raise NotImplementedError

    @abstractmethod
    def send_mocap_pose(self, pose: ic.MocapPose):
        raise NotImplementedError

    @abstractmethod
    def send_mocap_pos(self, position: tuple[float, float, float]):
        raise NotImplementedError

    @abstractmethod
    def send_ctbr(self, command: ic.CTBRCommand):
        raise NotImplementedError

    @abstractmethod
    def send_position_setpoint(self, x: float, y: float, z: float,
                               yaw_deg: float = 0.0):
        raise NotImplementedError


class CrazyflieDrone(Drone):
    def __init__(self, drone_config: ic.DroneConfig, pose_publisher: Optional[DronePosePublisher] = None):
        self.name = drone_config.name
        self.uri = drone_config.uri
        self.drone_config = drone_config

        self.max_thrust_pwm = drone_config.max_thrust_pwm
        self.rate_sign = np.array(drone_config.rate_sign)
        self.control_dt = drone_config.control_dt
        self.log_period_ms = max(10, int(drone_config.log_period_ms))

        self.cf = Crazyflie(rw_cache=drone_config.cache_dir)
        self.state = StateBuffer()
        self.connected = False
        self.armed = False
        self.pose_publisher = pose_publisher

        if self.pose_publisher is not None:
            self.pose_publisher.register(drone_id=self.name)

        self.mocap_orientation_aligned = threading.Event()
        self.mocap_pose: Optional[ic.MocapPose] = None     # latest accepted mocap frame (set by MocapReceiver)

    def _relax_setpoint_priority(self, wait_s: float = 0.1) -> None:
        """Hand control back to the high-level commander after low-level setpoints."""
        try:
            self.cf.commander.send_notify_setpoint_stop()
        except Exception:
            logger.warning('[%s] Error relaxing commander priority for %s', self.name, self.uri)
            return
        if wait_s > 0.0:
            time.sleep(wait_s)

    def _require_connected(self, action: str) -> bool:
        """Return ``True`` if connected, otherwise log why ``action`` was skipped."""
        if not self.connected:
            logger.info('[%s] Cannot %s, not connected to %s', self.name, action, self.uri)
        return self.connected

    def _require_armed(self, action: str) -> bool:
        """Return ``True`` if armed, otherwise log why ``action`` was skipped."""
        if not self.armed:
            logger.info('[%s] Cannot %s, drone is not armed', self.name, action)
        return self.armed

    def connect(self, timeout: float = 15.0):
        self.cf.connected.add_callback(self._on_connected)
        self.cf.connection_lost.add_callback(self._on_disconnected)
        self.cf.connection_failed.add_callback(self._on_connection_failed)
        self._connect_error = None
        self.cf.open_link(self.uri)

        # SAFETY_PLAN B10: fail instead of waiting forever (wrong URI, sim / radio not running).
        deadline = time.time() + timeout
        while not self.connected:
            if self._connect_error is not None or time.time() > deadline:
                try:
                    self.cf.close_link()
                except Exception:
                    pass
                raise ConnectionError(f'[{self.name}] could not connect to {self.uri}: '
                                      f'{self._connect_error or f"timeout after {timeout:.0f} s"}')
            time.sleep(0.1)

    def _on_connection_failed(self, link_uri, msg=None):
        self._connect_error = msg or 'connection failed'

    def setup(self):
        self._setup_params()
        self._setup_loggers()

    def disconnect(self):
        self.cf.close_link()
        deadline = time.time() + 1.0
        while self.connected and time.time() < deadline:
            time.sleep(0.05)
        if self.connected:
            logger.info('[%s] Disconnected from %s', self.name, self.uri)
            self.connected = False

    def arm(self):
        if not self._require_connected('arm'):
            return

        self.cf.supervisor.send_arming_request(True)
        time.sleep(1.0)

        logger.info('[%s] Arming request sent. Waiting for Mocap to align orientation...', self.name)

        aligned = self.mocap_orientation_aligned.wait(timeout=10.0)
        if not aligned:
            logger.warning('[%s] Mocap orientation not aligned. '
                           'Position estimate may be inaccurate.', self.name)

        mocap_yaw = self._reset_estimator_to_mocap()
        converged = self._is_estimator_converged(timeout=10.0)
        if not converged:
            logger.warning('[%s] Kalman filter not converged. '
                           'Position estimate may be inaccurate.', self.name)
        heading_error = self._heading_error_deg(mocap_yaw)
        self.arm_status = {'mocap_aligned': bool(aligned), 'estimator_converged': bool(converged),
                           'heading_error_deg': heading_error}

        # The first setpoint must be a zero-thrust one to unlock the commander.
        self.cf.commander.send_setpoint(0.0, 0.0, 0.0, 0)
        time.sleep(0.1)
        self._relax_setpoint_priority()

        self.armed = True
        logger.info('[%s] Armed. Commander unlocked. Ready to take off.', self.name)
        return self.arm_status

    def disarm(self):
        if not self._require_connected('disarm'):
            return
        self.cf.supervisor.send_arming_request(False)
        time.sleep(1.0)

        self.armed = False
        logger.info('[%s] Disarmed. Commander locked. Motors stopped.', self.name)

    def takeoff(self, height, duration: float = 3.0):
        if not self._require_connected('takeoff') or not self._require_armed('takeoff'):
            return

        logger.info('[%s] Taking off to %.2f m over %.1f s...', self.name, height, duration)

        self._relax_setpoint_priority()
        self.cf.high_level_commander.takeoff(height, duration)
        time.sleep(duration + 1.0)  # wait for takeoff to complete

    def takeoff_async(self, height, duration: float = 3.0) -> bool:
        """Start a high-level take-off and return immediately (take off several drones at once)."""
        if not self._require_connected('takeoff') or not self._require_armed('takeoff'):
            return False
        logger.info('[%s] Taking off to %.2f m over %.1f s...', self.name, height, duration)
        self._relax_setpoint_priority(wait_s=0.02)
        self.cf.high_level_commander.takeoff(height, duration)
        return True

    def land(self, duration: float = 3.0):
        if not self._require_connected('land') or not self._require_armed('land'):
            return

        logger.info('[%s] Landing over %.1f s...', self.name, duration)

        self._relax_setpoint_priority()
        self.cf.high_level_commander.land(0.1, duration)
        time.sleep(duration + 1.0)  # wait for landing to complete

    def go_to_async(self, x: float, y: float, z: float, yaw_rad: float, duration: float) -> bool:
        """Start a high-level go_to and return immediately. Unlike a landing, the firmware keeps holding the end point
        afterwards (a finished landing switches the motors off, wherever the drone is)."""
        if not self._require_connected('go_to') or not self._require_armed('go_to'):
            return False
        self._relax_setpoint_priority(wait_s=0.02)
        self.cf.high_level_commander.go_to(float(x), float(y), float(z), float(yaw_rad), float(duration))
        return True

    def land_async(self, duration: float = 3.0) -> bool:
        """Start a high-level landing and return immediately (SAFETY_PLAN B1: land several drones at once)."""
        if not self._require_connected('land') or not self._require_armed('land'):
            return False
        logger.info('[%s] Landing over %.1f s...', self.name, duration)
        self._relax_setpoint_priority(wait_s=0.02)
        self.cf.high_level_commander.land(0.1, duration)
        return True

    def emergency_stop(self) -> None:
        """Motors off immediately (supervisor emergency stop)."""
        logger.warning('[%s] EMERGENCY STOP', self.name)
        try:
            self.cf.supervisor.send_emergency_stop()
        except Exception:
            self.cf.loc.send_emergency_stop()
        self.armed = False

    def get_state(self) -> Optional[ic.DroneState]:
        return self.state.snapshot()

    def set_param(self, group, name, value):
        self.cf.param.set_value(f'{group}.{name}', value)

    def send_mocap_pose(self, pose: ic.MocapPose):
        px, py, pz = pose.position
        qx, qy, qz, qw = pose.quat_xyzw
        try:
            self.cf.extpos.send_extpose(px, py, pz, qx, qy, qz, qw)
        except Exception:  # pragma: no cover - link may be tearing down
            logger.error('[%s] Error sending mocap pose to %s', self.name, self.uri)

    def send_mocap_pos(self, position: tuple[float, float, float]):
        px, py, pz = position
        try:
            self.cf.extpos.send_extpos(px, py, pz)
        except Exception:  # pragma: no cover - link may be tearing down
            logger.error('[%s] Error sending mocap position to %s', self.name, self.uri)

    def send_ctbr(self, command: ic.CTBRCommand):
        rates = command.body_rate_deg.detach().cpu().numpy().reshape(-1)  # deg/s
        sign = self.rate_sign

        roll_rate = float(sign[0]) * float(rates[0])
        pitch_rate = float(sign[1]) * float(rates[1])
        yaw_rate = float(sign[2]) * float(rates[2])
        thrust = int(np.clip(
            float(command.thrust_pwm.detach().cpu().item()),
            0.0, self.max_thrust_pwm))
        pk = CRTPPacket()
        pk.port = CRTPPort.COMMANDER_GENERIC
        pk.channel = 0
        pk.data = cppm_rate_setpoint(roll_rate, pitch_rate, yaw_rate, thrust)
        self.cf.send_packet(pk)

    def send_position_setpoint(self, x: float, y: float, z: float,
                               yaw_deg: float = 0.0):
        self.cf.commander.send_position_setpoint(
            float(x), float(y), float(z), float(yaw_deg))

    def send_velocity_world_setpoint(self, vx: float, vy: float, vz: float, yaw_rate_deg: float = 0.0):
        """World-frame velocity setpoint (m/s) for the firmware's velocity controller.

        Same packet as cflib's commander.send_velocity_world_setpoint, built here because cflib warns (Deprecation-
        Warning) on every call when the firmware only has the legacy type: protocol <= 8 (CrazySim reports 7) takes
        type 1 with the yaw rate negated, newer firmware type 8.
        """
        legacy = self.cf.platform.get_protocol_version() <= 8
        pk = CRTPPacket()
        pk.port = CRTPPort.COMMANDER_GENERIC
        pk.channel = 0
        pk.data = struct.pack('<Bffff', 1 if legacy else 8, float(vx), float(vy), float(vz),
                              -float(yaw_rate_deg) if legacy else float(yaw_rate_deg))
        self.cf.send_packet(pk)

    def send_hover_setpoint(self, z: float):
        self.cf.commander.send_hover_setpoint(0.0, 0.0, 0.0, float(z))

    def publish_pose(self):
        if self.pose_publisher is None:
            return
        state = self.get_state()
        if state is not None:
            self.pose_publisher.publish(drone_id=self.name, drone=state)

    def _on_connected(self, link_uri):
        logger.info('[%s] Connected to %s', self.name, link_uri)
        self.connected = True

    def _on_disconnected(self, link_uri, msg=None):
        logger.info('[%s] Disconnected from %s%s', self.name, link_uri,
                    f' ({msg})' if msg else '')
        self.connected = False
        self.armed = False

    def _setup_params(self):
        # Set the stabilizer mode to rate mode for roll and pitch
        self.cf.param.set_value(STAB_MODE_ROLL_PARAM, STAB_MODE_RATE)
        self.cf.param.set_value(STAB_MODE_PITCH_PARAM, STAB_MODE_RATE)
        # Set the stabilizer estimator to Kalman filter
        self.cf.param.set_value(STAB_ESTIMATOR_PARAM, STAB_ESTIMATOR_KALMAN)
        # cppmEmu rate scaling used by send_ctbr (persistent params: set explicitly, never assume the defaults)
        self.cf.param.set_value('cppm.rateRoll', CPPM_RATE_RP_DPS)
        self.cf.param.set_value('cppm.ratePitch', CPPM_RATE_RP_DPS)
        self.cf.param.set_value('cppm.rateYaw', CPPM_RATE_YAW_DPS)

    def _setup_loggers(self):
        # stateEstimate.v{x,y,z} is the EKF velocity in the WORLD frame
        # (kalman.stateP{X,Y,Z} is body-frame; DroneState.lin_vel is world-frame).
        self._start_log(
            'pos_vel',
            ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
             'stateEstimate.vx', 'stateEstimate.vy', 'stateEstimate.vz'),
            ('float', 'float', 'float', 'float', 'float', 'float'),
            self._pos_vel_cb,
        )
        self._start_log(
            'attitude',
            ('stateEstimate.qw', 'stateEstimate.qx',
             'stateEstimate.qy', 'stateEstimate.qz'),
            ('float', 'float', 'float', 'float'),
            self._att_cb,
        )
        # Body rates are an unconditional observation component now, so the
        # gyro log is always required.
        self._start_log(
            'gyro',
            ('gyro.x', 'gyro.y', 'gyro.z'),
            ('float', 'float', 'float'),
            self._gyro_cb,
        )
        # Motor outputs after power distribution (0-65535) and battery voltage, for the flight log only: they show
        # motor saturation in a loss of control. Optional, so a firmware without these variables still flies.
        try:
            self._start_log(
                'motors',
                ('motor.m1', 'motor.m2', 'motor.m3', 'motor.m4', 'pm.vbat'),
                ('uint16_t', 'uint16_t', 'uint16_t', 'uint16_t', 'float'),
                self._motors_cb,
            )
        except KeyError as exc:
            logger.warning('[%s] Motor/battery log not available (%s); flight log columns stay empty.',
                           self.name, exc)
        # The firmware PID controller's rate setpoint and rate PID outputs, for the flight log only: they show what
        # the firmware tracks and where its correction goes in a loss of control. Optional, like the motor log.
        try:
            self._start_log(
                'fw_ctrl',
                ('controller.rollRate', 'controller.pitchRate', 'controller.yawRate',
                 'controller.cmd_roll', 'controller.cmd_pitch', 'controller.cmd_yaw'),
                ('float',) * 6,
                self._fw_ctrl_cb,
            )
        except KeyError as exc:
            logger.warning('[%s] Controller log not available (%s); flight log columns stay empty.',
                           self.name, exc)

    def _start_log(self, name, variables, types, callback):
        log_config = LogConfig(name=name, period_in_ms=self.log_period_ms)
        for var, type in zip(variables, types):
            log_config.add_variable(var, type)
        log_config.data_received_cb.add_callback(callback)
        self.cf.log.add_config(log_config)
        log_config.start()
        return log_config

    def _pos_vel_cb(self, timestamp, data, logconf_name):
        self.state.update_pos_vel(
            data['stateEstimate.x'],
            data['stateEstimate.y'],
            data['stateEstimate.z'],
            data['stateEstimate.vx'],
            data['stateEstimate.vy'],
            data['stateEstimate.vz'],
        )

    def _att_cb(self, timestamp, data, logconf_name):
        self.state.update_quat(
            data['stateEstimate.qw'],
            data['stateEstimate.qx'],
            data['stateEstimate.qy'],
            data['stateEstimate.qz'],
        )

    def _gyro_cb(self, timestamp, data, logconf_name):
        self.state.update_gyro_deg(
            data['gyro.x'],
            data['gyro.y'],
            data['gyro.z'],
        )

    def _motors_cb(self, timestamp, data, logconf_name):
        self.state.update_motors(
            data['motor.m1'], data['motor.m2'], data['motor.m3'], data['motor.m4'], data['pm.vbat'])

    def _fw_ctrl_cb(self, timestamp, data, logconf_name):
        self.state.update_fw_ctrl(
            data['controller.rollRate'], data['controller.pitchRate'], data['controller.yawRate'],
            data['controller.cmd_roll'], data['controller.cmd_pitch'], data['controller.cmd_yaw'])

    def _reset_estimator_to_mocap(self) -> Optional[float]:
        """Restart the Kalman filter at the latest mocap pose, heading included; returns that heading (rad).

        Only the position is streamed to the estimator (MocapReceiver), so without this its heading starts at 0, i.e.
        wherever the drone faced at power-on, and the policy flies in a rotated frame. None without a mocap frame.
        """
        pose = self.mocap_pose
        if pose is None:
            logger.warning('[%s] No mocap pose: estimator heading not set from mocap.', self.name)
            return None
        (x, y, z), yaw = pose.position, yaw_from_quat_xyzw(pose.quat_xyzw)
        for name, value in (('initialX', x), ('initialY', y), ('initialZ', z), ('initialYaw', yaw)):
            self.cf.param.set_value(f'kalman.{name}', float(value))
        self.cf.param.set_value('kalman.resetEstimation', 1)
        time.sleep(0.1)
        self.cf.param.set_value('kalman.resetEstimation', 0)
        logger.info('[%s] Estimator reset at the mocap pose (%.2f, %.2f, %.2f) m, heading %.1f deg.',
                    self.name, x, y, z, np.degrees(yaw))
        return yaw

    def _heading_error_deg(self, mocap_yaw: Optional[float]) -> Optional[float]:
        """|estimator heading - mocap heading| (deg) after the reset; None if either is missing."""
        state = self.get_state()
        if mocap_yaw is None or state is None:
            return None
        w, x, y, z = state.quat_wxyz
        err = np.degrees(abs(np.angle(np.exp(1j * (yaw_from_quat_xyzw((x, y, z, w)) - mocap_yaw)))))
        logger.info('[%s] Estimator heading is %.1f deg off the mocap heading.', self.name, err)
        return float(err)

    def _is_estimator_converged(self, threshold=0.001, timeout=10.0) -> bool:
        """Wait for the Kalman filter to converge on a position estimate."""
        log_conf = LogConfig(name='Kalman Variance', period_in_ms=100)
        log_conf.add_variable('kalman.varPX', 'float')
        log_conf.add_variable('kalman.varPY', 'float')
        log_conf.add_variable('kalman.varPZ', 'float')
        var_hist = {'x': [1000]*10, 'y': [1000]*10, 'z': [1000]*10}
        deadline = time.time() + timeout
        with SyncLogger(self.cf, log_conf) as sync_logger:
            for _, data, _ in sync_logger:
                px = data['kalman.varPX']
                py = data['kalman.varPY']
                pz = data['kalman.varPZ']

                for k, v in zip('xyz', (px, py, pz)):
                    var_hist[k] = var_hist[k][1:] + [v]

                # Log latest Kalman variances (verbose level - noisy).
                logger.debug(
                    '[%s] Kalman var: px=%.6f py=%.6f pz=%.6f',
                    self.name, px, py, pz,
                )

                if all(max(h) - min(h) < threshold for h in var_hist.values()):
                    return True
                if time.time() > deadline:
                    return False
            return False


class ScriptedDrone(Drone):
    """A dummy drone that implements the Drone ABC without any cflib dependency.

    Used when ``evader_source == "scripted"`` so the controller can treat the
    evader as a virtual proxy whose state is fully driven by simulated motion
    (hover, random-walk, or pre-recorded trajectory) rather than a real radio
    link to hardware.
    """

    def __init__(self, drone_config: ic.DroneConfig, pose_publisher=None) -> None:
        self.name = drone_config.name
        self.drone_config = drone_config
        self.control_dt = drone_config.control_dt
        self.connected = True  # "always connected" – no real link
        self.armed = False
        self.pose_publisher = pose_publisher

        if self.pose_publisher is not None:
            self.pose_publisher.register(drone_id=self.name)

        # Internal simulated state (starts at origin, identity quat).
        self._state_buffer = StateBuffer()

    # -- connection lifecycle ------------------------------------------------

    def connect(self) -> None:
        """No-op – scripted drone is always "connected"."""
        self.connected = True
        logger.info('[%s] Scripted drone ready (no real link)', self.name)

    def setup(self) -> None:
        """No-op – nothing to configure on a virtual drone."""
        pass

    def disconnect(self) -> None:
        """Clean-up; simply mark as disconnected."""
        self.connected = False
        self.armed = False
        logger.info('[%s] Scripted drone stopped', self.name)

    # -- arming --------------------------------------------------------------

    def arm(self) -> dict:
        self.armed = True
        logger.info('[%s] Armed (scripted)', self.name)
        return {'mocap_aligned': True, 'estimator_converged': True}

    def disarm(self) -> None:
        self.armed = False
        logger.info('[%s] Disarmed (scripted)', self.name)

    # -- high-level commands -------------------------------------------------

    def takeoff(self, height, duration: float = 3.0) -> None:
        """Pre-fill the state buffer so ``get_state()`` returns something valid."""
        logger.info('[%s] Scripted takeoff to %.2f m (no real flight)', self.name, height)
        # Seed an initial position at (0, 0, height) so the rest of the
        # pipeline sees a plausible starting state.
        self._state_buffer.update_pos_vel(0.0, 0.0, height, 0.0, 0.0, 0.0)
        self._state_buffer.update_quat(1.0, 0.0, 0.0, 0.0)
        self._state_buffer.update_gyro_deg(0.0, 0.0, 0.0)

    def takeoff_async(self, height, duration: float = 3.0) -> bool:
        self.takeoff(height, duration)
        return False  # nothing to wait for

    def land(self, duration: float = 3.0) -> None:
        logger.info('[%s] Scripted landing (no-op)', self.name)

    def go_to_async(self, x, y, z, yaw_rad, duration) -> bool:
        return False

    def land_async(self, duration: float = 3.0) -> bool:
        logger.info('[%s] Scripted landing (no-op)', self.name)
        return False

    def emergency_stop(self) -> None:
        logger.info('[%s] Scripted emergency stop (no-op)', self.name)

    # -- state ---------------------------------------------------------------

    def get_state(self) -> Optional[ic.DroneState]:
        return self._state_buffer.snapshot()

    # -- low-level commands (no-ops – scripted evader doesn't fly) -----------

    def set_param(self, group, name, value) -> None:
        pass

    def send_mocap_pose(self, pose: ic.MocapPose) -> None:
        """Update internal state from mocap so get_state() reflects reality."""
        px, py, pz = pose.position
        qw, qx, qy, qz = pose.quat_wxyz  # use the wxyz property directly
        self._state_buffer.update_pos_vel(px, py, pz, 0.0, 0.0, 0.0)
        self._state_buffer.update_quat(qw, qx, qy, qz)

    def send_mocap_pos(self, position: tuple[float, float, float]) -> None:
        """Update internal state from mocap position only."""
        px, py, pz = position
        self._state_buffer.update_pos_vel(px, py, pz, 0.0, 0.0, 0.0)

    def send_ctbr(self, command: ic.CTBRCommand) -> None:
        """No-op – scripted drone doesn't accept control commands."""
        pass

    def send_position_setpoint(self, x: float, y: float, z: float,
                               yaw_deg: float = 0.0) -> None:
        """Update internal state to reflect the commanded position."""
        self._state_buffer.update_pos_vel(
            x, y, z, 0.0, 0.0, 0.0
        )

    def send_hover_setpoint(self, z: float) -> None:
        """Update internal state z to reflect the commanded hover altitude."""
        current = self._state_buffer._pos.copy() if self._state_buffer._pos_stamp > 0 else np.zeros(3)
        current[2] = z
        self._state_buffer.update_pos_vel(
            current[0], current[1], current[2], 0.0, 0.0, 0.0
        )

    def publish_pose(self) -> None:
        if self.pose_publisher is None:
            return
        state = self.get_state()
        if state is not None:
            self.pose_publisher.publish(drone_id=self.name, drone=state)
