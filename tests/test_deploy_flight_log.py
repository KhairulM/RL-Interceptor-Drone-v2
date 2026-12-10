"""scripts/deploy/flight_log.py: per-flight CSV + JSON sidecar, closing speed, outcome mapping (no cflib / ROS)."""
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/deploy"))
import flight_log as fl  # noqa: E402


def st(pos, vel, quat_wxyz=(1.0, 0.0, 0.0, 0.0)):
    return SimpleNamespace(pos=pos, lin_vel=vel, quat_wxyz=quat_wxyz)


class FlightLogTest(unittest.TestCase):

    def test_approach_velocity_is_closing_speed(self):
        self.assertAlmostEqual(fl.approach_velocity([0, 0, 1], [2, 0, 0], [1, 0, 1], [0, 0, 0]), 2.0)    # closing
        self.assertAlmostEqual(fl.approach_velocity([0, 0, 1], [0, 0, 0], [1, 0, 1], [1.5, 0, 0]), -1.5)  # opening
        self.assertAlmostEqual(fl.approach_velocity([0, 0, 1], [0, 3, 0], [1, 0, 1], [0, 0, 0]), 0.0)     # sideways

    def test_euler_deg(self):
        import numpy as np
        c, s_ = np.cos(np.radians(15)), np.sin(np.radians(15))
        np.testing.assert_allclose(fl.euler_deg((c, 0, 0, s_)), (0, 0, 30), atol=1e-9)     # yaw 30
        np.testing.assert_allclose(fl.euler_deg((c, s_, 0, 0)), (30, 0, 0), atol=1e-9)     # roll 30
        np.testing.assert_allclose(fl.euler_deg((c, 0, s_, 0)), (0, 30, 0), atol=1e-9)     # pitch 30

    def test_outcome_from_safety(self):
        cases = {"LAND: pursuer: outside the geofence at [2.4, 0, 1]": "pursuer_oob",
                 "HOLD: evader: about to leave the geofence": "evader_oob",
                 "EMERGENCY: pursuer: tilt 64 deg": "pursuer_crash",
                 "HOLD: evader: falling -2.6 m/s at 0.55 m": "evader_crash",
                 "LAND: pursuer: mocap stale inf s": "safety_stop",
                 "HOLD: non-finite policy action": "safety_stop"}
        for reason, outcome in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(fl.outcome_from_safety([reason])[0], outcome)

    def test_labels_and_file_name(self):
        self.assertEqual(fl.artifact_label("artifacts/thesis_F14_rls_s200/evader_stage23"),
                         "thesis_F14_rls_s200-evader_stage23")
        stem = fl.file_stem(0.0, "thesis_F14_rls_s200-pursuer", "a-to-b@1s")
        self.assertRegex(stem, r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d-thesis_F14_rls_s200-pursuer-vs-a-to-b@1s$")
        self.assertNotIn("/", stem)
        self.assertNotIn(":", stem)

    def test_streams_rows_then_fills_outcome_and_writes_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            log = fl.FlightLog(d, "P", "E", 1000.0, {"config": {"a": 1}})
            log.row(1000.5, st([0, 0, 1], [1, 0, 0], (0.7071068, 0, 0, 0.7071068)), st([1, 0, 1], [0, 0, 0]), "E")
            self.assertTrue(os.path.isfile(log.path + ".partial"))        # crash-safe while flying
            log.row(1000.52, st([0.02, 0, 1], [1, 0, 0]), st([1, 0, 1], [0, 0, 0]), "E2")
            path = log.finish("capture", "0.09 m")
            self.assertFalse(os.path.exists(path + ".partial"))
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0].keys()), list(fl.COLUMNS))
            self.assertEqual([r["outcome"] for r in rows], ["capture", "capture"])
            self.assertEqual([r["evader_policy"] for r in rows], ["E", "E2"])
            self.assertAlmostEqual(float(rows[0]["t"]), 0.5)
            self.assertAlmostEqual(float(rows[0]["approach_velocity"]), 1.0)
            self.assertAlmostEqual(float(rows[0]["distance"]), 1.0)
            self.assertAlmostEqual(float(rows[0]["pursuer_yaw"]), 90.0, places=2)
            self.assertAlmostEqual(float(rows[0]["evader_roll"]), 0.0)
            meta = json.load(open(path[:-4] + ".json"))
            self.assertEqual((meta["outcome"], meta["rows"], meta["config"]), ("capture", 2, {"a": 1}))

    def test_logs_commands_gyro_motors_battery_and_firmware_controller(self):
        import numpy as np
        import torch
        cmd = SimpleNamespace(body_rate_deg=torch.tensor([[10.0, -250.0, 5.0]]), thrust_pwm=torch.tensor([[52000.0]]))
        p = SimpleNamespace(pos=[0, 0, 1], lin_vel=[0, 0, 0], quat_wxyz=(1.0, 0, 0, 0),
                            ang_vel=np.radians([1.0, -200.0, 3.0]), motor_pwm=np.array([65535, 60000, 30000, 41000]),
                            vbat=3.912, fw_ctrl=np.array([12.0, 245.5, -30.0, 32767, -32767, 8000]))
        e = st([1, 0, 1], [0, 0, 0])                       # scripted-style opponent: no command, gyro, motors
        with tempfile.TemporaryDirectory() as d:
            log = fl.FlightLog(d, "P", "E", 0.0, {})
            log.row(0.02, p, e, "E", pursuer_command=cmd)
            with open(log.finish("capture"), newline="") as f:
                r = next(csv.DictReader(f))
        self.assertEqual([r[f"pursuer_cmd_{a}_rate"] for a in ("roll", "pitch", "yaw")], ["10.0", "-250.0", "5.0"])
        self.assertEqual(r["pursuer_cmd_thrust_pwm"], "52000")
        self.assertEqual([r[f"pursuer_gyro_{a}"] for a in "xyz"], ["1.0", "-200.0", "3.0"])
        self.assertEqual([r[f"pursuer_m{i}"] for i in range(1, 5)], ["65535", "60000", "30000", "41000"])
        self.assertEqual(r["pursuer_vbat"], "3.912")
        self.assertEqual([r[f"pursuer_fw_rate_{a}"] for a in ("roll", "pitch", "yaw")], ["12.0", "245.5", "-30.0"])
        self.assertEqual([r[f"pursuer_fw_out_{a}"] for a in ("roll", "pitch", "yaw")], ["32767", "-32767", "8000"])
        self.assertTrue(all(r[f"evader_{f}"] == "" for f in fl.DIAGNOSTIC_FIELDS))

    def test_rejects_unknown_outcome(self):
        with tempfile.TemporaryDirectory() as d:
            log = fl.FlightLog(d, "P", "E", 0.0, {})
            with self.assertRaises(AssertionError):
                log.finish("win")


if __name__ == "__main__":
    unittest.main()
