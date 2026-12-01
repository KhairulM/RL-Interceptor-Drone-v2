# Flight session 2026-11-27: findings

Generated from `scripts/deploy/logs/flights/2026-11-27_*` with
`python scripts/deploy/analyze_flights.py scripts/deploy/logs/flights --date 2026-11-27 --out scripts/deploy/logs/analysis/2026-11-27`.
Per-flight numbers: `summary.csv`. Per-flight plots: `<flight>.png`. No operator annotations for this session.

Pursuer in every flight: F23 RLS seed 100, stage 24 (`artifacts/thesis_F23_rls_s100/pursuer`; v3 rules, 2.2 m ceiling,
pursuer confined). Same pursuer airframe as 2026-11-26 (`radio://0/80/2M/E7E7E7E701`). Capture radius 0.125 m (was
0.11 m on 11-26). Command low-pass tau 0.03 s. Thrust limit unchanged (`max_thrust_ratio` 1.0, 65535 PWM).

## Flights

| time | condition | outcome | logged s | min distance (m) |
|---|---|---|---|---|
| 15:42:42 | O25: F23 evader final | **capture** | 1.83 | 0.144 (log) |
| 15:51:59 | O23: F23 evader stage 23 | pursuer crash, close range (tilt 60 deg) | 1.83 | 0.212 |
| 15:53:51 | A: F8b evader | pursuer crash, opening (tilt 71 deg) | 0.37 | 1.956 |
| 15:55:47 | A | evader about to leave the geofence | 1.31 | 1.399 |
| 16:00:21 | A | pursuer crash, opening (tilt 62 deg) | 0.69 | 1.566 |
| 16:01:37 | A | pursuer about to leave the geofence (climbing, z 2.03 m) | 1.19 | 0.663 |
| 16:02:52 | P: scripted APF | **capture** | 1.55 | 0.155 (log) |
| 16:04:42 | O25 | pursuer crash, opening (tilt 72 deg) | 0.49 | 1.955 |
| 16:17:37 | O25 | pursuer crash, opening (tilt 60 deg, 746 deg/s) | 0.75 | 1.894 |
| 16:20:12 | O23 | pursuer crash, opening (tilt 70 deg, 744 deg/s) | 0.77 | 1.804 |
| 16:23:04 | O23 | pursuer about to leave the geofence (climbing, z 2.08 m) | 1.27 | 0.922 |
| 16:31:32 | O25 | pursuer crash, opening (tilt 61 deg) | 0.77 | 1.909 |
| 16:34:28 | O25 | pursuer crash, close range (tilt 64 deg) | 1.85 | **0.136** |
| 16:37:43 | O25 | pursuer crash, close range (body rate 999 deg/s) | 3.61 | 0.342 |
| 16:42:43 | O25 | pursuer crash, opening (tilt 67 deg) | 0.73 | 1.741 |
| 16:46:04 | O25 | **capture** | 1.99 | 0.135 (log) |
| 16:48:06 | O25 | pursuer crash, opening (tilt 64 deg) | 0.33 | 2.194 |
| 16:49:23 | O25 | no ticks logged: evader below minimum altitude at start (skipped by the script) | 0 | - |
| 16:50:16 | O25 | pursuer crash, opening (tilt 64 deg) | 0.29 | 2.216 |
| 16:52:17 | S2: F10 -> F23 evader @2 s | pursuer crash, close range (tilt 62 deg), 0.24 s after the switch | 2.25 | 0.257 |

("min distance (log)" for captures: the controller's capture check fired at <= 0.125 m on a sample not in the log.)

Totals over the 19 flights with data:
- Captures: 3. Two against the F23 final evader (O25, 2 of 10), one against the scripted APF evader.
- Pursuer crashes: 13. **9 in the opening 0.3-0.8 s**, before the distance had changed (still 1.6-2.2 m); 4 at close
  range (0.14-0.34 m from the evader).
- Geofence holds: pursuer 2 (both climbing toward the ceiling), evader 1.
- No mocap-stale stops (11-26 had 6). The pursuer stayed at or below 2.26 m, so the 2.2 m ceiling did its job.
- Per condition: O25 2/10 captures; O23 0/3; A (F8b) 0/4; P (APF) 1/1; S2 0/1 (only one switch flight, which
  crashed 0.24 s after the switch).
- Control loop at 50 Hz throughout (worst tick 0.033 s).

## Finding 1: the opening crashes are a loss of attitude control, and look like the airframe

Method as in the 11-26 analysis: the deployed policy (same artifact, RLS adapter, 0.03 s command low-pass) re-run
open-loop on the logged states, body rates rebuilt from consecutive attitudes (scratchpad `day27.py` +
`replay_pursuer.py`; approximate).

- **The policy's opening is the same in flights that crash and flights that don't.** Every flight opens with about 0.9
  collective and a pitch-rate command of +57 to +97 deg/s (accelerating toward the evader). The 10 flights that got
  through the opening had the same commands as the 9 that didn't.
- **In the crashes the drone follows the command briefly, then turns against it.** Example 16:04:42: the commanded
  pitch rate is +80 to +87 deg/s; measured pitch rate rises to +95 deg/s by 0.15 s. The roll rate then goes negative
  and the pitch rate reverses to -500 deg/s while the command is still positive and the policy commands a positive roll
  rate to recover. Tilt reaches 60 deg at about 0.45 s. Commanded vs measured roll correlates at -0.6 to -0.97 in these
  flights; it is +0.6 to +0.9 in flights that survive.
- **It keeps diverging after the thrust comes down.** The policy cuts the collective to 0.45-0.65 as the drone tilts,
  which leaves the motors plenty of room, and the divergence continues. Motor saturation alone does not explain this.
- **Thrust is not what separates the two days.** On 11-26 the F14 pursuer opened at 0.95-0.97 collective and lost
  control in the opening in 2 of 12 flights. On 11-27 the F23 pursuer opened at about 0.9 and lost control in 9 of 19.
  **This weakens the 11-26 conclusion** that motor saturation was the most likely cause.
- **The crash direction is almost always the same.** 8 of the 9 opening crashes end with roll negative (-35 to -54 deg)
  and pitch negative (-26 to -39 deg). Both 11-26 crashes did the same; 16:50:16 is the only exception (roll +49 deg).
  Different policies and opponents fail toward the same corner. That points to one weak motor, propeller or arm on
  airframe E701. The yaw rate gives no clear signal: during the divergence it mostly follows the yaw command, and
  sits 24-49 deg/s above it in 5 of the 8 roll-negative crashes.
  - If the arena x axis is the drone's front at take-off (logged yaw is within 17 deg of 0 at hand-over), this is the
    rear-left corner (M3 on a Crazyflie 2.x). This mapping is inferred from the log conventions, not checked on the
    drone.
- **The crashes became more frequent over the session.** 2 of the first 7 flights (15:42-16:02) crashed in the
  opening; 7 of the last 12 (16:04-16:52) did, consistent with worsening hardware (crash damage, battery).

**How to separate airframe from policy (recommended before more policy flights):**
1. Swap the propellers on E701, check the motor mounts and arms, and run the Crazyflie propeller/motor health test.
2. Fly the same pursuer policy on the other airframe (E702), or swap the two drones' roles. If the opening crashes move
   with the airframe, it is hardware.
3. Log `motor.m1`-`m4`, the gyro and the rate setpoints on board, plus battery voltage. The flight CSV has none of these.

## Finding 2: the close-range crashes come from aggressive manoeuvres near the evader

The 4 crashes at 0.14-0.34 m happened during the final approach, at rates of 300-560 deg/s:
- 15:51:59: the drone tracked its commands (rate errors under 30 deg/s). The policy itself banked to 55 deg while
  0.23 m from the evader, and the 60 deg tilt stop ended the flight.
- 16:34:28 and 16:52:17: the pursuer passed directly under the evader (horizontal offset 0.06 m; it went from 0.3 m
  above to 0.1-0.3 m below). Measured rates overshot the commands by 2-8x (for example 565 deg/s measured against 67
  deg/s commanded). The likely cause is the evader's downwash, which the simulator does not model. 16:34 came within
  0.136 m of capture.
- 16:37:43: the body-rate stop (999 deg/s) fired 0.37 m from the evader while the pursuer pulled a 150 deg/s roll.

The 60 deg tilt stop is a deploy safety limit; training does not have one. A policy that banks past 60 deg near
capture will be stopped by it.

## Other notes

- The 0.125 m capture radius (0.11 m on 11-26) sits between the thesis's 0.10 and 0.15 m.
- 16:49:23 has a header and no data rows (evader below minimum altitude at start). `analyze_flights.py` now skips
  empty logs instead of failing.
