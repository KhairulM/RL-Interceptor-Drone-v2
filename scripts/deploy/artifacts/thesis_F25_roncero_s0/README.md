# F25 seed 0 policy exports (exported 2026-12-01)

Deterministic actors from the completed F25 seed-0 self-play campaign (`thesis-F25-roncero-z22-15s-s0`):

| Directory | Source checkpoint | Observation |
|---|---|---|
| `pursuer/` | `pursuer_stage24.pt` (final pursuer) | 28 values, plain (no estimator / RLS) |
| `evader/` | `evader_stage25.pt` (final evader) | 28 values |
| `evader_stage23/` | `evader_stage23.pt` (second-to-last evader) | 28 values |

Training: Hedge self-play on both roles, 26 stages x 50M frames, Roncero et al. 2026 reward and endings
(`reward_mode=roncero`, F8b's settings), GAE truncation fix, arena 4 x 4 m, z 0.1-2.2 m, 750 control steps (15 s at
50 Hz), capture radius 0.10 m, no domain randomisation, perfect state. Same as `thesis_F8b_roncero_s0` apart from the
ceiling (3.0 -> 2.2 m) and horizon (30 -> 15 s).

Export: `export_noisaac.py` (this folder), using the F14 no-Isaac actor builder (checkpoints loaded strictly; traced and
reloaded actors match the extracted ones, max difference 0 on 512 random observations). `metadata.json` is
`thesis_F8b_roncero_s0`'s with `arena_z_max` 2.2 and `max_episode_length` 750; the observation layout is identical to
the plain F27 evader artifact (artifact version 1, which the deploy code loads unchanged).

Run: set `policy.artifact_dir: artifacts/thesis_F25_roncero_s0/pursuer` in `config_pursuit_evasion.yaml` and
`opponent.artifact_dir` (with `opponent.mode: policy`) to `.../evader` or `.../evader_stage23`.

Simulation results: F25 is training only; no thesis evaluation is registered. In-campaign win matrix
(`experiments/thesis/winrate_vs_roncero/`): mean diagonal pursuer win rate 0.21 (Roncero's definition), i.e. each
evader generation usually beats the pursuer it trained against.

Caveats for flight tests: Roncero's regularisation is light (k_br 0.001, k_sm 0.002), so commands may be aggressive
(start with `flight.command_rate_lpf_tau` 0.02-0.05); not validated in real flight.
