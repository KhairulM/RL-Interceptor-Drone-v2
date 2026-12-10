# F25 seed 100 policy exports (exported 2026-12-09)

Deterministic actors from the completed F25 seed-100 self-play campaign (`thesis-F25-roncero-z22-15s-s100`), the AMSPBH baseline (Sanchez Roncero et al. 2026 rules):

| Directory | Source checkpoint | Observation |
|---|---|---|
| `pursuer/` | `pursuer_stage24.pt` (final pursuer) | 28 values, plain (no estimator / RLS) |
| `evader/` | `evader_stage25.pt` (final evader) | 28 values |
| `evader_stage23/` | `evader_stage23.pt` (second-to-last evader; the stage used in the generalisation pools; added 2026-12-10) | 28 values |

Why seed 100: it is the F25 pursuer seed with the highest neutralisation rate in the generalisation test
(stage-23 pools, [FINAL_RESULTS § B.3](../../../../experiments/thesis/FINAL_RESULTS.md)): final set 0.622, cross bank
0.455, common bank 0.496, vs 0.484 / 0.335 / 0.348 for seed 0 (`thesis_F25_roncero_s0`).

Training: Hedge self-play on both roles (γ 0.7, η 2), 26 stages x 50M frames, Roncero et al. 2026 reward and endings
(`reward_mode=roncero`, smoothness term working), GAE truncation fix, arena 4 x 4 m, z 0.1-2.2 m, 750 control steps
(15 s at 50 Hz), capture radius 0.10 m, Crazyflie model, `pidrate` CTBR, perfect state, domain randomisation of both drones at every reset (thesis ranges, not Roncero's: mass ±5 %, thrust-to-weight ±15 %, inertia ±10 %, motor time constants 0.08-0.17 s).

Export: `export_noisaac.py` (this folder; the seed-0 exporter with the campaign changed), using the F14 no-Isaac actor
builder. Checkpoints are loaded strictly; traced and saved actors match the extracted ones (max difference 0 on 512
random observations). `metadata.json` is `thesis_F8b_roncero_s0`'s with `arena_z_max` 2.2 and `max_episode_length`
750 (artifact version 1). The seed-0 export (`thesis_F25_roncero_s0`) was removed on 2026-12-09; it is in git history.

Run: set `policy.artifact_dir: artifacts/thesis_F25_roncero_s100/pursuer` in `config_pursuit_evasion.yaml`, or
`opponent.artifact_dir: artifacts/thesis_F25_roncero_s100/evader` or `.../evader_stage23` (with `opponent.mode: policy`).

Caveats for flight tests: Roncero's regularisation is light (k_br 0.001, k_sm 0.002), so commands may be aggressive
(start with `flight.command_rate_lpf_tau` 0.02-0.05); not validated in real flight.
