# F25 seed 100 policy exports (exported 2026-12-09)

Deterministic actors from the completed F25 seed-100 self-play campaign (`thesis-F25-roncero-z22-15s-s100`), the AMSPBH baseline (Sanchez Roncero et al. 2026 rules):

| Directory | Source checkpoint | Observation |
|---|---|---|
| `pursuer/` | `pursuer_stage24.pt` (final pursuer) | 28 values, plain (no estimator / RLS) |
| `evader/` | `evader_stage25.pt` (final evader) | 28 values |

Why seed 100: it is the F25 pursuer seed with the highest neutralisation rate in the generalisation test
(stage-23 pools, [FINAL_RESULTS § B.3](../../../../experiments/thesis/FINAL_RESULTS.md)): final set 0.622, cross bank
0.455, common bank 0.496, vs 0.484 / 0.335 / 0.348 for seed 0 (`thesis_F25_roncero_s0`).

Training and export: as `thesis_F25_roncero_s0` (same `export_noisaac.py` with the campaign changed; checkpoints
loaded strictly; traced and saved actors match the extracted ones, max difference 0 on 512 random observations;
metadata from F8b with z_max 2.2 and 750 steps, artifact version 1).

Run: set `policy.artifact_dir: artifacts/thesis_F25_roncero_s100/pursuer` in `config_pursuit_evasion.yaml`, or
`opponent.artifact_dir: artifacts/thesis_F25_roncero_s100/evader` (with `opponent.mode: policy`).

Caveats for flight tests: Roncero's regularisation is light (k_br 0.001, k_sm 0.002), so commands may be aggressive
(start with `flight.command_rate_lpf_tau` 0.02-0.05); not validated in real flight.
