# F31 seed 0 policy exports (exported 2026-12-02)

Deterministic actors from the completed F31 V7 pilot campaign (`thesis-F31-v7-surv125-hedge-acc-rls-s0`, 12 stages):

| Directory | Source checkpoint | Generation | Observation |
|---|---|---|---|
| `pursuer/` | `pursuer_stage10.pt` (final pursuer) | P6 | 31 values, including the acceleration estimator |
| `evader/` | `evader_stage11.pt` (final evader) | E6 | 28 values |
| `evader_stage9/` | `evader_stage9.pt` (second-to-last evader) | E5 | 28 values |

Training: task `PursuitEvasionV7` = V5 with evader survival reward 1.25 (V4 + survival; no boundary-proximity penalty,
-100 arena exit, truncation endings, no timeout reward), Hedge on both roles, F5 `nf_dvel_H10` estimator + live RLS on
the pursuer, 12 stages x 50M frames, seed 0, arena 4 x 4 m, z 0.1-2.2 m, 750 control steps (15 s at 50 Hz), capture
radius 0.10 m. This is a pilot (6 generations per role), not a full 26-stage campaign.

Export: `export_noisaac.py` (this folder), the F27 export with only the campaign and checkpoints changed (F14 no-Isaac
actor builder, strict checkpoint loading; traced and reloaded actors match the extracted ones, max difference 0 on
512 random observations; the pursuer's adapter is loaded from the exported basis). Metadata and adapter basis are
identical to `thesis_F27_v4_s0` apart from the notes.

Run: set `policy.artifact_dir: artifacts/thesis_F31_v7_s0/pursuer` in `config_pursuit_evasion.yaml` and
`opponent.artifact_dir` (with `opponent.mode: policy`) to `.../evader` or `.../evader_stage9`.

Simulation results (in-campaign deterministic evaluations, `experiments/thesis/F31_v7_pilot/outcomes.json`; not in
RESULTS.md yet):

| Matchup | Capture | Evader crash / exit | Timeout | Pursuer exit / crash | Mean episode |
|---|---|---|---|---|---|
| `pursuer` vs `evader` (P6 vs E6) | 0.42 | 0.04 / 0.09 | 0.25 | 0.16 / 0.04 | 7.9 s |
| `pursuer` vs `evader_stage9` (P6 vs E5) | 0.95 | 0.01 / 0.02 | 0.00 | 0.01 / 0.01 | 2.0 s |

Caveats for flight tests: not validated in real flight; the final pursuer leaves the arena in 16 % of its episodes
against the final evader, so keep the deploy safety geofence on.
