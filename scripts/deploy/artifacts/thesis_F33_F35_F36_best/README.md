# F33/F35/F36 best-seed policy exports

Exports the best seed from each V7 campaign, selected by mean neutralisation
rate (J) against F37's common final-evader set (24 matchups per seed):

| Campaign | Seed | Final-set J | Pursuer input |
|---|---:|---:|---|
| F33 plain | 200 | 0.621 | 28 values, no estimator |
| F35 estimator, fixed readout | 0 | 0.632 | 31 values, F34 MLP estimator |
| F36 estimator, RLS | 200 | 0.693 | 31 values, F34 MLP estimator + RLS |

Each campaign folder contains deterministic TorchScript actors and deployment
metadata for:

| Directory | Source checkpoint |
|---|---|
| `F33_plain_s200/pursuer/` | F33 seed 200, `pursuer_stage24.pt` |
| `F33_plain_s200/evader/` | F33 seed 200, `evader_stage25.pt` |
| `F33_plain_s200/evader_stage23/` | F33 seed 200, `evader_stage23.pt` |
| `F35_est_fixed_s0/pursuer/` | F35 seed 0, `pursuer_stage24.pt` |
| `F35_est_fixed_s0/evader/` | F35 seed 0, `evader_stage25.pt` |
| `F35_est_fixed_s0/evader_stage23/` | F35 seed 0, `evader_stage23.pt` |
| `F36_est_rls_s200/pursuer/` | F36 seed 200, `pursuer_stage24.pt` |
| `F36_est_rls_s200/evader/` | F36 seed 200, `evader_stage25.pt` |
| `F36_est_rls_s200/evader_stage23/` | F36 seed 200, `evader_stage23.pt` |

The two estimator pursuer folders also include `adapter_basis.pt` from F34.
F35's adapter is frozen; F36's adapter updates online with RLS. The metadata
records the V7 arena (4 x 4 m, altitude 0.1-2.2 m), 0.10 m capture radius,
and 750-step training episode limit.

To reproduce the exports from the repository root:

```bash
.venv/bin/python scripts/deploy/artifacts/thesis_F33_F35_F36_best/export_noisaac.py
```

The exporter refuses to overwrite an existing output. It strictly loads each
checkpoint and checks the traced and saved actors against the eager actor.
These exports have not been validated in real flight.
