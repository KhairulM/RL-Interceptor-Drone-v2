# Best-seed uniform-sampled self-play exports

These deployment artifacts come from the uniform-sampled self-play campaigns in
the thesis final results. Each campaign contributes its stage-24 pursuer and
stage-23 evader. Seeds were selected by the mean neutralisation rate J against
the shared F37 final-evader set, matching the existing best-seed export
convention.

| Arm | Uniform campaign | Seed | Final-set J |
|---|---|---:|---:|
| Estimator with RLS | `thesis-D4-hedge-g10-s100` | 100 | 0.798924 |
| Estimator without RLS | `thesis-D5-uniform-est-fixed-s200` | 200 | 0.734381 |
| Plain | `thesis-D5-uniform-plain-s200` | 200 | 0.609826 |

Each arm folder contains `pursuer/` (stage 24) and `evader_stage23/`.
Estimator pursuers include `adapter_basis.pt`; the RLS arm updates its readout
online, while the fixed-estimator arm freezes it. The evader policy uses the
standard 28-value observation.

To reproduce the exports from the repository root:

```bash
.venv/bin/python scripts/deploy/artifacts/thesis_uniform_best/export_noisaac.py
```

The exporter strictly loads each checkpoint, refuses to overwrite an existing
artifact, checks the actor trace against eager inference, and reloads the
saved TorchScript actor and metadata.
