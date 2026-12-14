# Uniform-sampled estimator + RLS, seed 300 (thrust ratio 0.9)

- `pursuer/`: stage-24 pursuer from
  `thesis-D4-uniform-t09-est-rls-s300`; 31-value observation, F34 learned
  estimator with live RLS, and `adapter_basis.pt`.
- `evader_stage23/`: stage-23 evader from the same campaign; standard
  28-value observation.

Both `metadata.json` files record `ctbr.max_thrust_ratio: 0.9`, matching the
Crazyflie configuration used for training. The pursuer adapter uses history 10,
horizon 10, forgetting factor 0.999, and delta 0.01.

Re-export from the repository root with:

```bash
.venv/bin/python scripts/deploy/artifacts/thesis_D4_uniform_t09_s300/export_noisaac.py
```

The exporter strictly loads each checkpoint, refuses to overwrite an existing
output, checks the TorchScript trace against eager inference, and validates the
saved actor, metadata, and estimator adapter.
