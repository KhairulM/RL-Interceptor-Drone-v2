# D5: uniform sampling for V1 and Plain

Completed 2026-12-12. All six 26-stage campaigns and the full F37 protocol (69 jobs per arm, 138 total) finished. The arms use uniform opponent sampling on both roles (`hedge_gamma = 1.0`); baselines are V1 and B2 with Hedge γ = 0.7. Three seeds per arm.

## Registered result

The preregistered common-bank test has different outcomes by pursuer:

| Contrast | Mean Δ J | Per-seed Δ (0 / 100 / 200) | Paired 95% bootstrap CI | Prediction |
|---|---:|---|---|---|
| V1 uniform − V1 | +0.039 | +0.040 / +0.057 / +0.018 | [+0.018, +0.057] | Held |
| B2 uniform − B2 | +0.012 | −0.071 / +0.125 / −0.017 | [−0.071, +0.125] | Not held |

Across the other F37 measures, V1 uniform also raises post-switch J by +0.050 and cross-bank J by +0.024 on all three seeds, and reduces failure-penalized time by 1.04 s on all seeds. Exploitability changes are mixed. Plain has no consistent common-bank, switch, or exploitability gain.

The common-bank outcome shifts include more captures and fewer timeouts, but also more pursuer exits. With only three seeds, bootstrap intervals are descriptive and coarse; this does not establish a general benefit of uniform sampling across pursuer designs.

Full tables, outcome rates, and interpretation: [RESULTS § D5](../RESULTS.md#d5-uniform-v1-b2). Per-seed analysis data: [results.json](./results.json).
