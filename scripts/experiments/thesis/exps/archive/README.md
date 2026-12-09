# Archived thesis drivers (X0-F32)

The drivers and design tests of every thesis experiment up to F32, kept as a record of how each result in
`experiments/thesis/RESULTS.md` was produced. On 2026-12-02 V7 became the only thesis rule and everything else was
removed from the code: the V3-V8 task configs, the thesis-v2 shaping, the boundary, floor and distance penalties,
and the F9 ablation switches (`task.ablation.*`). These files therefore **do not run against the current code**.

To rerun or inspect one exactly, check out the restore point `7890f41` (the last commit with every old rule).
Active drivers live in `../` and are listed in `../../run.py`. The shared helpers they need, such as
`run_campaign` and `estimator_overrides`, are in `../../common.py`.
