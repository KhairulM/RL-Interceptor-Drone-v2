"""Post-hoc (user, 2026-12-11): F36's stage-24 pursuers (V2, RLS live) against the stage-23 evaders of the D4
gamma = 1.0 (uniform sampling) campaigns, all seed pairs. The reverse direction (V2_uniform pursuers vs F36 stage-23
evaders) is already in V2_uniform's cross bank. Same evaluation setup as F37's pool jobs.

Outputs `F37_final_eval/evals/V2_s{seed}_xuniform.json`.
"""

import os

import f37_final_eval as f37


def jobs():
    camps, p_ov = f37.arm("V2")[:2]
    pool = [e for c in f37.UNIFORM for e in f37._pols(c, "evader", (23,))]
    if len(pool) != len(f37.UNIFORM):
        raise RuntimeError(f"expected one stage-23 evader per uniform campaign, got {len(pool)}")
    return [("pool", os.path.join(f37.ROOT, "evals", f"V2_s{seed}_xuniform.json"), None,
             (pool, f37._pursuer_ckpt(camp), seed + 1000, p_ov, None)) for seed, camp in zip(f37.SEEDS, camps)]


def run_f37_cross_uniform(args):
    f37.run_jobs(jobs(), "F37xu")
