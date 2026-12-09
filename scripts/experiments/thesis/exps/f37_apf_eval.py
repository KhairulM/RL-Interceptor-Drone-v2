"""F37 addition (user, 2026-12-09): every F37 condition's stage-24 pursuer against Sanchez Roncero et al.'s APF evader
(scripted, `apf_evader` in the PursuitEvasion env), as an extra generalisation test for FINAL_RESULTS.

Same evaluation setup as F37's pool jobs (thesis environment, 0.10 m, RNG seed + 1000, >= 2048 episodes).
Outputs `F37_final_eval/evals/{cond}_s{seed}_apf.json`. Smoke: one 1024-env evaluation of B2 s0 into `apf_smoke/`.
"""

import os

import common
import f37_final_eval as f37

OPP = [common.heuristic("apf_evader")]


def jobs():
    out = []
    for cond, (camps, p_ov, _e_ov, _owner, _plain) in f37.arms().items():
        for seed, camp in zip(f37.SEEDS, camps):
            path = os.path.join(f37.ROOT, "evals", f"{cond}_s{seed}_apf.json")
            out.append(("pool", path, None, (OPP, f37._pursuer_ckpt(camp), seed + 1000, p_ov, None)))
    return out


def run_f37_apf(args):
    if args.smoke:
        camps, p_ov = f37.arm("B2")[:2]
        path = os.path.join(f37.ROOT, "apf_smoke", "B2_s0_apf.json")
        common.evaluate(path, OPP, policy_ckpt=f37._pursuer_ckpt(camps[0]), num_envs=1024, seed=1000,
                        extra=list(p_ov), task_config=common.THESIS_TASK)
        return
    f37.run_jobs(jobs(), "F37apf")
