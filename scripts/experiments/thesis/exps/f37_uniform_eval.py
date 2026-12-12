"""F37 amendment 4 (user, 2026-12-10): V2_uniform, the D4 gamma = 1.0 campaigns (uniform opponent sampling on both
roles, F36's setup otherwise), through the full F37 protocol: switch test, fixed controls, own thesis-rule and
Roncero-rule exploiters, cross bank, final set, and the APF evader (amendment 3).

Outputs `F37_final_eval/{evals,exploiters}/V2_uniform_*`. Analysis: `final_results_figs.py`.
"""

import os

import common
import f37_apf_eval as apf
import f37_final_eval as f37

COND = "V2_uniform"


def jobs(cond=COND):
    camps, p_ov = f37.arm(cond)[:2]
    out = f37.jobs((cond,))
    for seed, camp in zip(f37.SEEDS, camps):
        path = os.path.join(f37.ROOT, "evals", f"{cond}_s{seed}_apf.json")
        out.append(("pool", path, None, (apf.OPP, f37._pursuer_ckpt(camp), seed + 1000, p_ov, None)))
    return out


def run_f37_uniform(args):
    for c in f37.UNIFORM:
        if not os.path.isfile(common.campaign_done(c)):
            raise RuntimeError(f"F37uni needs {c} finished")
    f37.run_jobs(jobs(), "F37uni")
