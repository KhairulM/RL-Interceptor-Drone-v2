"""Resumable driver for the thesis experiments (see experiments/thesis/RESEARCH_PLAN.md).

    .venv/bin/python scripts/experiments/thesis/run.py --exp F33

Runs Isaac jobs sequentially; finished jobs (existing output JSON / checkpoint) are skipped.
"""

import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "exps"))

# Active experiments only. Earlier drivers (X0-F32) are in exps/archive/ and do not run against the current code
# (their rules were removed on 2026-12-02; restore point: git commit 7890f41).
EXPERIMENTS = {
    "D4": "d4_hedge_uniform_floor:run_d4",
    "D4u09": "d4_uniform_thrust09:run_d4_uniform_thrust09",
    "F33": "f33_plain_v7:run_f33",
    "F34": "f34_estimator_v7:run_f34",
    "F35": "f35_f36_estimator_sp:run_f35",
    "F36": "f35_f36_estimator_sp:run_f36",
    "F37": "f37_final_eval:run_f37",
    "F37apf": "f37_apf_eval:run_f37_apf",
    "F37uni": "f37_uniform_eval:run_f37_uniform",
    "F37xu": "f37_cross_uniform:run_f37_cross_uniform",
    "F37uvb": "f37_uniform_banks:run_f37_uniform_banks",
    "D5": "d5_uniform_v1_b2:run_d5",
    "D6": "d6_uniform_gru_rls:run_d6",
    "F38": "f38_gru_estimator:run_f38",
    "F38b": "f38_gru_estimator:run_f38b",
    "F39": "f39_gru_sp:run_f39",
    "F40": "f40_readout_rules:run_f40",
    "F40ext": "f40_readout_rules:run_f40_ext",
    "F41": "f41_open_epn:run_f41",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="tiny frame budgets / few opponents")
    args = ap.parse_args()
    from common import log_progress
    log_progress(f"=== start {args.exp} ({' '.join(sys.argv[1:])})")
    mod, _, fn = EXPERIMENTS[args.exp].partition(":")
    getattr(importlib.import_module(mod), fn or "run")(args)
    log_progress(f"=== done {args.exp}")


if __name__ == "__main__":
    main()
