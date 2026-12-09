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
    "F33": "f33_plain_v7:run_f33",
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
