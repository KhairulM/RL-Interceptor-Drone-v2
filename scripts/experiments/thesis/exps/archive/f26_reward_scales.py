"""F26: four short unchanged-V3 self-play stages with exact reward diagnostics."""

import csv
import json
import os

from common import OUT, SELFPLAY_OUT, log_progress
from f2_final import run_campaign
import f11_v2_sp as f11
import f14_generalization_sp as f14

F26 = os.path.join(OUT, "F26_reward_scales")
CAMPAIGN = "thesis-F26-v3-reward-scales-s0"
STAGES = 4


def summarize():
    stages = []
    evaluations = []
    for stage in range(STAGES):
        role = "pursuer" if stage % 2 == 0 else "evader"
        path = os.path.join(F26, "diagnostics", f"stage{stage}_{role}_train.json")
        with open(path) as stream:
            report = json.load(stream)
        if report["context"]["role"] != role or report["context"]["stage"] != stage:
            raise ValueError(f"F26 report has incorrect role/stage: {path}")
        stages.append(report)
        eval_path = os.path.join(SELFPLAY_OUT, CAMPAIGN, "stages", f"stage{stage}_{role}_eval_out.json")
        with open(eval_path) as stream:
            evaluation = json.load(stream)
        if not evaluation.get("matchups"):
            raise ValueError(f"F26 evaluation has no matchups: {eval_path}")
        evaluations.append({"stage": stage, "role": role, **evaluation})
    summary = {
        "campaign": CAMPAIGN,
        "interpretation": "Short-training diagnostic, not converged-policy evidence or a reward ablation.",
        "stages": stages,
        "evaluations": evaluations,
    }
    with open(os.path.join(F26, "summary.json"), "w") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    fields = ["stage", "role", "window", "transitions", "component"]
    metrics = ["min", "max", "mean", "mean_abs", "std", "p01", "p05", "p50", "p95", "p99",
               "positive_fraction", "negative_fraction", "nonzero_count", "nonzero_mean"]
    fields += [f"{kind}_{key}" for kind in ("raw", "weighted") for key in metrics]
    fields.append("weighted_absolute_contribution_share")
    with open(os.path.join(F26, "components.csv"), "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for report in stages:
            for window, values in report["windows"].items():
                for component in values["raw"]:
                    row = {"stage": report["context"]["stage"], "role": report["context"]["role"],
                           "window": window, "transitions": values["transitions"], "component": component}
                    for kind in ("raw", "weighted"):
                        row.update({f"{kind}_{key}": values[kind][component][key] for key in metrics})
                    row["weighted_absolute_contribution_share"] = (
                        values["weighted"][component]["absolute_contribution_share"])
                    writer.writerow(row)
    return summary


def run_f26(args):
    cfg = dict(f11.cfg(0, STAGES), task="PursuitEvasionV3",
               frames_per_stage=2_000_000, num_envs=1024)
    run_campaign(CAMPAIGN, [
        "algo.gae_cut_at_truncation=true",
        f"reward_diagnostics_dir={os.path.join(F26, 'diagnostics')}",
    ], cfg)
    f14._wait_campaign(CAMPAIGN)
    for stage in range(STAGES):
        role = "pursuer" if stage % 2 == 0 else "evader"
        path = os.path.join(F26, "diagnostics", f"stage{stage}_{role}_train.json")
        if not os.path.isfile(path):
            raise RuntimeError(f"F26 reward diagnostics missing: {path}")
    summarize()
    log_progress("F26 short V3 training and exact per-step reward diagnostics complete")
