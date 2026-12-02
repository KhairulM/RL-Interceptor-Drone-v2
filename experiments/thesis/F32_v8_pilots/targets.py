"""F32 amendment 1: score the survival sweep (V5 / V6b / V7 / V8a / V8b, seed 0) and F17 (3 seeds, reference) against
targets T1-T5 and the failure signs, on the 6 x 6 in-campaign matrix, generations 4-6, Roncero's win definition.
Upper / lower = mean over all cells above / below the diagonal (F30 compare_f17 measure).

    env -u PYTHONPATH .venv/bin/python experiments/thesis/F32_v8_pilots/targets.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "F30_v6_pilots"))
from compare_f17 import KEYS, matrices  # noqa: E402

ARMS = {
    "V5 (0.5)": ["thesis-F28-v5-surv05-hedge-acc-rls-s0"],
    "V6b (1.0)": ["thesis-F30-v6b-surv10-hedge-acc-rls-s0"],
    "V7 (1.25)": ["thesis-F31-v7-surv125-hedge-acc-rls-s0"],
    "V8a (1.5)": ["thesis-F32-v8a-surv15-hedge-acc-rls-s0"],
    "V8b (2.0)": ["thesis-F32-v8b-surv20-hedge-acc-rls-s0"],
    "F17 (3 seeds, reference)": [f"thesis-F17-roncero-acc-rls-s{s}" for s in (0, 100, 200)],
}
LATE = slice(3, 6)


def score(campaigns):
    m = {k: np.nanmean([matrices(c)[k] for c in campaigns], axis=0) for k in KEYS}
    w = m["win"]
    rows, cols = np.indices(w.shape)
    diag = np.diag(w)[LATE]
    exits = np.diag(m["pursuer_oob"])[LATE]
    upper, upper_e46 = np.nanmean(w[cols > rows]), np.nanmean(w[(cols > rows) & (cols >= 3)])
    lower = np.nanmean(w[rows > cols])
    cap_share = np.diag(m["capture"])[LATE].mean() / diag.mean()
    targets = {"T1_diag_le_0.35": diag.mean() <= 0.35, "T2_upper_le_0.15": upper <= 0.15,
               "T3_lower_ge_0.90": lower >= 0.90, "T4_exit_le_0.15_each": bool((exits <= 0.15).all()),
               "T5_capture_share_ge_0.70": cap_share >= 0.70}
    return {
        "diag_gen4_6": np.round(diag, 3).tolist(), "diag_gen4_6_mean": round(float(diag.mean()), 3),
        "upper": round(float(upper), 3), "upper_evader_gen4_6": round(float(upper_e46), 3), "lower": round(float(lower), 3),
        **{f"diag_gen4_6_{k}": np.round(np.diag(m[k])[LATE], 3).tolist() for k in KEYS[1:]},
        "capture_share": round(float(cap_share), 3),
        "targets": {k: bool(v) for k, v in targets.items()}, "n_targets_met": int(sum(targets.values())),
        "failure_sign": bool(lower < 0.85 or (exits > 0.30).any()),
    }


def main():
    out = {lab: score(cs) for lab, cs in ARMS.items()}
    json.dump(out, open(os.path.join(HERE, "targets.json"), "w"), indent=1)
    for lab, s in out.items():
        print(f"{lab:26s} diag {s['diag_gen4_6_mean']:.3f} upper {s['upper']:.3f} lower {s['lower']:.3f} "
              f"exit {s['diag_gen4_6_pursuer_oob']} share {s['capture_share']:.2f} "
              f"met {s['n_targets_met']}/5 fail {s['failure_sign']}")


if __name__ == "__main__":
    main()
