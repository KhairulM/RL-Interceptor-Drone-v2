"""Plot D1's test-set position errors from the F41 results.

Run from the repository root:
    python scripts/experiments/thesis/plot_d1_predictors.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "experiments" / "thesis" / "F41_open_epn" / "results.json"
OUTPUT = REPO / "experiments" / "thesis" / "final_results" / "fig_d1_predictor_position_error.png"

HORIZONS = ((1, "o", "#0072B2"), (5, "s", "#E69F00"), (10, "D", "#D55E00"))
ROWS = (
    ("Constant velocity model", "const_vel"),
    ("OPEN EPN (K=5)", "EPN_K5"),
    ("OPEN EPN (K=11)", "EPN_K11"),
    ("Estimator w/o RLS", "NF_fixed"),
    ("Estimator w/ RLS", "NF_RLS"),
)


def main():
    with SOURCE.open(encoding="utf-8") as file:
        results = json.load(file)["test"]

    fig, ax = plt.subplots(figsize=(9, 4.7))
    for row, (_, model) in enumerate(ROWS):
        for horizon, marker, color in HORIZONS:
            if model == "EPN_K5" and horizon == 10:
                continue
            error = results[model][f"pos_{horizon}"]
            if not math.isfinite(error):
                raise ValueError(f"Non-finite position error: {model}, {horizon} steps")
            ax.scatter(error, row, color=color, marker=marker, s=90,
                       edgecolors="white", linewidths=0.8, zorder=3)

    ax.set_yticks(range(len(ROWS)), [name for name, _ in ROWS])
    ax.invert_yaxis()
    ax.set_xlim(left=-0.001)
    ax.set_xlabel("Mean position error (m)  |  lower is better")
    ax.set_title("Evader position prediction error on test set")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    horizon_handles = [Line2D([], [], color=color, marker=marker, linestyle="None",
                              markersize=8, label=f"{horizon}-step")
                       for horizon, marker, color in HORIZONS]
    ax.legend(handles=horizon_handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
