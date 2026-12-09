# MIT License — see repository root.
"""Visualise the pursuer-vs-evader win-rate matrix from a self-play DB.

Reads a run's matchups.json + pool files and builds a pursuer-generation x
evader-generation matrix of the pursuer win rate, RL policies only. The default metric is
Roncero et al.'s definition, `neutralization_rate`: capture, evader crash or evader out of bounds,
over all episodes (timeout and pursuer crash/out of bounds count as evader wins). `--metric win_rate`
gives the older decisive-outcome rate (captures / (captures + pursuer crashes + timeouts)). Scripted
heuristics are excluded. Saves a local PNG heatmap and, with --wandb, logs it to Weights & Biases as (1) an image
panel, (2) a wandb.Table, and (3) a native heatmap custom chart built from that
table so it is interactive in the UI.

Usage:
    python scripts/selfplay/plot_winrate_matrix.py \
        --db scripts/selfplay/outputs/selfplay_v2/db \
        [--wandb] [--project "RL Pursuit Evasion"] [--entity khairul-makirin-team] \
        [--run-name winrate-matrix-v2] [--metric neutralization_rate]

    # several runs (e.g. seeds), averaged cell by cell (pools must have the same ids):
    python scripts/selfplay/plot_winrate_matrix.py \
        --db scripts/selfplay/outputs/thesis-F33-v7-plain-s{0,100,200}/db
"""
import argparse
import json
import os
import re
import warnings
import numpy as np


def _gen_key(pid: str):
    # order: heuristics first (heuristic0,1,2), then s2,s3,... by number
    tag = pid.split(":", 1)[1]
    if tag.startswith("heuristic"):
        return (0, int(tag[len("heuristic"):]))
    if tag.startswith("s"):
        return (1, int(tag[1:]))
    return (2, tag)


def load_matrix(db, metric="neutralization_rate"):
    M = json.load(open(f"{db}/matchups.json"))["matchups"]
    purs = [p["id"] for p in json.load(open(f"{db}/pursuer_pool.json"))["policies"] if p["kind"] == "rl"]
    evad = [p["id"] for p in json.load(open(f"{db}/evader_pool.json"))["policies"] if p["kind"] == "rl"]
    purs = sorted(purs, key=_gen_key)
    evad = sorted(evad, key=_gen_key)
    mat = np.full((len(purs), len(evad)), np.nan)
    eps = np.zeros((len(purs), len(evad)))
    for i, p in enumerate(purs):
        for j, e in enumerate(evad):
            rec = M.get(f"{p}|{e}")
            if rec is not None and rec.get(metric) is not None:
                mat[i, j] = float(rec[metric])
                eps[i, j] = int(rec.get("episodes", 0))
    return purs, evad, mat, eps


def short(label):  # "pursuer:s3" -> "s3", "evader:heuristic2" -> "h2(flee)"
    tag = label.split(":", 1)[1]
    names = {"heuristic0": "h0", "heuristic1": "h1", "heuristic2": "h2"}
    hint = {"pursuer": {"heuristic0": "pp", "heuristic1": "apf"},
            "evader": {"heuristic0": "circ", "heuristic1": "flee", "heuristic2": "weave"}}
    role = label.split(":", 1)[0]
    if tag in names:
        h = hint.get(role, {}).get(tag, "")
        return f"{names[tag]}({h})" if h else names[tag]
    return tag


def load_mean_matrix(dbs, metric="neutralization_rate"):
    """Cell-wise mean over several runs (e.g. seeds) with the same pool layout; episodes are summed."""
    runs = [load_matrix(db, metric) for db in dbs]
    purs, evad = runs[0][0], runs[0][1]
    for db, (p, e, _, _) in zip(dbs, runs):
        if p != purs or e != evad:
            raise SystemExit(f"[plot] {db}: pool ids differ from {dbs[0]}; cannot average")
    mats = np.stack([r[2] for r in runs])
    with warnings.catch_warnings():  # all-NaN cells (never evaluated) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mat = np.nanmean(mats, axis=0)
    return purs, evad, mat, sum(r[3] for r in runs)


def save_png(purs, evad, mat, eps, out_png, metric, n_runs=1, show_cell_values=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.1 * len(evad) + 3, 0.9 * len(purs) + 2))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(evad)))
    ax.set_xticklabels([f'e{i+1}' for i in range(len(evad))], rotation=45, ha="right")
    ax.set_yticks(range(len(purs)))
    ax.set_yticklabels([f'p{i+1}' for i in range(len(purs))])
    ax.set_xlabel("evader generation")
    ax.set_ylabel("pursuer generation")
    mean_of = f", mean of {n_runs} runs" if n_runs > 1 else ""
    ax.set_title(f"Pursuer win rate ({metric}{mean_of})  —  pursuer vs evader")
    for i in range(len(purs)):
        for j in range(len(evad)):
            if not np.isnan(mat[i, j]) and show_cell_values:
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        color="white" if mat[i, j] < 0.6 else "black", fontsize=8)
            elif np.isnan(mat[i, j]):
                ax.text(j, i, "-", ha="center", va="center", color="gray", fontsize=8)
    fig.colorbar(im, ax=ax, label=metric)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, nargs="+",
                    help="one or more run db dirs; several (e.g. seeds) are averaged cell by cell")
    ap.add_argument("--metric", default="neutralization_rate")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-cell-values", action="store_true", help="Hide numeric values inside the PNG heatmap cells.")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--project", default="RL Pursuit Evasion")
    ap.add_argument("--entity", default="khairul-makirin-team")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    purs, evad, mat, eps = load_mean_matrix(args.db, args.metric)
    run_dirs = [os.path.dirname(db.rstrip("/")) for db in args.db]
    if len(run_dirs) == 1:
        run_label = os.path.basename(run_dirs[0])
        default_out = os.path.join(run_dirs[0], "winrate_matrix.png")
    else:  # e.g. thesis-F33-v7-plain-s{0,100,200} -> outputs/thesis-F33-v7-plain_winrate_matrix_mean.png
        prefix = os.path.commonprefix([os.path.basename(d) for d in run_dirs])
        run_label = re.sub(r"[-_]s$", "", prefix).rstrip("-_") or "runs"
        default_out = os.path.join(os.path.dirname(run_dirs[0]), f"{run_label}_winrate_matrix_mean.png")
    out_png = args.out or default_out
    save_png(purs, evad, mat, eps, out_png, args.metric, n_runs=len(args.db),
             show_cell_values=not args.no_cell_values)
    print(f"[plot] saved {out_png}  ({len(purs)}x{len(evad)}, "
          f"{int(np.isfinite(mat).sum())} cells filled)")

    if args.wandb:
        import wandb
        run = wandb.init(project=args.project, entity=args.entity,
                         name=args.run_name or f"winrate-matrix-{run_label}",
                         job_type="analysis")
        # 1) image panel
        wandb.log({f"winrate_matrix/{args.metric}": wandb.Image(out_png)})
        # 2) long-form table (pursuer, evader, value, episodes)
        tbl = wandb.Table(columns=["pursuer", "evader", args.metric, "episodes"])
        for i, p in enumerate(purs):
            for j, e in enumerate(evad):
                if np.isfinite(mat[i, j]):
                    tbl.add_data(short(p), short(e), float(mat[i, j]), int(eps[i, j]))
        wandb.log({"winrate_table": tbl})
        # 3) native interactive heatmap from the table
        try:
            hm = wandb.plot.HeatMap(x_labels=[short(e) for e in evad],
                                    y_labels=[short(p) for p in purs],
                                    matrix_values=np.nan_to_num(mat, nan=0.0).tolist(),
                                    show_text=True)
            wandb.log({"winrate_heatmap": hm})
        except Exception as ex:
            print(f"[plot] wandb.plot.HeatMap unavailable ({ex}); image+table logged.")
        run.finish()
        print("[plot] logged to wandb.")


if __name__ == "__main__":
    main()
