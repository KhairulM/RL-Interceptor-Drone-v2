"""Exact per-transition reward distributions and completed-episode accounting."""

import json
import os

import torch

COMPONENTS = (
    "approach", "precision", "distance", "survival", "boundary",
    "body_rate", "action_smoothness", "cmd_rate", "terminal",
)
ENDINGS = ("capture", "own_crash", "opponent_crash", "own_oob", "opponent_oob", "timeout")


def _distribution(values):
    q = torch.quantile(values, torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99]))
    active = values[values != 0]
    return {
        "min": values.min().item(), "max": values.max().item(),
        "mean": values.double().mean().item(), "mean_abs": values.double().abs().mean().item(),
        "std": values.double().std(unbiased=False).item(),
        **dict(zip(("p01", "p05", "p50", "p95", "p99"), q.tolist())),
        "positive_fraction": (values > 0).float().mean().item(),
        "negative_fraction": (values < 0).float().mean().item(),
        "nonzero_count": active.numel(),
        "nonzero_mean": active.double().mean().item() if active.numel() else None,
    }


class RewardDiagnostics:
    def __init__(self, context):
        self.context = context
        self.steps = []
        self.episodes = []
        self.episode_sums = None
        self.episode_lengths = None

    @torch.no_grad()
    def record(self, raw, weighted, reward, done, endings):
        if tuple(raw) != COMPONENTS or tuple(weighted) != COMPONENTS:
            raise ValueError("Reward diagnostic component names/order do not match")
        raw = torch.cat([raw[k].reshape(-1, 1) for k in COMPONENTS], dim=1)
        weighted = torch.cat([weighted[k].reshape(-1, 1) for k in COMPONENTS], dim=1)
        reward = reward.reshape(-1, 1)
        error = (weighted.sum(dim=1, keepdim=True) - reward).abs()
        relative_error = error / (1e-5 + 1e-5 * reward.abs())
        self.steps.append(torch.cat([raw, weighted, reward, relative_error], dim=1).cpu())

        if self.episode_sums is None:
            self.episode_sums = torch.zeros_like(weighted)
            self.episode_lengths = torch.zeros_like(reward)
        self.episode_sums += weighted
        self.episode_lengths += 1
        finished = done.reshape(-1).bool()
        if finished.any():
            ending_flags = torch.cat([endings[k].reshape(-1, 1) for k in ENDINGS], dim=1)[finished]
            if not ending_flags.any(dim=1).all():
                raise ValueError("Completed diagnostic episode has no ending")
            # Capture takes precedence; otherwise use the first failure, then timeout.
            category = ending_flags.int().argmax(dim=1, keepdim=True)
            self.episodes.append(torch.cat([
                self.episode_sums[finished], self.episode_lengths[finished], category,
            ], dim=1).cpu())
            self.episode_sums[finished] = 0
            self.episode_lengths[finished] = 0

    def summary(self):
        if not self.steps:
            raise ValueError("Reward diagnostics recorded no transitions")
        data = torch.cat(self.steps)
        if not torch.isfinite(data).all():
            raise ValueError("Non-finite per-transition reward diagnostic values")
        if data[:, -1].max() > 1:
            raise ValueError("Weighted reward components do not reconstruct the actual reward")
        n = len(COMPONENTS)
        windows = {"all": data, "early_quarter": data[:max(1, len(data) // 4)],
                   "late_quarter": data[-max(1, len(data) // 4):]}
        result = {"context": self.context, "transitions": len(data), "windows": {},
                  "max_reconstruction_tolerance_ratio": data[:, -1].max().item()}
        for name, window in windows.items():
            raw = {k: _distribution(window[:, i]) for i, k in enumerate(COMPONENTS)}
            weighted = {k: _distribution(window[:, n + i]) for i, k in enumerate(COMPONENTS)}
            total_abs = sum(v["mean_abs"] for v in weighted.values())
            for v in weighted.values():
                v["absolute_contribution_share"] = v["mean_abs"] / total_abs if total_abs else None
            result["windows"][name] = {"transitions": len(window), "raw": raw, "weighted": weighted,
                                      "total_reward": _distribution(window[:, 2 * n])}
        episodes = torch.cat(self.episodes) if self.episodes else torch.empty(0, n + 2)
        if not torch.isfinite(episodes).all():
            raise ValueError("Non-finite completed-episode reward diagnostics")
        result["completed_episodes"] = len(episodes)
        result["unfinished_episodes"] = int((self.episode_lengths > 0).sum())
        result["endings"] = {}
        for i, name in enumerate(ENDINGS):
            rows = episodes[episodes[:, -1] == i]
            result["endings"][name] = {
                "episodes": len(rows),
                "mean_steps": rows[:, n].mean().item() if len(rows) else None,
                "mean_return": rows[:, :n].sum(dim=1).mean().item() if len(rows) else None,
                "mean_component_returns": dict(zip(COMPONENTS, rows[:, :n].mean(dim=0).tolist()))
                if len(rows) else None,
            }
        return result

    def write(self, path):
        result = self.summary()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
