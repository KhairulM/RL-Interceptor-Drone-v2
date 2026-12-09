"""Online opponent adaptation for the pursuer (thesis experiment A1): horizon-H opponent predictor with an online
recursive-least-squares (RLS) last layer, in the spirit of Neural-Fly (O'Connell et al., Sci. Robotics 2022).

Per step each env gets z_t = [rel_pos, rel_vel, own_vel] (world frame, rel = evader - pursuer). The predictor
outputs the evader's relative displacement over the next H steps, y_hat_t = theta phi(h_t), where h_t is the last
``history`` z's. When the true displacement of a past prediction becomes known (H steps later), theta is updated by
RLS with forgetting. Feature kinds (only the features differ; the RLS core is shared):

  nf     learned basis phi (MLP trained offline with per-evader heads; theta starts at the learned mean head)
  gru    learned recurrent basis (GRU over the episode's z_t, hidden state reset each episode; trained offline like nf,
         thesis F38); ``history`` is not used by the features
  esn    random leaky reservoir driven by z_t (echo state network); theta starts at 0
  raw    the normalised history itself (linear RLS on raw inputs); theta starts at 0
  stack  no predictor: outputs the normalised history (frame-stack control)

``target``: "disp" = relative displacement over H (above); "dvel" = change of the evader's own velocity
(rel_vel + own_vel) over H, i.e. H dt x its mean acceleration (thesis A2: learned acceleration estimator);
"vel" = the evader's current velocity itself (frozen nf only; thesis A3d: velocity from noisy positions).

``update`` selects the readout adaptation rule (thesis F40; the features are the same for all rules):

  rls    recursive least squares with forgetting (default; the rule of every experiment before F40)
  kf     Kalman filter on the readout, the discrete form of Neural-Fly's adaptation law without its tracking term
         (O'Connell et al. 2022): time update theta <- theta0 + (1 - kf_lambda)(theta - theta0),
         P <- (1 - kf_lambda)^2 P + kf_q I, then the measurement update with unit noise (RLS with forgetting 1)
  bocpd  Bayesian linear readout (prior theta0, delta I; ALPaCA-style) with Bayesian online changepoint detection
         (MOCA / Adams-MacKay): up to ``n_runs`` run-length hypotheses, hazard ``hazard``, observation noise
         variance ``noise_r`` per output; prediction = posterior-weighted mixture
  bank   multiple-model estimation over the per-evader heads learned with the basis plus the shared head (model key
         ``heads``): weights updated by the Gaussian likelihood (variance ``noise_r``), then fixed-share / IMM mixing
         w <- stay w + (1 - stay) / B; prediction = weighted mixture

``freeze`` disables the RLS update (theta stays at its initial value). The covariance trace is capped at
``p_max_ratio`` x its initial value (bounded-covariance RLS), which prevents 1/lambda wind-up in directions the
opponent does not excite. ``reset_on_episode=False`` keeps theta and P
across episodes (across-episode adaptation); the history and pending predictions are always cleared at a reset.

Pure torch; also used offline on recorded trajectories (A1a). Tests load it by path.
"""

import math
from typing import Optional

import torch
import torch.nn as nn

Z_DIM = 9


def target_signal(z: torch.Tensor, target: str) -> torch.Tensor:
    """Quantity whose change over H steps is predicted: rel_pos (disp) or the evader's velocity (dvel)."""
    return z[..., :3] if target == "disp" else z[..., 3:6] + z[..., 6:9]


class BasisNet(nn.Module):
    """phi: flattened normalised history -> d features (a bias feature is appended outside)."""

    def __init__(self, in_dim: int, d: int = 32, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                                 nn.Linear(hidden, d), nn.Tanh())

    def forward(self, x):
        return self.net(x)


class GRUBasis(nn.Module):
    """Recurrent phi: h_t = GRUCell(z_t, h_{t-1}), features tanh(W h_t + b) (a bias feature is appended outside)."""

    def __init__(self, d: int = 32, hidden: int = 128):
        super().__init__()
        self.cell = nn.GRUCell(Z_DIM, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, d), nn.Tanh())

    def forward(self, z, h):
        """z [B, 9] (normalised), h [B, hidden] -> features [B, d], new h."""
        h = self.cell(z, h)
        return self.out(h), h


class OpponentAdapter:
    def __init__(self, num_envs: int, kind: str = "nf", history: int = 10, horizon: int = 15,
                 forgetting: float = 0.98, delta: float = 10.0, model_path: Optional[str] = None,
                 reservoir_size: int = 128, freeze: bool = False, reset_on_episode: bool = True,
                 p_max_ratio: float = 1.0, target: str = "disp", seed: int = 0, device="cpu",
                 update: str = "rls", kf_lambda: float = 0.0, kf_q: float = 0.0, noise_r: float = 0.01,
                 hazard: float = 0.01, n_runs: int = 5, stay: float = 0.98):
        if update not in ("rls", "kf", "bocpd", "bank"):
            raise ValueError(f"unknown adapter update {update!r}")
        if update in ("bocpd", "bank") and (freeze or kind not in ("nf", "gru")):
            raise ValueError(f"update={update} needs a learned basis (nf / gru) and freeze=false")
        self.update = update
        self.kf_lambda, self.kf_q, self.noise_r = float(kf_lambda), float(kf_q), float(noise_r)
        self.hazard, self.n_runs, self.stay = float(hazard), int(n_runs), float(stay)
        heads = None
        if kind not in ("nf", "gru", "esn", "raw", "stack"):
            raise ValueError(f"unknown adapter kind {kind!r}")
        if target not in ("disp", "dvel", "vel"):
            raise ValueError(f"unknown adapter target {target!r}")
        if target == "vel" and not (kind == "nf" and freeze):
            raise ValueError("target=vel needs kind=nf and freeze=true (the true velocity is never observed)")
        self.target = target
        self.n, self.kind, self.K, self.H = num_envs, kind, int(history), int(horizon)
        self.lam, self.delta, self.freeze, self.reset_on_episode = float(forgetting), float(delta), freeze, reset_on_episode
        self.device = device
        self.z_mean = torch.zeros(Z_DIM, device=device)
        self.z_std = torch.ones(Z_DIM, device=device)
        self.phi = None
        theta0 = None
        if model_path:
            m = torch.load(model_path, map_location=device)
            self.z_mean, self.z_std = m["z_mean"].to(device), m["z_std"].to(device)
            if kind == "nf":
                self.phi = BasisNet(m["in_dim"], m["d"], m["hidden"]).to(device)
                self.phi.load_state_dict(m["phi"])
                self.phi.eval()
                theta0 = m["theta0"].to(device)
                heads = m.get("heads")
                if m["horizon"] != self.H or m["history"] != self.K or m.get("target", "disp") != target:
                    raise ValueError("adapter model was trained for a different horizon/history/target")
            elif kind == "gru":
                if m.get("kind") != "gru":
                    raise ValueError("kind=gru needs a GRU basis model")
                self.phi = GRUBasis(m["d"], m["hidden"]).to(device)
                self.phi.load_state_dict(m["phi"])
                self.phi.eval()
                theta0 = m["theta0"].to(device)
                heads = m.get("heads")
                self.h = torch.zeros(num_envs, m["hidden"], device=device)
                if m["horizon"] != self.H or m["target"] != target:
                    raise ValueError("adapter model was trained for a different horizon/target")
        elif kind in ("nf", "gru"):
            raise ValueError(f"kind={kind} needs model_path")
        if kind == "esn":
            g = torch.Generator().manual_seed(seed)
            W = torch.randn(reservoir_size, reservoir_size, generator=g)
            W *= 0.9 / torch.linalg.eigvals(W).abs().max()
            self.W_res = W.to(device)
            self.W_in = (torch.rand(reservoir_size, Z_DIM, generator=g) * 2 - 1).to(device) * 0.5
            self.leak = 0.3
            self.x = torch.zeros(num_envs, reservoir_size, device=device)
        feat_dim = {"nf": (self.phi.net[-2].out_features if kind == "nf" and self.phi is not None else 0),
                    "gru": (self.phi.out[0].out_features if kind == "gru" else 0),
                    "esn": reservoir_size, "raw": self.K * Z_DIM, "stack": 0}[kind] + 1
        self.F = feat_dim
        self.p_trace_max = float(p_max_ratio) * self.delta * feat_dim
        self.out_dim = self.K * Z_DIM if kind == "stack" else 3
        self.hist = torch.zeros(num_envs, self.K, Z_DIM, device=device)
        self.t = torch.zeros(num_envs, dtype=torch.long, device=device)    # steps in the current episode
        if kind != "stack":
            self.theta0 = theta0 if theta0 is not None else torch.zeros(3, self.F, device=device)
            self.theta = self.theta0.expand(num_envs, 3, self.F).clone()
            self.P = torch.eye(self.F, device=device).expand(num_envs, self.F, self.F).clone() * self.delta
            self.feat_buf = torch.zeros(num_envs, self.H + 1, self.F, device=device)
            self.pos_buf = torch.zeros(num_envs, self.H + 1, 3, device=device)
            self.pred_buf = torch.zeros(num_envs, self.H + 1, 3, device=device)
        if update == "bocpd":
            R = self.n_runs
            self.run_theta = self.theta0.expand(num_envs, R, 3, self.F).clone()
            self.run_P = torch.eye(self.F, device=device).expand(num_envs, R, self.F, self.F).clone() * self.delta
            self.run_logw = torch.full((num_envs, R), -float("inf"), device=device)
            self.run_logw[:, 0] = 0.0
        if update == "bank":
            if heads is None:
                raise ValueError("update=bank needs a basis model saved with its per-evader heads ('heads')")
            self.bank = torch.cat([heads.to(device), self.theta0.unsqueeze(0)], 0)      # [B, 3, F]
            self.bank_logw = torch.full((num_envs, self.bank.shape[0]), -math.log(self.bank.shape[0]), device=device)
        self.pred = torch.zeros(num_envs, self.out_dim, device=device)
        self.err = torch.zeros(num_envs, device=device)          # |y - y_hat| of the prediction resolved this step
        self.err_valid = torch.zeros(num_envs, dtype=torch.bool, device=device)

    # ---------------------------------------------------------------- state
    def reset(self, env_ids: torch.Tensor):
        self.hist[env_ids] = 0.0
        self.t[env_ids] = 0
        self.pred[env_ids] = 0.0
        self.err_valid[env_ids] = False
        if self.kind == "esn":
            self.x[env_ids] = 0.0
        if self.kind == "gru":
            self.h[env_ids] = 0.0
        if self.kind != "stack" and self.reset_on_episode:
            self.theta[env_ids] = self.theta0
            self.P[env_ids] = torch.eye(self.F, device=self.device) * self.delta
            self._reset_readout_state(env_ids)

    def _reset_readout_state(self, env_ids):
        if self.update == "bocpd":
            self.run_theta[env_ids] = self.theta0
            self.run_P[env_ids] = torch.eye(self.F, device=self.device) * self.delta
            self.run_logw[env_ids] = -float("inf")
            self.run_logw[env_ids, 0] = 0.0
        elif self.update == "bank":
            self.bank_logw[env_ids] = -math.log(self.bank.shape[0])

    def reset_adaptation(self, env_ids: torch.Tensor):
        """Forget the adapted readout even when reset_on_episode=False (new opponent)."""
        if self.kind != "stack":
            self.theta[env_ids] = self.theta0
            self.P[env_ids] = torch.eye(self.F, device=self.device) * self.delta
            self._reset_readout_state(env_ids)

    # ------------------------------------------------------- readout updates (F40)
    @staticmethod
    def _bayes_update(theta, P, f, y, lam=1.0):
        """RLS / Bayesian linear-regression step with unit noise. theta [..., 3, F], P [..., F, F], f [..., F]."""
        Pf = (P @ f.unsqueeze(-1)).squeeze(-1)
        k = Pf / (lam + (f * Pf).sum(-1, keepdim=True))
        e = y - (theta @ f.unsqueeze(-1)).squeeze(-1)
        theta = theta + e.unsqueeze(-1) * k.unsqueeze(-2)
        P = (P - k.unsqueeze(-1) * Pf.unsqueeze(-2)) / lam
        return theta, P

    def _update_kf(self, r, f, y):
        a = 1.0 - self.kf_lambda
        theta = self.theta0 + a * (self.theta[r] - self.theta0)
        P = a * a * self.P[r] + self.kf_q * torch.eye(self.F, device=self.device)
        self.theta[r], self.P[r] = self._bayes_update(theta, P, f, y)

    def _update_bocpd(self, r, f, y):
        th, P, lw = self.run_theta[r], self.run_P[r], self.run_logw[r]           # [n, R, 3, F], [n, R, F, F], [n, R]
        fr = f.unsqueeze(1).expand(-1, th.shape[1], -1)

        def loglik(theta, Pm, ff):
            m = (theta @ ff.unsqueeze(-1)).squeeze(-1)
            s = self.noise_r * (1.0 + (ff * (Pm @ ff.unsqueeze(-1)).squeeze(-1)).sum(-1))
            return -0.5 * (((y.unsqueeze(-2) if m.dim() == 3 else y) - m) ** 2).sum(-1) / s - 1.5 * torch.log(2 * math.pi * s)

        ll = loglik(th, P, fr)                                                   # [n, R]
        P0 = torch.eye(self.F, device=self.device).expand(len(r), self.F, self.F) * self.delta
        th0 = self.theta0.expand(len(r), 3, self.F)
        ll0 = loglik(th0, P0, f)                                                 # [n]
        grow = lw + math.log(1.0 - self.hazard) + ll
        new = torch.logsumexp(lw, -1) + math.log(self.hazard) + ll0
        th_g, P_g = self._bayes_update(th, P, fr, y.unsqueeze(1))
        th_n, P_n = self._bayes_update(th0, P0, f, y)
        th_all = torch.cat([th_n.unsqueeze(1), th_g], 1)
        P_all = torch.cat([P_n.unsqueeze(1), P_g], 1)
        lw_all = torch.cat([new.unsqueeze(1), grow], 1)
        lw_all = torch.nan_to_num(lw_all, nan=-float("inf"))
        keep = lw_all.topk(th.shape[1], -1).indices                              # prune to n_runs hypotheses
        lw_k = lw_all.gather(1, keep)
        self.run_logw[r] = lw_k - torch.logsumexp(lw_k, -1, keepdim=True)
        self.run_theta[r] = th_all.gather(1, keep.view(-1, keep.shape[1], 1, 1).expand(-1, -1, 3, self.F))
        self.run_P[r] = P_all.gather(1, keep.view(-1, keep.shape[1], 1, 1).expand(-1, -1, self.F, self.F))

    def _update_bank(self, r, f, y):
        m = torch.einsum("bij,nj->nbi", self.bank, f)                            # [n, B, 3]
        ll = -0.5 * ((y.unsqueeze(1) - m) ** 2).sum(-1) / self.noise_r
        lw = self.bank_logw[r] + ll
        w = torch.softmax(lw, -1)
        w = self.stay * w + (1.0 - self.stay) / w.shape[-1]
        self.bank_logw[r] = torch.log(w)

    def _mixture_pred(self, rows, f):
        if self.update == "bocpd":
            w = torch.softmax(self.run_logw[rows], -1)
            m = (self.run_theta[rows] @ f.unsqueeze(1).unsqueeze(-1)).squeeze(-1)      # [n, R, 3]
        else:
            w = torch.softmax(self.bank_logw[rows], -1)
            m = torch.einsum("bij,nj->nbi", self.bank, f)
        return (w.unsqueeze(-1) * m).sum(1)

    # ------------------------------------------------------------- features
    @torch.no_grad()
    def _features(self, rows, zn):
        if self.kind == "nf":
            f = self.phi(self.hist[rows].flatten(1))
        elif self.kind == "gru":
            f, self.h[rows] = self.phi(zn, self.h[rows])
        elif self.kind == "esn":
            x = self.x[rows]
            x = (1 - self.leak) * x + self.leak * torch.tanh(zn @ self.W_in.T + x @ self.W_res.T)
            self.x[rows] = x
            f = x
        else:
            f = self.hist[rows].flatten(1)
        return torch.cat([f, torch.ones_like(f[:, :1])], dim=-1)

    # ----------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, z: torch.Tensor, mask: Optional[torch.Tensor] = None,
             tgt: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Advance envs in ``mask`` with z [N, 9]; returns the current output for all envs.

        ``tgt`` [N, 3] overrides the signal whose change is the target (used when it is not part of z).
        """
        rows = torch.arange(self.n, device=self.device) if mask is None else mask.nonzero().squeeze(-1)
        if rows.numel() == 0:
            return self.pred
        zn = (z[rows] - self.z_mean) / self.z_std
        self.hist[rows] = torch.cat([self.hist[rows, 1:], zn.unsqueeze(1)], dim=1)
        t = self.t[rows]
        self.err_valid[rows] = False
        if self.kind == "stack":
            self.pred[rows] = self.hist[rows].flatten(1)
            self.t[rows] = t + 1
            return self.pred

        f = self._features(rows, zn)
        if self.target == "vel":
            self.pred[rows] = torch.bmm(self.theta[rows], f.unsqueeze(-1)).squeeze(-1)
            self.t[rows] = t + 1
            return self.pred
        rel_pos = tgt[rows] if tgt is not None else target_signal(z[rows], self.target)
        slot = t % (self.H + 1)
        old = (t - self.H) % (self.H + 1)
        ready = t >= self.H
        if bool(ready.any()):
            r = rows[ready]
            f_old = self.feat_buf[r, old[ready]]
            y = rel_pos[ready] - self.pos_buf[r, old[ready]]
            e = y - torch.bmm(self.theta[r], f_old.unsqueeze(-1)).squeeze(-1)
            self.err[r] = (y - self.pred_buf[r, old[ready]]).norm(dim=-1)
            self.err_valid[r] = True
            if not self.freeze and self.update == "kf":
                self._update_kf(r, f_old, y)
            elif not self.freeze and self.update == "bocpd":
                self._update_bocpd(r, f_old, y)
            elif not self.freeze and self.update == "bank":
                self._update_bank(r, f_old, y)
            elif not self.freeze:
                P = self.P[r]
                Pf = torch.bmm(P, f_old.unsqueeze(-1)).squeeze(-1)
                k = Pf / (self.lam + (f_old * Pf).sum(-1, keepdim=True))
                self.theta[r] = self.theta[r] + e.unsqueeze(-1) * k.unsqueeze(1)
                P = (P - k.unsqueeze(-1) * Pf.unsqueeze(1)) / self.lam
                tr = P.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)
                P = P * (self.p_trace_max / tr).clamp(max=1.0).view(-1, 1, 1)
                self.P[r] = P
        if self.update in ("bocpd", "bank"):
            pred = self._mixture_pred(rows, f)
        else:
            pred = torch.bmm(self.theta[rows], f.unsqueeze(-1)).squeeze(-1)
        self.feat_buf[rows, slot] = f
        self.pos_buf[rows, slot] = rel_pos
        self.pred_buf[rows, slot] = pred
        self.pred[rows] = pred
        self.t[rows] = t + 1
        bad = ~torch.isfinite(self.theta).flatten(1).all(-1)
        if bool(bad.any()):
            self.reset_adaptation(bad.nonzero().squeeze(-1))
        return self.pred


class EvaderVelEstimator:
    """Estimate of the evader's world velocity from (possibly noisy) z_pos = [rel_pos, own_pos, own_vel] (thesis A3d).

    source "nf": frozen learned basis (OpponentAdapter, target "vel"); "fd_ema": first difference of the evader
    position estimate own_pos + rel_pos, EMA-filtered: v(1) = raw(1), v(t) = v(t-1) + alpha (raw(t) - v(t-1));
    0 at the first step of an episode. Same formulas as the offline evaluation in exps/a3d_velest.py.
    """

    def __init__(self, num_envs, source, dt, model_path=None, history=10, ema_alpha=0.1, device="cpu"):
        if source not in ("nf", "fd_ema"):
            raise ValueError(f"unknown velocity estimator source {source!r}")
        self.source, self.dt, self.alpha = source, float(dt), float(ema_alpha)
        self.nf = (OpponentAdapter(num_envs, kind="nf", history=history, horizon=0, model_path=model_path,
                                   freeze=True, target="vel", device=device) if source == "nf" else None)
        self.p_prev = torch.zeros(num_envs, 3, device=device)
        self.v = torch.zeros(num_envs, 3, device=device)
        self.t = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids):
        if self.nf is not None:
            self.nf.reset(env_ids)
        self.v[env_ids] = 0.0
        self.t[env_ids] = 0

    @torch.no_grad()
    def step(self, z, mask=None):
        """Advance envs in ``mask`` with z_pos [N, 9]; returns the current estimate [N, 3] for all envs."""
        if self.nf is not None:
            return self.nf.step(z, mask)
        rows = torch.arange(z.shape[0], device=z.device) if mask is None else mask.nonzero().squeeze(-1)
        p = z[rows, 0:3] + z[rows, 3:6]
        t = self.t[rows].unsqueeze(-1)
        raw = (p - self.p_prev[rows]) / self.dt
        v = self.v[rows]
        v = torch.where(t == 0, torch.zeros_like(v), torch.where(t == 1, raw, v + self.alpha * (raw - v)))
        self.v[rows] = v
        self.p_prev[rows] = p
        self.t[rows] += 1
        return self.v
