# Learned opponent estimator: implementation and design choices

Status: 2026-12-05. Numbers come from [RESULTS.md](RESULTS.md#f38) and the experiment folders named below; this file explains the implementation and the reasons behind each choice. It separates choices inherited from earlier thesis experiments (A1a, A2a, F5) from choices made in the final block (F34, F38, F38b, F40). Closed-loop results of the final block are in [RESULTS § F37](RESULTS.md#f37) and summarised in section 9.

## 1. What it does

The pursuer gets one extra 3-D observation: a prediction of the evader's mean acceleration over the next 0.2 s. The prediction comes from a learned feature network (the *basis*) followed by a linear *readout*. The basis is trained offline on recorded pursuit-evasion trajectories and is fixed during self-play. The readout can either stay fixed or adapt online within each episode (RLS in F36; other rules in F40).

This is the Neural-Fly structure (O'Connell et al., Sci. Robotics 2022): a multi-task-trained basis that captures what is common across opponents, and a small linear layer that captures what is specific to the current one.

```mermaid
flowchart LR
    Z["z_t (9)<br/>rel. position, rel. velocity,<br/>pursuer velocity (world)"] --> N["normalise<br/>(training mean / std)"]
    N --> B["basis φ (learned offline, frozen)<br/>MLP over last 10 steps or GRU"]
    B --> F["features f_t<br/>32 + bias = 33"]
    F --> R["readout θ (3 x 33)<br/>fixed / RLS / KF / changepoint / bank"]
    R --> Y["ŷ_t (3)<br/>predicted evader velocity<br/>change over H = 10 steps"]
    Y --> S["scale 0.1 / (H dt)<br/>rotate to pursuer body frame"]
    S --> O["+3 dims in the<br/>pursuer observation"]
    O --> P["pursuer policy (PPO)"]
```

The two basis networks (section 4):

```mermaid
flowchart LR
    subgraph MLP["MLP basis (kind = nf): F35 V1, F36 V2"]
        direction LR
        H1["last 10 z (10 x 9 = 90)<br/>zero-padded at episode start"] --> L1["Linear 90 → 128<br/>ELU"] --> L2["Linear 128 → 128<br/>ELU"] --> L3["Linear 128 → 32<br/>tanh"] --> C1["append 1<br/>→ f_t (33)"]
    end
    subgraph GRU["GRU basis (kind = gru): F39 V3"]
        direction LR
        Z2["z_t (9)"] --> G["GRUCell 9 → 128"] --> L4["Linear 128 → 32<br/>tanh"] --> C2["append 1<br/>→ f_t (33)"]
        G -- "h_t (reset to 0<br/>each episode)" --> G
    end
```

Offline training (section 5): one readout head per training evader plus a shared head on the same basis; the shared head becomes the readout's starting point `theta0`.

```mermaid
flowchart LR
    X["window of evader j<br/>(training recordings)"] --> PHI["basis φ"]
    PHI --> FF["f (33)"]
    FF --> HJ["head W_j (3 x 33)<br/>one per training evader (24)"]
    FF --> H0["shared head W_0 (3 x 33)"]
    HJ --> LJ["MSE vs y"]
    H0 --> L0["MSE vs y"]
    LJ --> SUM["loss = sum"]
    L0 --> SUM
    H0 -. "saved as theta0" .-> T0["readout start for<br/>an unseen evader"]
    HJ -. "saved as heads (F40)" .-> BK["multiple-model bank"]
```

Online, the readout learns from a prediction only once its outcome is observed, H steps later (section 6):

```mermaid
sequenceDiagram
    participant Env as Environment (step t)
    participant A as OpponentAdapter
    participant Buf as Ring buffers (H + 1)
    Env->>A: z_t
    A->>A: f_t = φ(history or GRU state)
    A->>A: ŷ_t = θ f_t
    A->>Buf: store f_t, v_e(t), ŷ_t
    Buf-->>A: f_(t−H), v_e(t−H), ŷ_(t−H)
    A->>A: y = v_e(t) − v_e(t−H): log error, update θ (RLS / KF / ...)
    A->>Env: 0.1 · ŷ_t / (H dt), body frame
```

Code:

| Part | File |
|---|---|
| Basis networks, readout rules, online adapter | `omni_drones/utils/opponent_adapt.py` (`BasisNet`, `GRUBasis`, `OpponentAdapter`) |
| Environment wiring | `omni_drones/envs/single/pursuit_evasion.py` (`opponent_z`, `_adapt_features`, `_opp_adapt_features`) |
| Offline training, replay, tuning | `scripts/experiments/thesis/estimator.py` (MLP), `exps/f38_gru_estimator.py` (GRU) |
| Config | `cfg/task/PursuitEvasion.yaml`, block `adapt:`; experiment overrides from `common.estimator_overrides` |

## 2. Input

Each step the environment builds `z_t` (9-D, world frame; `opponent_z`, mode `vel`):

| Slice | Quantity |
|---|---|
| 0:3 | evader position − pursuer position |
| 3:6 | evader velocity − pursuer velocity |
| 6:9 | pursuer velocity |

So the evader's own velocity is `z[3:6] + z[6:9]`. Inputs are normalised with the mean and standard deviation of the training recordings (std clamped at 1e-3), stored in the model file. Observation noise is off in the V7 configuration (`observation.include_noise: false`).

**Why relative, world frame.** The evader's behaviour depends mostly on where the pursuer is relative to it. World frame keeps gravity and the arena (2.2 m ceiling) in fixed axes, which matters for evaders that use the ceiling (F27). The pursuer's own velocity is included because the evader reacts to the pursuer's motion, not only to its position.

## 3. Target

`target = dvel`: the change of the evader's velocity over the next H = 10 steps (0.2 s at 50 Hz), `y_t = v_e(t+H) − v_e(t)`. This equals H·dt times the evader's mean acceleration over that window.

**Inherited from A2a.** A2a compared H = 1, 5, 10 with a rule fixed before the run (largest validation gain over finite differences). H = 10 won: for one step ahead, finite differences are essentially exact and the learned model is worse; at 0.1-0.2 s the learned model beats finite differences and RLS adds to it.

**Why velocity change rather than displacement.** The original A1a target was relative displacement. Velocity change isolates what the pursuer cannot already see (the evader's future acceleration) and is the quantity a controller needs. It is also what a privileged "oracle acceleration" input provided in the X4 diagnostics, so the scaling below reuses that input's convention.

## 4. Basis networks

### 4.1 MLP (`BasisNet`, `kind=nf`); used by F35 (V1) and F36 (V2; F39's head-to-head picked the MLP)

- Input: the last 10 normalised `z` (10 × 9 = 90), oldest to newest, zero-padded at the start of an episode.
- Layers: Linear(90, 128) → ELU → Linear(128, 128) → ELU → Linear(128, 32) → tanh. A constant 1 is appended, giving 33 features.
- History of 10 steps (0.2 s) is inherited from A1a/A2a.

### 4.2 GRU (`GRUBasis`, `kind=gru`); added in F38, used by F39 (V3)

- `GRUCell(9, 128)` over the whole episode, then Linear(128, 32) → tanh, plus the constant 1. The hidden state is reset to zero at every episode start.
- `history` is ignored: the memory is the hidden state.
- Why it was tried (user request): a recurrent state can, in principle, accumulate evidence about the evader's style over the whole episode, which the 0.2 s window cannot.

### 4.3 Shared choices

- **32 features, tanh.** Inherited (A1a); not re-tested. Bounded features presumably help keep the RLS covariance well-conditioned.
- **Bias feature appended outside the network**, so the readout can shift its output without the basis having to produce a constant.

## 5. Offline training

Both bases use the same multi-task objective (Neural-Fly's DAIML idea, simplified: no adversarial term):

- Every training evader j gets its own readout head `W_j` (3 × 33). A *shared* head `W_0` is trained alongside.
- Loss per batch = mean squared error of the per-evader heads + mean squared error of the shared head, summed over the 3 outputs.
- After training, the shared head is saved as `theta0`: the readout's starting point for an unseen evader. Since F40 the per-evader heads are also saved (`heads`), for the multiple-model readout.

Common settings: Adam, learning rate 1e-3, seed 0, 80/20 split by *environment* (whole recorded env columns; the 20 % validation envs never enter basis training).

| | MLP (F34) | GRU (F38 / F38b) |
|---|---|---|
| Sample | random (t, env) windows | whole env sequences |
| Batch | 4096 windows | 256 envs × 100-step chunks (2 s), hidden state carried across chunks, truncated backprop |
| Epochs | 8 | 12, final epoch kept |
| Data | 1.5M windows (cap, see below) | F38: all 6.9M; **F38b (used by F39): envs holding 1.5M targets (707 envs)** |
| Gradient clip | none | 1.0 |

**Training data (F34, final block).** 20 recordings in the V7 arena:
- train: B2 (F33) and AMSPBH (F25) pursuers, seeds 0/100, stages 6/12/18/24, each against 24 evaders from both families (seeds 0/100, stages 1, 5, ..., 21);
- test: seed-200 pursuers (stages 12/24) against all seed-200 evaders of both families plus the three F27 final evaders.

Evader stages 23 and 25 and the F27 evaders are kept out of training because F37 evaluates against them.

**The 1.5M-sample cap.** `estimator.train_basis` has `max_samples=1_500_000` by default, inherited unchanged from the archived A1a/A2a/F5 drivers (probably to keep the full window tensor in GPU memory; the original reason is not recorded). F34 kept it. F38 showed that removing it lowers test error by 16 % (NF+RLS 0.150 → 0.126), so the cap is a real limitation of the F35/F36 estimator. F38b applies the same cap to the GRU so that F39 vs F35 compares the network type at equal data (user decision, 2026-12-03 14:30).

## 6. Online use: the adapter

`OpponentAdapter` runs inside the environment, one instance per role that needs it, vectorised over all 4096 envs.

### 6.1 Per step

1. Normalise `z_t`, push it into the 10-step history (or into the GRU).
2. Compute features `f_t` and the prediction `ŷ_t = θ f_t` (or a weighted mixture, for the changepoint and bank rules).
3. Store `f_t`, the target signal and `ŷ_t` in ring buffers of length H + 1.
4. If the episode is at least H steps old, the prediction made at t − H has *resolved*: its true target `y = v_e(t) − v_e(t−H)` is now known. Log its error, then update the readout with the pair (`f_{t−H}`, `y`).

The update at step 4 is the only place where the readout learns, and it always uses data that are fully observed at time t. Nothing in the adapter uses future information. The first H steps of each episode therefore run with the readout at `theta0`.

### 6.2 Readout rules (`update=`)

| Rule | What happens at step 4 | Parameters (final block) | Origin |
|---|---|---|---|
| `freeze` | nothing; readout stays at `theta0` | — | F35 (V1), F39 (V3) |
| `rls` (default) | recursive least squares with forgetting λ; covariance trace capped at its initial value | δ = 0.01, λ = 0.999 (F34 grid on val) | F36 (V2) |
| `kf` | Kalman filter: pull θ toward `theta0` by `kf_lambda`, add process noise `kf_q`, then a Bayesian update | F40 grid | Neural-Fly, without its tracking term |
| `bocpd` | Bayesian readout per run-length hypothesis (5 kept); changepoint probability from the hazard and the prediction likelihood | F40 grid | ALPaCA / MOCA (Harrison et al. 2020) |
| `bank` | weight the per-evader heads + shared head by their recent likelihood, then fixed-share mixing | F40 grid | multiple-model estimation / IMM |

The covariance cap (`p_max_ratio = 1`) comes from A1a: its first run, with the then-default δ = 10 and λ = 0.98, diverged by covariance wind-up in directions the opponent does not excite. The fix (trace ≤ initial trace, plus tuning on validation envs) has been kept since.

### 6.3 Episode boundaries

At each reset the history, the GRU state, the readout (θ ← `theta0`, P ← δI) and the changepoint/bank state are cleared (`reset_on_episode=true`). Adaptation therefore happens within one 15 s episode only. Across-episode adaptation exists in the code (`reset_on_episode=false`; A1a's "S2" setting, which gained more offline) but is not used in the final block; the per-episode setting is inherited from the F5-era campaigns and its reason is not recorded. One consequence worth knowing: in self-play each env keeps the same opponent for a whole stage, so a carried-over readout would also learn opponent identity across episodes, which the per-episode switch test in F37 does not reward.

### 6.4 Into the policy

`_adapt_features` converts the prediction to a predicted mean acceleration, `ŷ / (H·dt)`, scales it by 0.1 (the same scaling as the X4 oracle-acceleration input), rotates it into the pursuer's body frame like the other observations, and appends it to the pursuer's observation (3 extra dimensions). The policy learns how much to trust it.

The adapter only steps envs whose step counter advanced, so an env is never stepped twice in one step around a reset.

### 6.5 Frozen pursuer opponents (`opp_side`)

When the evader trains, its opponents are frozen pursuers that were trained *with* the estimator, so they need the same input. With `adapt.opp_side=true` the evader's environment runs a second adapter, with the same model and settings, for those frozen pursuers. It sees clean inputs, like every other frozen-opponent observation.

## 7. How it was evaluated offline

`estimator.replay` steps `OpponentAdapter` over recorded trajectories exactly as the environment does: reset at episode ends, delayed updates, same code. The error is the mean |y − ŷ| (m/s) over all resolved predictions. Baselines: zero (constant velocity) and finite-difference persistence. Equivalence tests in `tests/test_f38_design.py` check that the training-time GRU features equal the replayed adapter's, including chunking, and that the MLP's lazy windows equal `estimator.windows`.

Test-set error (m/s; from RESULTS § F34/F38 and `F40_readout_rules/summary.md`):

| Model | Fixed readout | RLS | F27 evaders (RLS) |
|---|---|---|---|
| constant velocity | 0.551 | | |
| finite-difference persistence | 0.198 | | |
| old F5 estimator (pre-V7 data) | 0.205 | 0.187 | 0.231 |
| MLP, F34 (1.5M cap) — F35/F36 | 0.160 | 0.150 | 0.193 |
| MLP, no cap (F38 NF_full) | 0.129 | 0.126 | 0.168 |
| GRU, no cap (F38) | 0.116 | 0.114 | 0.155 |
| GRU, 1.5M cap (F38b) — F39 | 0.150 | 0.146 | 0.196 |

F40 (registered grids): on steady evaders the Kalman filter and changepoint rules are within 0.001 of RLS; the multiple-model bank is the only rule that helps on the F27 evaders (MLP 0.188 vs RLS 0.193). The switch-test part of F40 is pending.

## 8. Design choices and their status

| Choice | Value | Source | Status / evidence |
|---|---|---|---|
| Basis + linear readout | Neural-Fly structure | A1a | Learned basis gives 45-55 % lower error than constant velocity (A1a) |
| Target | velocity change, H = 10 | A2a (pre-registered rule) | Learned beats finite differences only for H ≥ 5-10 |
| History | 10 steps | A1a | Not re-tested in the final block |
| Features | 32, tanh, + bias | A1a | Not re-tested |
| Multi-task training | per-evader heads + shared head | A1a | Shared head = readout start for unseen evaders |
| Sample cap | 1.5M | inherited default | Costs 16 % (F38); kept for F35/F36, matched in F38b |
| Readout reset | every episode | A1a S1 setting | Matches evaluation; across-episode mode unused |
| RLS settings | δ 0.01, λ 0.999, trace cap | F34 grid on val; cap from A1a | Same optimum for every basis tried |
| GRU | 128 hidden, chunks of 100, 12 epochs | F38 (my choice, not tuned) | Validation loss still falling at epoch 12 |
| GRU data cap | whole envs | F38b | A sequence model needs whole sequences; the MLP draws windows from all envs instead |
| Observation scaling | ×0.1 / (H·dt), body frame | X4 oracle convention | Same input format for oracle and estimator |
| Readout rules beyond RLS | KF, changepoint, bank | F40 | Offline only; no closed-loop test this week |

## 9. Known limitations

- **Prediction error is open-loop.** All numbers above come from replaying recorded trajectories. Closed-loop results are from F37 (3 seeds, V7 only; [RESULTS § F37](RESULTS.md#f37)):
  - The estimator helps: V1 - B2 post-switch J is +0.166 and final-set J +0.049, both positive on all three seeds.
  - RLS does not help: training with it (V2 - V1) is mixed, and updating it at test time (V2 - V2_frozen) changes J by at most 0.013.
  - Swapping in the more accurate uncapped MLP at test time raises J by 0.03-0.07 without retraining.
  - The capped GRU's lower open-loop error did not give a better pursuer (V3 - V1 common-bank J -0.109, all seeds).
- **The deployed estimator is not the most accurate one.** F35/F36 use the capped MLP (test 0.150 with RLS); the uncapped GRU reaches 0.114.
- **RLS adds little.** With a good basis, RLS improves test error by 0.002-0.010 and nothing on F27. The basis already captures most of what is predictable from 0.2 s of history.
- **One training seed per model.** Differences below about 0.005 should not be read as real.
- **The GRU is not at convergence** (final epoch kept, as registered).
