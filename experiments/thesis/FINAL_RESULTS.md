# Final results: learned opponent models for quadrotor pursuit-evasion self-play

Status 2026-12-09 KST. Every number comes from [RESULTS.md](RESULTS.md), the only source of numbers; each section links its source. Figures: `final_results/`, made by `scripts/experiments/thesis/final_results_figs.py`. The research question is RQ2: does a learned opponent model, with or without online adaptation, give a better pursuer?

## Contents

- [A. Front matter](#a-front-matter): the game, rules, pursuer variants, tests
- [B. Main results](#b-main-results): main table, eight charts, win matrices
- [C. Summary](#c-summary)
- [D. Ablation studies](#d-ablation-studies)
- [E. Scope and relation to the reference papers](#e-scope-and-relation-to-the-reference-papers)

---

## A. Front matter

### A.1 The game

One pursuer and one evader, both Crazyflie quadrotors simulated in OmniDrones (Isaac Sim).
- **Arena:** 4 x 4 m, height 0.1-2.2 m.
- **Episode:** at most 15 s (750 control steps at 50 Hz).
- **Action:** collective thrust and body rates (CTBR), tracked by a PID rate controller.
- **Spawn:** at least 1.0 m apart.
- **Domain randomisation:** mass ±5 %, thrust-to-weight ±15 %, inertia ±10 % and motor time constant 0.08-0.17 s, in training and evaluation.
- **Capture:** the pursuer comes within **0.10 m** of the evader.

Each drone observes its own position, attitude (rotation matrix), body-frame linear and angular velocity, the opponent's relative position and relative velocity (body frame) and its previous action: 28 inputs, 31 with the estimator's prediction. There is no time input. The environment computes a 4-D time encoding, but only into a `state` entry that neither the actor nor the critic reads (checkpoint input widths 28 / 31). Since the time limit is a truncation and the value target bootstraps through it, the critic does not need the remaining time. The actor and critic are memoryless MLPs.

**Episode endings.** Capture ends the episode as a terminal outcome. Every other ending is a truncation, so the value target bootstraps:
- either drone crashes (below 0.1 m);
- either drone leaves through a wall or the ceiling;
- the 15 s limit is reached.

**Outcome metric J (neutralisation rate)** = the share of episodes that end in capture, evader crash or evader exit. A pursuer that crashes, leaves the arena or lets the evader survive to 15 s fails.

### A.2 Rules (rewards)

**Thesis rules** (the final rule set, fixed 2026-12-02; internally "V7"). Terminal magnitude W = 100.
- *Pursuer:* +7 x distance closed per step (approach), +10 x the change in exp(-5 d) (precision), -0.5 x step-to-step change of the CTBR command (smoothness), -0.2 x commanded body-rate magnitude.
- *Evader:* +1.25 per step survived, the same smoothness and command-rate penalties.
- *Terminal:* capture +W pursuer / -W evader. A drone's own crash or arena exit costs that drone -W; the opponent's crash or exit is neutral (0). The time limit gives 0 to both.

**Roncero's rules** (Sanchez Roncero et al. 2026, Eqs. 8-11; used for the AMSPBH baseline and for one of the two exploiters). Same arena, horizon and endings:
- *Pursuer:* a capture bonus damped when the closing speed exceeds 2 m/s, plus 0.25 x distance closed.
- *Evader:* +0.0025 per step and -10 on capture.
- *Both:* body-rate and smoothness penalties, -10 for their own arena exit.

### A.3 Self-play training (common to every variant)

Alternating self-play, 26 stages x 50M frames:
- **Stages:** pursuer stages 0, 2, ..., 24 and evader stages 1, 3, ..., 25.
- **Learner:** PPO with 4096 parallel environments, GAE cut at truncations, each stage warm-started from the previous policy of the same role.
- **Opponents:** frozen, drawn by Roncero's Hedge sampler on both roles (γ = 0.7, η = 2). Training stages 0 and 1 use scripted opponents.
- **Seeds:** three per variant (0 / 100 / 200).
- **Evaluated policy:** the final **stage-24 pursuer**.
- **Reproducibility:** runs are bit-deterministic given the seed. A rerun of the GRU campaigns reproduced all 78 checkpoints exactly ([RESULTS § F39](RESULTS.md#f39)).

### A.4 Pursuer variants

| name in this document | campaign | rules | what the pursuer gets on top of the plain observation |
|---|---|---|---|
| **Estimator w/ RLS** | F36 | thesis | learned opponent estimator; its linear readout is adapted online by recursive least squares (RLS) in training and testing |
| **Estimator w/o RLS** | F35 | thesis | the same learned estimator with the readout fixed (no online adaptation) |
| **Plain** | F33 | thesis | nothing |
| **AMSPBH** | F25 | Roncero's | nothing; our reimplementation of Sanchez Roncero et al.'s method (Roncero's rules + Hedge self-play) |
| GRU estimator (ablation D2) | F39 | thesis | a GRU-based estimator, readout fixed |

**The estimator** (F34; [RESULTS § F34/F38](RESULTS.md#f38)):
- *Input:* the last 10 steps (0.2 s) of [relative position, relative velocity, own velocity].
- *Output:* a prediction of the evader's velocity change over the next 10 steps, appended to the pursuer's observation.
- *Structure:* an MLP basis (32 features) with a linear readout.
- *Training:* offline, on recorded self-play of Plain and AMSPBH pursuers against Plain and AMSPBH evaders, with the data capped at 1.5M samples.
- *RLS:* forgetting factor 0.999, initial covariance 0.01, reset every episode.

In the estimator campaigns the evader trains against frozen pursuers that use the same estimator; the evaders themselves always get the plain observation.

### A.5 Tests

Policies marked **†** in this document were trained under earlier thesis rules (V3 / V3b / V4, before the final rules). They appear only as fixed test opponents or in the labelled ablation D5.

**1. Switch test (adaptation to a new opponent).**
- *Setup:* each episode starts against one evader, and at 0.5, 1.0, 1.5 or 2.0 s the evader is swapped for a different one. The evader policy changes mid-episode; the drone and its state stay the same.
- *Pair:* the F27† final evader (stage 25) and a plain-campaign final evader (Plain's for Plain and the estimator arms, AMSPBH's for AMSPBH), both from the next seed.
- *Directions:* both (F27† → plain, plain → F27†), at least 2048 episodes per run.
- **Post-switch J:** J over the episodes still running at the switch.
- **Failure-penalized time:** among the same episodes, the time from the switch to neutralisation. Episodes that are never neutralised count the remaining horizon (15 s minus the switch time). Lower is better.
- *Averaging:* both metrics are averaged over switch times, then over directions, then over seeds.

**2. Exploitability (worst-case robustness).**
- A fresh evader (the exploiter) is trained by PPO for 100M frames against the frozen stage-24 pursuer, once under the thesis rules and once under Roncero's rules.
- **Exploitability = 1 - J** of the pursuer against its exploiter. Lower is better.
- One exploiter per pursuer and rule, so this is an empirical bound, not an exact best response.

**3. Generalisation (unseen learned evaders), all with stage-23 evaders.**
- **Final set:** evaders from F23†, F24†, F27† and F25 (AMSPBH), excluding the pursuer's own campaign.
- **Cross bank:** evaders from the five final campaigns (AMSPBH, Plain, Estimator w/o RLS, GRU, Estimator w/ RLS), excluding the pursuer's own campaign. Each pursuer thus meets its own variant's evaders from the other two seeds.
- **Common bank:** for a pursuer of seed s, the evaders of all five final campaigns from the other two seeds. This is the same 10 evaders for every pursuer of that seed. It removes the bias that the cross bank has because the variants' evader families differ in difficulty (§ C, point 6).
- **AMSPBH evaders:** the AMSPBH stage-23 evaders of the other two seeds. The AMSPBH pursuer never meets its own campaign's evaders.
- **Estimator w/ RLS evaders:** the F36 stage-23 evaders of the other two seeds, the same opponents for every pursuer of a seed. These evaders use plain observations; they were trained against pursuers with the estimator and RLS.
- **APF evader:** the scripted artificial-potential-field evader of Sanchez Roncero et al. (2026, Sec. IV-B c), which no policy ever trained against.
  - *Behaviour:* it is repelled by the pursuer and by every arena face (k = 0.5, α = 2, active within 4 m, bounds inset 0.25 m) and flies along the summed field at 1.5 m/s.
  - *Deviations from the paper:* our Crazyflie model tracks the field as a position target 0.5 s ahead, without the velocity feed-forward, and holds a constant heading. As specified, it crashed or left the arena by itself in 46 % of episodes in a smoke test: velocity tracking, plus yaw flips whenever the field turned, cost the low thrust-to-weight drone its lift. With both changes it fails on its own about as often as our tuned scripted flee evader (evader crash 0.112, exit 0.071 vs 0.105 / 0.038 in the smoke test).
  - *Caveat:* evader crashes and exits count as neutralisations, so its capture rate is reported next to the neutralisation rate.
- *Weighting:* J is averaged with equal weight per source campaign (common bank: per family), then over the three pursuer seeds.

All evaluations run in the thesis environment at 0.10 m. The thesis rules and Roncero's rules share the arena, endings and horizon, so J means the same under both.

---

## B. Main results

Stage-24 pursuers, mean of three seeds ([RESULTS § F37](RESULTS.md#f37), [stage-23 re-analysis](RESULTS.md#final-s23)).

In the seven charts, bars show the three-seed mean; whiskers show the seed min-max range, not confidence intervals.

| test | measure | Estimator w/ RLS | Estimator w/o RLS | Plain | AMSPBH |
|---|---|---|---|---|---|
| Switch | post-switch J ↑ | **0.652** | 0.641 | 0.475 | 0.566 |
| Switch | post-switch capture rate ↑ | 0.509 | **0.519** | 0.278 | 0.358 |
| Switch | failure-penalized time (s) ↓ | **6.88** | 7.31 | 9.45 | 8.26 |
| Exploitability | thesis-rule exploiter ↓ | **0.692** | 0.780 | 0.794 | 0.827 |
| Exploitability | Roncero-rule exploiter ↓ | **0.715** | 0.727 | 0.733 | 0.792 |
| Generalisation | final set J ↑ | **0.662** | 0.649 | 0.607 | 0.531 |
| Generalisation | cross bank J ↑ | **0.594** | 0.552 | 0.441 | 0.384 |
| Generalisation | common bank J ↑ | **0.595** | 0.546 | 0.450 | 0.401 |
| AMSPBH evaders | J ↑ | 0.795 | **0.836** | 0.760 | 0.615 |
| AMSPBH evaders | capture rate ↑ | 0.701 | **0.737** | 0.585 | 0.504 |
| APF evader | J ↑ | 0.955 | 0.957 | 0.962 | **0.976** |
| APF evader | capture rate ↑ | 0.794 | 0.758 | 0.729 | **0.795** |

Main differences, with "(all seeds)" when the difference has the same sign on all three seeds:

| comparison | post-switch J | failure-penalized time | exploitability (thesis / Roncero exploiter) | common bank J | J vs AMSPBH evaders |
|---|---|---|---|---|---|
| Estimator w/ RLS − Plain | +0.177 (all seeds) | −2.57 s (all seeds) | −0.103 / −0.018 | +0.145 (all seeds) | +0.035 |
| Estimator w/o RLS − Plain | +0.166 (all seeds) | −2.15 s (all seeds) | −0.015 / −0.006 | +0.096 (all seeds) | +0.076 |
| Estimator w/ RLS − Estimator w/o RLS | +0.011 | −0.42 s | **−0.088 (all seeds)** / −0.012 | +0.049 | −0.041 |
| Estimator w/ RLS − AMSPBH | +0.087 | −1.37 s (all seeds) | −0.135 / −0.077 | +0.194 (all seeds) | +0.180 (all seeds) |
| Estimator w/o RLS − AMSPBH | +0.076 (all seeds) | −0.95 s (all seeds) | −0.047 / −0.065 | +0.145 (all seeds) | +0.222 (all seeds) |
| Plain − AMSPBH | −0.090 (all seeds) | +1.20 s (all seeds) | −0.032 / −0.059 | +0.049 | +0.146 (all seeds) |

How episodes end (shares; capture / evader crash / evader exit / pursuer crash / pursuer exit / timeout):

| pursuer | against the thesis-rule exploiter | against the common bank |
|---|---|---|
| Estimator w/ RLS | 0.122 / 0.002 / 0.185 / 0.002 / 0.221 / 0.471 | 0.482 / 0.015 / 0.099 / 0.050 / 0.226 / 0.134 |
| Estimator w/o RLS | 0.052 / 0.005 / 0.164 / 0.002 / 0.211 / 0.568 | 0.440 / 0.015 / 0.092 / 0.033 / 0.240 / 0.186 |
| Plain | 0.094 / 0.005 / 0.107 / 0.021 / 0.154 / 0.621 | 0.297 / 0.020 / 0.134 / 0.022 / 0.297 / 0.234 |
| AMSPBH | 0.042 / 0.005 / 0.126 / 0.001 / 0.220 / 0.608 | 0.254 / 0.015 / 0.132 / 0.022 / 0.290 / 0.290 |

### B.1 Switch test

The horizontal bars separate the two switch directions and average the four switch times. Pursuers are ordered by their mean over both directions: highest post-switch J first, shortest (best) failure-penalized time first. The table above also averages the two directions. For AMSPBH, its own evader replaces Plain's in the switch pair.

![Post-switch J](final_results/fig1_post_switch_j.png)

![Failure-penalized time](final_results/fig2_failure_penalized_time.png)

Both estimator pursuers neutralise the second evader more often and faster than Plain and AMSPBH. Two things limit what this shows about adaptation:
- **It measures play against the second evader, not recovery from the switch.** In every variant and direction, post-switch J is within −0.023 to +0.051 of J against the second evader alone, with no switch ([RESULTS § F37](RESULTS.md#f37)). The test shows which pursuer plays the second evader better.
- **AMSPBH's switch pair contains its own family's final evader** (an AMSPBH evader from another seed), while the other three variants meet Plain's. Its advantage over Plain (+0.090) comes entirely from the F27† → plain direction.

### B.2 Exploitability

![Exploitability](final_results/fig3_exploitability.png)

Every pursuer is highly exploitable (0.69-0.83). Exploiters win mainly by surviving to the time limit (timeout 0.47-0.62 against the thesis-rule exploiter) and by making the pursuer leave the arena (0.15-0.22). Capture against exploiters is only 0.04-0.12. Estimator w/ RLS is the least exploitable under the thesis-rule exploiter. Its margin over Estimator w/o RLS (−0.088) is the only difference between the two that has the same sign on all seeds. Against the Roncero-rule exploiter the variants are close (0.715-0.792).

### B.3 Generalisation

![Generalisation](final_results/fig4_generalisation.png)

The ranking is the same on all three pools of learned evaders: Estimator w/ RLS > Estimator w/o RLS > Plain > AMSPBH. On the common bank, both estimator variants beat Plain and AMSPBH on all three seeds. The two estimator variants differ by 0.049, with mixed signs across seeds. The scripted APF evader does not separate the variants: all neutralise it in 0.955-0.976 of episodes (§ B.6).

### B.4 Against AMSPBH's own evaders

![AMSPBH evaders](final_results/fig5_amspbh_evaders.png)

Capture, evader exit and evader crash flags can co-occur; J counts their union, not the sum of their rates.

All three thesis-rule pursuers beat the AMSPBH pursuer against AMSPBH-trained evaders: J +0.146 (Plain), +0.180 (Estimator w/ RLS) and +0.222 (Estimator w/o RLS), each on all three seeds. Capture rates differ by +0.08 to +0.23.

### B.5 Against Estimator w/ RLS evaders

![Estimator w/ RLS evaders](final_results/fig6_rls_evaders.png)

Rates average the two other-seed F36 evaders per pursuer seed, then the three pursuer seeds ([RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)). J counts the union of capture, evader crash and evader exit; outcome flags can co-occur. The last column sums pursuer exit and pursuer crash.

### B.6 Against the APF evader

![APF evader](final_results/fig7_apf_evader.png)

The APF evader is Sanchez Roncero et al.'s scripted evader (§ A.5), which no pursuer trained against ([RESULTS § F37 amendment 3](RESULTS.md#f37-apf)).
- **Every pursuer neutralises it almost always.** J is 0.955-0.976, a spread of only 0.021. AMSPBH is highest; both estimator variants are 0.018-0.021 below it on all seeds.
- **Capture separates the variants a little more.** Estimator w/ RLS (0.794) and AMSPBH (0.795) are level. Estimator w/o RLS is 0.036 lower than Estimator w/ RLS (all seeds), and Plain is 0.066 below AMSPBH (all seeds).
- **The evader still fails on its own in 0.16-0.24 of episodes** (crash plus exit), so capture is the more informative measure here.
- **Scripted evaders are easy for every learned pursuer.** The differences between the variants appear only against learned evaders (§ B.3-B.5). In Sanchez Roncero et al.'s own evaluation too, AMSPBH was strongest against the APF evader.

### B.7 Final pursuers against evaders by stage

![By evader stage](final_results/fig8_by_evader_stage.png)

Each campaign's final stage-24 pursuer against its own campaign's evaders of stages 1-23 (in-campaign evaluation, mean of three seeds, bands = seed min-max; [RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)). Cross-campaign evaluation of earlier stages was not run, so the evader sets differ by campaign. Early evaders are beaten by every pursuer (J 0.93-0.99 up to stage 9). The decline starts earliest for Estimator w/ RLS (stage 13) and latest for AMSPBH, which stays at J 0.90 or more until stage 21 and then drops to 0.51 at stage 23. In the estimator campaigns the loss at stage 23 is mostly timeouts (0.50 and 0.56).

### B.8 All evader sources in one chart

![Evader sources](final_results/fig9_evader_sources.png)

J against the stage-23 evaders of each variant (Estimator w/ RLS, Estimator w/o RLS, Plain, AMSPBH; from the other two seeds, the same opponents for every pursuer of a seed) ([RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)). It combines the J bars of B.4 and B.5 with the two missing families; those sections keep their capture, timeout and exit breakdowns. Evaders from the estimator campaigns are the hardest (J 0.25-0.49); Plain and AMSPBH evaders are easier (0.53-0.84).

### B.9 Seed-averaged win matrices

In-campaign evaluation, mean of three seeds. Row p_k is the pursuer of generation k (stage 2(k−1), so p13 = the stage-24 pursuer); column e_k is the evader of generation k (stage 2k−1, so e12 = stage 23, e13 = stage 25). Cell colors show J; a dash marks an unevaluated pair. Every pair is evaluated once, when the newer of the two policies is evaluated. AMSPBH's matrix was measured under Roncero's rules (same endings, so J means the same).

![Seed-averaged win-rate matrices](final_results/winrate_combined.png)

All four matrices have the same structure: each pursuer beats the evaders before it (lower triangle) and loses to the next evader, which was trained against it (just above the diagonal). Late pursuers keep beating early evaders (J 0.94-0.96 against evaders 1-11), so the late decline is not forgetting ([RESULTS § F37](RESULTS.md#f37)). The upper triangles of the estimator campaigns are darker because their evaders are harder (§ C, point 6).

---

## C. Summary

1. **A learned opponent estimator gives a better pursuer than plain self-play and than AMSPBH.**
   - *Switch test:* Estimator w/ RLS and w/o RLS raise post-switch J by +0.177 and +0.166 over Plain and reach neutralisation 2.6 and 2.2 s sooner (all seeds).
   - *Generalisation:* on the common bank they gain +0.145 and +0.096 over Plain and +0.194 and +0.145 over AMSPBH (all seeds).
2. **Online RLS adaptation adds nothing measurable at test time.**
   - The estimator with and without RLS ties on the switch test (+0.011) and on generalisation (+0.049, mixed).
   - Freezing RLS at evaluation changes nothing (within ±0.013), and switching RLS on at evaluation for a pursuer trained without it changes nothing either (within ±0.019) (D8).
   - What training with RLS does change is the policy: it is the least exploitable under the thesis-rule exploiter (−0.088 vs no RLS, all seeds).
3. **The quality of the prediction matters more than how the readout adapts.**
   - Swapping in a better-trained estimator at test time raises J by 0.03-0.07 without retraining (D2).
   - Offline, readout rules move prediction error by at most 0.01, while data and architecture move it by 0.02-0.04 (D2, D7).
   - A GRU estimator that predicts better offline gives a worse pursuer in closed loop (D2).
4. **No pursuer is robust to a dedicated exploiter.**
   - Exploitability is 0.69-0.83. Exploiters win by surviving until the time limit and by driving the pursuer out of the arena.
   - Capture against them is 0.04-0.12.
   - As evaders improve within a campaign, the pursuer's exits and the timeouts grow together (D4).
5. **A scripted evader does not separate the variants.** Against Roncero's APF evader every pursuer reaches J 0.955-0.976; AMSPBH is highest and Estimator w/ RLS matches it on capture (0.794 vs 0.795). The estimators' advantage shows against learned evaders.
6. **Estimator campaigns breed harder evaders.**
   - Against stage-23 evaders, every pursuer has J 0.20-0.51 against evaders from the estimator campaigns and 0.57-0.85 against Plain and AMSPBH evaders ([RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)).
   - Hence in-campaign win rates cannot rank variants (Plain's in-campaign J is the highest because its evaders are weakest), and leave-own-campaign-out pools favour variants whose own evaders are hard. The common bank removes this.
7. **The thesis rules vs Roncero's rules (Plain vs AMSPBH, no estimator):**
   - Plain generalises better against learned evaders: common bank +0.049, and +0.146 against AMSPBH's own evaders on all seeds.
   - It does worse on the switch test (−0.090, all seeds), where AMSPBH meets its own family's evader.
   - Both are about equally exploitable.

---

## D. Ablation studies

### D1. OPEN's evader prediction network vs our predictor

Offline, on the recordings used to train our estimator; the predictor is fed its own inputs at every step of the recorded episodes ([RESULTS § F41](RESULTS.md#f41)). Errors: evader position 1 / 5 / 10 steps ahead (m), and the evader's velocity change over 10 steps (m/s).

| predictor | position, 1 step | position, 5 steps | position, 10 steps | velocity change | velocity change, F27† evaders |
|---|---|---|---|---|---|
| constant velocity | 0.0008 | 0.0153 | 0.0579 | 0.550 | 0.615 |
| OPEN EPN, K = 5 (as published) | 0.0215 | 0.0254 | — | — | — |
| OPEN EPN, K = 11 | 0.0274 | 0.0206 | 0.0395 | 0.509 | 0.567 |
| OPEN EPN, K = 11, normalised inputs | 0.0156 | 0.0126 | 0.0277 | 0.342 | 0.379 |
| our MLP, fixed / RLS | 0.0004 / 0.0004 | 0.0045 / 0.0040 | 0.0160 / 0.0143 | 0.160 / 0.149 | 0.194 / 0.193 |
| our GRU (capped), fixed / RLS | 0.0004 / 0.0004 | 0.0042 / 0.0040 | 0.0146 / 0.0139 | 0.150 / 0.146 | 0.194 / 0.196 |

- **Our estimators predict 3-4x better than the EPN replica at every horizon.**
- **As published, the EPN is worse than constant velocity 1 and 5 steps ahead.** It regresses the evader's absolute position, which puts a floor of about 1-2 cm on its error.
- **Caveat:** the replica was trained offline for 40 epochs and had not converged, whereas OPEN trains it online over the whole RL run.

### D2. Estimator types: GRU vs MLP vs other estimators

**Offline prediction error** (mean |error| of the evader's velocity change over 0.2 s, m/s; test set = seed-200 Plain and AMSPBH evaders plus the F27† final evaders; [RESULTS § F34/F38](RESULTS.md#f38)):

| estimator | test, fixed / RLS | F27† evaders, fixed / RLS |
|---|---|---|
| zero prediction | 0.551 | — |
| finite-difference persistence | 0.198 | — |
| earlier estimator (trained under earlier rules) | 0.205 / 0.187 | — / 0.231 |
| **MLP, 1.5M samples (used by both estimator variants)** | 0.160 / 0.150 | 0.194 / 0.193 |
| MLP, all 6.9M samples ("full") | 0.129 / 0.126 | 0.166 / 0.168 |
| GRU, all samples | 0.116 / 0.114 | 0.153 / 0.155 |
| GRU, 1.5M samples (used by the GRU variant) | 0.150 / 0.146 | 0.194 / 0.196 |

- **The amount of data matters more than the network.** Removing the 1.5M-sample cap lowers the MLP's error by 16 %. At equal data the GRU is only 6 % better with a fixed readout, 3 % with RLS, and equal on the F27† evaders.
- **RLS lowers error by only 0.002-0.010 once the basis is good.**

**Closed loop** (stage-24 pursuers, same tests as § B; [stage-23 re-analysis](RESULTS.md#final-s23)):

| pursuer | post-switch J | failure-penalized time (s) | exploitability (thesis / Roncero exploiter) | final set J | cross bank J | common bank J |
|---|---|---|---|---|---|---|
| Estimator w/o RLS (MLP, 1.5M) | 0.641 | 7.31 | 0.780 / 0.727 | 0.649 | 0.552 | 0.546 |
| GRU estimator, readout fixed | 0.440 | 9.37 | 0.765 / 0.735 | 0.511 | 0.440 | 0.435 |
| Estimator w/o RLS, full MLP swapped in at test | 0.680 | 6.86 | 0.738 / 0.729 | 0.695 | 0.581 | 0.574 |
| Estimator w/ RLS (MLP, 1.5M) | 0.652 | 6.88 | 0.692 / 0.715 | 0.662 | 0.594 | 0.595 |
| Estimator w/ RLS, full MLP swapped in at test | 0.719 | 6.06 | 0.677 / 0.690 | 0.708 | 0.636 | 0.635 |

- **The GRU's offline edge does not carry over.**
  - Its pursuers are worse than the MLP's on every test: final set −0.138 and cross bank −0.112, both on all seeds.
  - Its campaigns collapse late: from stage 14 the pursuer neutralises its newest evader in only 0.24 of episodes, and timeouts reach 0.66.
  - Its evaders are about as hard as the MLP campaign's, so the collapse is a weaker pursuer, not harder opponents.
  - The registered head-to-head that picked the MLP for the RLS variant (score 0.635 vs 0.465) used F37's original final set (stage-23 and stage-25 evaders) ([RESULTS § F39](RESULTS.md#f39)).
- **A better estimate at test time helps without retraining.**
  - The full-data MLP raises the RLS variant's J by +0.039 to +0.066 on every J measure, on all seeds; the switch-test time drops by 0.83 s.
  - It raises the fixed variant's J by +0.03 to +0.05.

### D3. Hedge uniform-floor ablation (γ)

Hedge's opponent probabilities are mixed with uniform: p = (1 − γ) · Hedge + γ · uniform, shared by both roles. Everything else is the Estimator w/ RLS setup; γ = 0.7 is the Estimator w/ RLS campaign itself, and γ = 1.0 is plain uniform sampling over the pool. Three seeds per γ ([RESULTS § D4](RESULTS.md#d4)).

**Screen.** Each stage-24 pursuer against the same 12 evaders (AMSPBH and Plain, 3 seeds, stages 23 and 25):

![Hedge floor screen](final_results/fig10_hedge_floor_screen.png)

| γ | AMSPBH evaders J | Plain evaders J | both (per seed s0 / s100 / s200) | capture | pursuer exit |
|---|---|---|---|---|---|
| 0.0 (Hedge only) | 0.583 | 0.603 | 0.593 (0.789 / 0.644 / 0.346) | 0.410 | 0.189 |
| 0.3 | 0.770 | 0.570 | 0.670 (0.692 / 0.698 / 0.621) | 0.496 | 0.172 |
| 0.5 | 0.806 | 0.693 | 0.749 (0.725 / 0.743 / 0.780) | 0.608 | 0.163 |
| 0.7 (Estimator w/ RLS) | 0.780 | 0.749 | 0.765 (0.728 / 0.794 / 0.772) | 0.651 | 0.143 |
| 1.0 (uniform) | **0.825** | **0.914** | **0.870** (0.897 / 0.887 / 0.824) | **0.804** | **0.110** |

- **More uniform sampling gives better pursuers against these evaders, and fully uniform is best:** +0.105 over γ = 0.7, higher on all three seeds. The gain is in captures, not in evader self-failures.
- **Hedge alone (γ = 0.0) is unstable:** one seed collapses (0.346).
- **Uniform campaigns breed weaker evaders:** their pursuers beat their own campaign's latest evader in 0.86 of episodes, against 0.36-0.39 for γ = 0.3-0.7.

**Full test protocol (γ = 0.7 vs 1.0).** *Running (started 2026-12-10 13:48, about 3 h): the γ = 1.0 pursuers through every test of § A.5, with their own exploiters ([plan F37 amendment 4](RESEARCH_PLAN.md#f37)). Registered prediction: uniform beats γ = 0.7 on common-bank J on all three seeds.*

### D4. Full win-rate study of the Estimator w/ RLS campaign

All RL pursuers of the three seeds against each evader generation (episodes pooled over seeds; outcome flags can co-occur, so a row may sum above 100 %; [RESULTS § F36 post-hoc](RESULTS.md#f36-matrix-posthoc)). The seed-averaged matrix is in § B.9.

| evader stage | capture | pursuer exit | pursuer crash | timeout | evader exit | evader crash |
|---:|---:|---:|---:|---:|---:|---:|
| E1 | 80.0 % | 2.4 % | 0.4 % | 0.0 % | 17.4 % | 0.5 % |
| E5 | 90.2 % | 0.6 % | 0.5 % | 6.9 % | 1.6 % | 0.2 % |
| E9 | 75.7 % | 8.7 % | 2.3 % | 8.3 % | 4.3 % | 1.0 % |
| E13 | 41.7 % | 21.1 % | 2.1 % | 19.4 % | 14.9 % | 1.2 % |
| E17 | 19.6 % | 29.0 % | 1.0 % | 38.8 % | 11.0 % | 0.9 % |
| E21 | 12.4 % | 39.4 % | 0.4 % | 34.0 % | 13.5 % | 0.5 % |
| E23 | 10.5 % | 39.1 % | 0.6 % | 40.1 % | 9.4 % | 0.5 % |
| E25 | 5.0 % | 43.3 % | 0.5 % | 40.5 % | 10.4 % | 0.5 % |

- **Later evaders are much harder.** Capture falls from 80-90 % against early evaders to 5 % against the last. Failures shift to the pursuer leaving the arena (2.4 % → 43.3 %) and to timeouts (0 → 40.5 %).
- **Each new generation beats its predecessor.** Each new evader beats the pursuer it trained against: J falls to 4-7 % capture from E19 on. Each new pursuer recovers part of that against the previous evader (P24 vs E23: 53.9 % capture).
- **Evaders speed up; the pursuer plateaus.**
  - Pursuer speed rises from 1.15 m/s (against E1) to about 1.7 m/s by E11 and then stays there.
  - Evader speed (1.0 → 1.5 m/s) and flee alignment (−0.11 → 0.56) keep rising.
- **The thesis rules give the evader no reward for the pursuer's exit.** The rise in pursuer exits therefore comes from harder evaders interacting with the pursuer's behaviour; it is not evidence of evaders deliberately driving the pursuer out.

### D5. Removing the evader's velocity from the observation (†: earlier thesis rules)

All results in this ablation are **pre-final-rules**:
- *A3b / A3d:* trained against a fixed pool of evaders (uniform sampling, 150M frames), not in self-play.
- *F4:* self-play under the reference papers' protocol (9 x 300M), with sensor noise.
- *Pursuers:* the reference M0 observes the evader's true velocity; the others see only positions ([RESULTS § A3b](RESULTS.md#a3b), [§ A3d](RESULTS.md#a3d), [§ F4](RESULTS.md#f4)).

| pursuer (fixed pool, noise-free training) | J, training pool | J, held-out RL evaders | J, exploiters* |
|---|---|---|---|
| M0: true evader velocity observed | 0.650 | 0.473 | 0.309 |
| no velocity, nothing added | 0.289 | 0.296 | 0.374 |
| no velocity + finite-difference acceleration | 0.378 | 0.215 | 0.268 |
| no velocity + learned acceleration | 0.303 | 0.269 | 0.233 |
| velocity estimated by an EMA filter (noisy eval) | 0.383 | 0.222 | 0.158 |
| velocity estimated by a learned estimator (noisy eval) | 0.402 | 0.254 | 0.195 |

\* Exploiters were trained against M0 seed 0.

- **Without the evader's velocity every pursuer is weak** (training-pool J about 0.29 vs 0.65).
- **An estimated velocity helps only partly.** It recovers training-pool J to 0.38-0.43, but not on held-out evaders.
- **Learned vs filtered velocity, offline.** The learned velocity estimate is 35-50 % more accurate than the tuned EMA filter under 2 cm position noise (0.23-0.29 vs 0.44 m/s). Raw differencing is useless under noise (3.2 m/s).
- **In self-play with noise and no true velocity (F4†, 3 seeds),** learned estimators beat the EMA filter:
  - against other campaigns' evaders: +0.196;
  - against fixed exploiters: +0.441.
  - But they are more exploitable by fresh exploiters (0.872 vs 0.675), mainly through pursuer crashes, a failure mode of the earlier rules.

### D6. Estimator error across training stages

In-training prediction error of the estimator, logged during each pursuer stage. Mean of the last 10 logged values per stage, then over seeds. It is a running per-environment average of the error norm, comparable across variants and stages but not with the offline errors of D1/D2 ([RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)).

| variant | P0 | P2 | P4 | P6 | P8 | P10 | P12 | P14 | P16 | P18 | P20 | P22 | P24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Estimator w/o RLS (MLP) | 0.311 | 0.151 | 0.165 | 0.168 | 0.195 | 0.238 | 0.237 | 0.244 | 0.252 | 0.276 | 0.313 | 0.289 | 0.290 |
| Estimator w/ RLS (MLP) | 0.261 | 0.135 | 0.131 | 0.156 | 0.197 | 0.240 | 0.248 | 0.263 | 0.248 | 0.254 | 0.245 | 0.265 | 0.276 |
| GRU estimator | 0.309 | 0.122 | 0.131 | 0.119 | 0.170 | 0.208 | 0.225 | 0.200 | 0.205 | 0.203 | 0.189 | 0.178 | 0.179 |

![Estimator error by pursuer stage](F35_F36_estimator_error_by_stage.png)

Lines: mean of three seeds for the two MLP variants; bands: seed min-max, not confidence intervals. The GRU is in the table only.

- **Error roughly doubles as the evaders improve.** After the scripted stage P0, error falls to 0.12-0.15 at P2 and roughly doubles by the last stages for both MLP variants.
- **The cause is distribution shift.** The estimator was trained on evaders from Plain and AMSPBH self-play, so the harder late evaders of the estimator campaigns are outside its training data.
- **RLS does not stop the growth.** With RLS, error is only slightly lower in the late stages (0.276 vs 0.290 at P24).
- **The GRU stays lower (0.18 at P24), yet its pursuer is the weakest (D2).**

### D7. Readout adaptation rules

Offline, on the learned basis ([RESULTS § F40](RESULTS.md#f40)). Rules:
- fixed readout;
- RLS;
- a Kalman filter (as in Neural-Fly);
- Bayesian readout with online changepoint detection (as in ALPaCA/MOCA);
- a multiple-model bank over per-evader readouts.

Test error (m/s):

| basis | fixed | RLS | Kalman filter | changepoint | bank | bank on F27† evaders (RLS) |
|---|---|---|---|---|---|---|
| MLP | 0.160 | 0.150 | 0.149 | 0.149 | 0.152 | 0.188 (0.193) |
| GRU (capped) | 0.150 | 0.146 | 0.146 | 0.146 | 0.147 | 0.191 (0.196) |

Error around an evader switch (MLP; the switch pair includes the F27† final evader):

| direction, window | fixed | RLS | Kalman filter | changepoint | bank |
|---|---|---|---|---|---|
| F27† → plain, 50 steps before | 0.183 | 0.180 | 0.178 | 0.177 | 0.171 |
| F27† → plain, 0-25 steps after | 0.266 | 0.266 | 0.265 | 0.263 | 0.260 |
| plain → F27†, 50 steps before | 0.172 | 0.161 | 0.160 | 0.160 | 0.164 |
| plain → F27†, 0-25 steps after | 0.235 | 0.241 | 0.242 | 0.240 | 0.233 |

- **All adaptive rules land within 0.003 of each other** on steady evaders, about 0.01 below the fixed readout.
- **A switch raises error by 40-50 % for every rule, and no rule removes the jump.**
- **Adaptive rules start worse after a switch.** After plain → F27†, RLS, Kalman and changepoint are worse than the fixed readout in the first 0.5 s, because they start from the readout fitted to the first evader.
- **The bank is the only rule with a consistent edge, and it is small** (best or near-best in 6 of 8 switch windows, by 0.002-0.012).
- **The basis decides prediction quality, not the readout rule.**

### D8. RLS live at evaluation

Same stage-24 pursuers; only the evaluation-time readout changes ([RESULTS § F37](RESULTS.md#f37), [stage-23 re-analysis](RESULTS.md#final-s23)).

| pursuer, readout at evaluation | post-switch J | failure-penalized time (s) | exploitability (thesis / Roncero exploiter) | final set J | cross bank J | common bank J |
|---|---|---|---|---|---|---|
| Estimator w/ RLS, RLS live (as trained) | 0.652 | 6.88 | 0.692 / 0.715 | 0.662 | 0.594 | 0.595 |
| Estimator w/ RLS, RLS frozen | 0.654 | 6.82 | 0.698 / 0.728 | 0.662 | 0.595 | 0.597 |
| Estimator w/o RLS, fixed (as trained) | 0.641 | 7.31 | 0.780 / 0.727 | 0.649 | 0.552 | 0.546 |
| Estimator w/o RLS, RLS live | 0.640 | 7.40 | 0.777 / 0.708 | 0.655 | 0.552 | 0.547 |

- **Switching RLS on or off at evaluation changes nothing.** All differences are within ±0.019 J and 0.1 s.
- **Training with RLS and running it at test time are different effects.** Estimator w/ RLS with RLS frozen still beats Estimator w/o RLS with RLS live on thesis-rule exploitability (0.698 vs 0.777). What RLS changed is the policy learned in training, not the information available at test time.
- **The same holds in the earlier experiments (†):** live minus frozen post-switch J was +0.009 (F14), +0.004 (F17) and +0.005 (F24) ([RESULTS § F14](RESULTS.md#f14), [§ F17](RESULTS.md#f17-roncero-acc), [§ F24](RESULTS.md#f24)).
- **The one exception (†):** RLS beat the frozen readout under 2 cm / 8 cm/s sensor noise on a fixed pool (+0.09 training pool, +0.24 exploiters; [RESULTS § A3c](RESULTS.md#a3c)). The final experiments are noise-free.

---

## E. Scope and relation to the reference papers

**Scope.**
- *Evaluation conditions:* simulation only, capture radius 0.10 m, stage-24 pursuers only, three seeds per variant.
- *Exploitability:* measured with one exploiter per pursuer and rule.
- *Generalisation pools:* use stage-23 evaders (post-hoc choice; F37 registered stages 23 + 25, and every ranking is the same under both, [RESULTS § F37](RESULTS.md#f37)).
- *Earlier rules:* the switch test and the final set include evaders trained under earlier thesis rules (†).
- *Noise:* the estimator results hold for noise-free observations; sensor noise was studied only under the earlier rules (D5, D8).

**Relation to the reference papers** (mechanisms compared, not raw numbers: arenas, metrics and simulators differ; [RESULTS, relation to the reference papers](RESULTS.md#refs)).

| reference paper | its claim or setting | what this thesis shows |
|---|---|---|
| Sanchez Roncero et al. 2026 (AMSPBH) | Hedge self-play with a memoryless pursuer observing opponent position + velocity; lists online adaptation and recurrent policies as future work | Reimplemented as the AMSPBH baseline under its own rules. Adding a learned opponent estimator gives a better pursuer: common bank +0.145 to +0.194, and +0.180 to +0.222 against AMSPBH's own evaders, all seeds. Online adaptation (RLS) and a recurrent estimator (GRU) do not add to it (D2, D8). |
| Tang et al. 2026 (AgilePE) | gives the pursuer a temporal window of opponent state; PFSP self-play | Our estimator also reads a 0.2 s window but compresses it into a predicted velocity change; it predicts 3-4x better than OPEN's evader predictor (D1). Not compared with AgilePE's policy directly. |
| Gavin & Bronz 2026 | 3v1 net capture; pursuer observes opponent position + velocity; trajectory prediction out of scope | Not comparable setting (1v1 here). Our results speak to the trajectory-prediction question they leave open: prediction helps, online adaptation of the predictor does not. |
| All three | real-world flights (Roncero, AgilePE) | Not part of these results. |
