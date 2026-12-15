# Final results: learned opponent models for quadrotor pursuit-evasion self-play

Status 2026-12-15 KST. Every number comes from [RESULTS.md](RESULTS.md), the only source of numbers; each section links its source. Figures: `final_results/`, made by `scripts/experiments/thesis/final_results_figs.py`. The research question is RQ2: does a learned opponent model, with or without online adaptation, give a better pursuer?

## Contents

- [A. Front matter](#a-front-matter): the game, rules, pursuer variants, tests
- [B. Main results](#b-main-results): main table, charts, win matrices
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

### A.3 Self-play training

Alternating self-play, 26 stages x 50M frames:
- **Stages:** pursuer stages 0, 2, ..., 24 and evader stages 1, 3, ..., 25.
- **Learner:** PPO with 4096 parallel environments, GAE cut at truncations, each stage warm-started from the previous policy of the same role.
- **Opponents:** frozen. The three primary thesis arms use uniform sampling on both roles (γ = 1.0); their Hedge γ = 0.7 counterparts are in ablation D3. AMSPBH and the other historical campaigns use Roncero's Hedge sampler (γ = 0.7, η = 2). Training stages 0 and 1 use scripted opponents.
- **Seeds:** three per variant (0 / 100 / 200).
- **Evaluated policy:** the final **stage-24 pursuer**.
- **Reproducibility:** a rerun of the F39 fixed-GRU Hedge campaigns reproduced all 78 checkpoints exactly given the seed ([RESULTS § F39](RESULTS.md#f39)); the D6 campaigns have not been rerun.

### A.4 Pursuer variants

| name in this document | campaign | sampling | rules | what the pursuer gets on top of the plain observation |
|---|---|---|---|---|
| **Estimator w/ RLS (uniform)** | D4, F36 setup | uniform (γ = 1.0) | thesis | learned opponent estimator; its linear readout is adapted online by recursive least squares (RLS) in training and testing |
| **Estimator w/o RLS (uniform)** | D5, F35 setup | uniform (γ = 1.0) | thesis | the same learned estimator with the readout fixed (no online adaptation) |
| **Plain (uniform)** | D5, F33 setup | uniform (γ = 1.0) | thesis | nothing |
| **AMSPBH** | F25 | Hedge (γ = 0.7) | Roncero's | nothing; our reimplementation of Sanchez Roncero et al.'s method (Roncero's rules + Hedge self-play) |
| Hedge counterparts (ablation D3) | F36 / F35 / F33 | Hedge (γ = 0.7) | thesis | the same three thesis setups as the primary arms, with Hedge sampling |
| GRU estimator (ablation D2) | F39 | Hedge (γ = 0.7) | thesis | a GRU-based estimator, readout fixed |
| GRU estimator + RLS (follow-up D2) | D6 | uniform (γ = 1.0) | thesis | capped GRU estimator with its tuned readout adapted online in training and testing |

**The estimator** (F34; [RESULTS § F34/F38](RESULTS.md#f38)):
- *Input:* the last 10 steps (0.2 s) of [relative position, relative velocity, own velocity].
- *Output:* a prediction of the evader's velocity change over the next 10 steps, appended to the pursuer's observation.
- *Structure:* an MLP basis (32 features) with a linear readout.
- *Training:* offline, on recorded self-play of Plain and AMSPBH pursuers against Plain and AMSPBH evaders, with the data capped at 1.5M samples.
- *RLS:* forgetting factor 0.999, initial covariance 0.01, reset every episode.

![F34 MLP estimator validation loss](final_results/fig13_estimator_validation_loss.png)

Validation MSE is the mean squared 3D velocity-change error. The curves show the shared readout and the per-opponent training heads; training-set loss was not saved. The values come from the F34 estimator checkpoint.

In the estimator campaigns the evader trains against frozen pursuers that use the same estimator; the evaders themselves always get the plain observation.

**Evader-family differences: estimator training set vs. final set**

| Family | Estimator-training use | Final-set use | Rule / opponent setup | Sampling |
|---|---|---|---|---|
| **F23** | None | Stage-23 evaders | Earlier **V3** rules with a boundary-proximity penalty | Uniform unintentionally, despite Hedge registration |
| **F24** | None | Stage-23 evaders | **V3b**: V3 with the boundary margin reduced from 0.5 m to 0.3 m | Hedge |
| **Luring** | None for the basis; F34 test recordings include the three stage-25 evaders | Stage-23 evaders | **V4**: V3 with the dense boundary reward penalty removed | Hedge |
| **F25 AMSPBH** | Stages 1, 5, 9, 13, 17 and 21 from seeds 0 and 100 | Stage-23 evaders from all three seeds | **Roncero rules**, 2.2 m ceiling, 15 s horizon | Hedge |
| **F33 Plain** | Stages 1, 5, 9, 13, 17 and 21 from seeds 0 and 100 | Not in the registered historical final set | Final **V7** thesis rules | Hedge |

- **F25 is the only family directly shared by both sets.** Its estimator-training data uses earlier stages and only seeds 0 and 100; the final set uses stage-23 evaders from all three seeds.
- **F33 is training-only in this comparison.** F34 did not train on F33 stages 23 or 25, and F33 is not a source campaign in the historical final set.
- **F23, F24 and Luring are final-set-only families.** F23 used V3 rules and uniform sampling; F24 changed to V3b with Hedge and a 0.3 m boundary margin; Luring removed the dense boundary penalty entirely while retaining Hedge.
- **Luring is also part of F34's test pool only for its stage-25 evaders.** F34 explicitly held out stages 23 and 25 from basis fitting, but used seed-200 policies plus the three Luring final evaders for test scoring.
- **The rule families differ materially.** F25 uses Roncero rules. F33 uses final V7 rules. F23, F24 and Luring use older V3, V3b and V4 rules, respectively.

### A.5 Tests

Policies marked **†** in this document were trained under earlier thesis rules (V3 / V3b / V4, before the final rules). They appear only as fixed test opponents or in the labelled ablation D5.

**1. Switch test (adaptation to a new opponent).**
- *Setup:* each episode starts against one evader, and at 0.5, 1.0, 1.5 or 2.0 s the evader is swapped for a different one. The evader policy changes mid-episode; the drone and its state stay the same.
- *Pair:* the Luring† final evader (stage 25) and a plain-campaign final evader (Plain's for Plain and the estimator arms, AMSPBH's for AMSPBH), both from the next seed.
- *Directions:* both (Luring† → plain, plain → Luring†), at least 2048 episodes per run.
- **Post-switch J:** J over the episodes still running at the switch.
- **Failure-penalized time:** among the same episodes, the time from the switch to neutralisation. Episodes that are never neutralised count the remaining horizon (15 s minus the switch time). Lower is better.
- *Averaging:* both metrics are averaged over switch times, then over directions, then over seeds.

**2. Exploitability (worst-case robustness).**
- A fresh evader (the exploiter) is trained by PPO for 100M frames against the frozen stage-24 pursuer, once under the thesis rules and once under Roncero's rules.
- **Exploitability = 1 - J** of the pursuer against its exploiter. Lower is better.
- One exploiter per pursuer and rule, so this is an empirical bound, not an exact best response.

**3. Generalisation (unseen learned evaders), all with stage-23 evaders.**
- **Final set:** unchanged: stage-23 evaders from F23†, F24†, Luring† and F25 (AMSPBH); a Hedge-trained pursuer excludes its own campaign.
- **Cross-variant bank (F37 amendment 5; evaluated):** for a pursuer from uniform-trained arm *A*, use F25 AMSPBH evaders plus every stage-23 evader from the other two uniform-trained arms, across all three seeds. This gives 9 opponents per pursuer: three F25 evaders and six evaders from the other arms. Give equal weight to each seed-specific source campaign. The bank is arm-specific; exclude all evaders from the pursuer's own variant.
- **Cross-seed bank (F37 amendment 5; evaluated):** for a pursuer from arm *A* and seed *s*, use that same arm's stage-23 evaders from the other two seeds. This gives two opponents per pursuer; the bank is specific to the pursuer's arm and seed, not shared across arms.
- **D6 follow-up banks:** GRU + RLS cross-variant uses 12 evaders: three F25 and all nine from the three existing uniform arms. Its cross-seed bank uses the other two D6 evaders. Both are arm-specific; they are not matched cross-arm comparisons ([RESULTS § D6](RESULTS.md#d6-uniform-gru-rls)).
- **Legacy F37 pools:** historical “cross bank” and “common bank” values in [RESULTS.md](RESULTS.md) use the old F37 pools: cross bank = F25/F33/F35/F36/F39, with a Hedge-trained pursuer excluding its own campaign; common bank = the same 10 other-seed opponents from those five families. These values are not results for the new cross-variant or cross-seed banks.
- **Evaluation complete:** 99 unique matchups (81 cross-variant, 18 cross-seed); 27 existing F25 matchups were reused and 72 were newly evaluated. Results: [F37 amendment 5](RESULTS.md#f37-uniform-banks).
- **AMSPBH extension (F37 amendment 6; evaluated):** F25 is AMSPBH's own variant, so its cross-variant bank excludes F25 evaders and uses all 9 stage-23 evaders from the three uniform-trained arms. Its cross-seed bank uses the other two F25 seeds.
- **Evaluation complete:** 132 unique bank matchups total: 99 from amendment 5 and 33 for AMSPBH (27 newly evaluated cross-variant matchups and 6 cross-seed matchups reused from existing F37 records). All met the 2,048-episode minimum. Results: [F37 amendment 6](RESULTS.md#f37-amendment-6).
- **AMSPBH evaders:** the AMSPBH stage-23 evaders of the other two seeds. The AMSPBH pursuer never meets its own campaign's evaders.
- **Estimator w/ RLS evaders:** the F36 stage-23 evaders of the other two seeds, the same opponents for every pursuer of a seed. These evaders use plain observations; they were trained against pursuers with the estimator and RLS.
- **APF evader:** the scripted artificial-potential-field evader of Sanchez Roncero et al. (2026, Sec. IV-B c), which no policy ever trained against.
  - *Behaviour:* it is repelled by the pursuer and by every arena face (k = 0.5, α = 2, active within 4 m, bounds inset 0.25 m) and flies along the summed field at 1.5 m/s.
  - *Deviations from the paper:* our Crazyflie model tracks the field as a position target 0.5 s ahead, without the velocity feed-forward, and holds a constant heading. As specified, it crashed or left the arena by itself in 46 % of episodes in a smoke test: velocity tracking, plus yaw flips whenever the field turned, cost the low thrust-to-weight drone its lift. With both changes it fails on its own about as often as our tuned scripted flee evader (evader crash 0.112, exit 0.071 vs 0.105 / 0.038 in the smoke test).
  - *Caveat:* evader crashes and exits count as neutralisations, so its capture rate is reported next to the neutralisation rate.
- *Weighting:* the final set and legacy F37 pools use their registered source-campaign weighting. The new banks weight each seed-specific source campaign equally, then average over the three pursuer seeds.

All evaluations run in the thesis environment at 0.10 m. The thesis rules and Roncero's rules share the arena, endings and horizon, so J means the same under both.

---

## B. Main results

Stage-24 pursuers, mean of three seeds. The three thesis arms use uniform sampling on both roles; AMSPBH remains the Hedge-trained Roncero baseline. Hedge γ = 0.7 versions of the thesis arms are reported as ablations in D3 ([RESULTS § F37](RESULTS.md#f37), [stage-23 re-analysis](RESULTS.md#final-s23), [D5](RESULTS.md#d5-uniform-v1-b2)). The final-set results remain shared across arms. Cross-variant and cross-seed results are shown for all four pursuers; each bank is specific to the pursuer arm and does not support matched cross-arm comparisons. Historical legacy F37 pool values remain in [RESULTS.md](RESULTS.md#f37).

In the charts, bars show the three-seed mean; whiskers show the seed min-max range.

| test | measure | Estimator w/ RLS (uniform) | Estimator w/o RLS (uniform) | Plain (uniform) | AMSPBH |
|---|---|---|---|---|---|
| Switch | post-switch J ↑ | **0.817** | 0.691 | 0.485 | 0.566 |
| Switch | post-switch capture rate ↑ | **0.740** | 0.587 | 0.311 | 0.358 |
| Switch | failure-penalized time (s) ↓ | **4.32** | 6.27 | 9.09 | 8.26 |
| Exploitability | thesis-rule exploiter ↓ | 0.737 | **0.725** | 0.821 | 0.827 |
| Exploitability | AMSPBH-rule exploiter ↓ | **0.716** | **0.716** | 0.880 | 0.792 |
| Generalisation | final set J ↑ | **0.771** | 0.699 | 0.570 | 0.531 |
| Generalisation | cross-variant bank J ↑ | **0.848** | 0.735 | 0.461 | 0.455 |
| Generalisation | cross-seed bank J ↑ | **0.757** | 0.549 | 0.634 | 0.615 |
| AMSPBH evaders | J ↑ | 0.797 | **0.875** | 0.690 | 0.615 |
| AMSPBH evaders | capture rate ↑ | 0.723 | **0.782** | 0.598 | 0.504 |
| APF evader | J ↑ | 0.957 | 0.945 | 0.970 | **0.976** |
| APF evader | capture rate ↑ | 0.785 | 0.763 | 0.791 | **0.795** |

Main differences, with "(all seeds)" when the difference has the same sign on all three seeds. Cross-arm differences on the new banks are omitted because each arm has a different opponent set.

| comparison | post-switch J | failure-penalized time | exploitability (thesis / AMSPBH-rule exploiter) |
|---|---|---|---|
| Estimator w/ RLS − Plain (uniform) | +0.331 (all seeds) | −4.77 s (all seeds) | −0.084 (mixed) / −0.163 (all seeds) |
| Estimator w/o RLS − Plain (uniform) | +0.206 (mixed) | −2.83 s (mixed) | −0.096 (mixed) / −0.163 (all seeds) |
| Estimator w/ RLS − Estimator w/o RLS (uniform) | +0.125 (mixed) | −1.95 s (all seeds) | +0.012 (mixed) / +0.000 (mixed) |
| Estimator w/ RLS − AMSPBH | +0.251 (all seeds) | −3.94 s (all seeds) | −0.090 (mixed) / −0.076 (all seeds) |
| Estimator w/o RLS − AMSPBH | +0.126 (all seeds) | −1.99 s (all seeds) | −0.102 (all seeds) / −0.076 (mixed) |
| Plain (uniform) − AMSPBH | −0.080 (mixed) | +0.84 s (mixed) | −0.006 (mixed) / +0.087 (all seeds) |

Paired differences are within seed; “all seeds” means the sign is the same in all three, and “mixed” means it is not. The following outcome shares are from the legacy F37 common bank (capture / evader crash / evader exit / pursuer crash / pursuer exit / timeout):

| pursuer | legacy common-bank outcomes |
|---|---|
| Estimator w/ RLS (uniform) | 0.598 / 0.017 / 0.064 / 0.029 / 0.257 / 0.039 |
| Estimator w/o RLS (uniform) | 0.482 / 0.023 / 0.080 / 0.042 / 0.282 / 0.097 |
| Plain (uniform) | 0.340 / 0.015 / 0.108 / 0.029 / 0.389 / 0.124 |
| AMSPBH | 0.254 / 0.015 / 0.132 / 0.022 / 0.290 / 0.290 |

### B.1 Switch test

The horizontal bars separate the two switch directions and average the four switch times. Pursuers are ordered by their mean over both directions: highest post-switch J first, shortest (best) failure-penalized time first. The table above also averages the two directions. For AMSPBH, its own evader replaces Plain's in the switch pair.

![Post-switch J](final_results/fig1_post_switch_j.png)

![Failure-penalized time](final_results/fig2_failure_penalized_time.png)

The RLS uniform arm has the highest mean post-switch J (0.817); both estimator arms exceed uniform Plain and AMSPBH in the means. Only the RLS arm's advantage over Plain has a consistent sign across all seeds. Two things limit what this says about adaptation:
- **It measures play against the second evader, not recovery from the switch.** The score combines matchup strength with any response to the mid-episode change, so it is not an isolated measure of adaptation.
- **AMSPBH's switch pair contains its own family's final evader** (an AMSPBH evader from another seed), while the other three variants meet Plain's.

### B.2 Exploitability

![Exploitability](final_results/fig3_exploitability.png)

Every pursuer remains exploitable: values range from 0.716 to 0.880. The two estimator arms are close under both exploiter rules; the RLS arm's lower mean under the thesis-rule exploiter is not consistent across seeds. Uniform Plain is especially exploitable under the AMSPBH-rule exploiter (0.880).

### B.3 Generalisation

![Generalisation on the final set, current cross-variant and cross-seed banks, and APF evader](final_results/fig4_generalisation.png)

The final-set scores are directly comparable because every pursuer faces the same benchmark set; both estimator arms beat Plain and AMSPBH on that set. The cross-variant and cross-seed banks are arm-specific, so their means are descriptive per-arm scores, not matched comparisons between pursuer variants. AMSPBH's cross-variant bank excludes its own F25 evaders and uses the three uniform-arm variants; its cross-seed bank uses the other two F25 seeds. See [RESULTS § F37 amendment 5](RESULTS.md#f37-uniform-banks) and [amendment 6](RESULTS.md#f37-amendment-6) for seed values and episode counts. The fourth column is the scripted APF evader described in § B.6; it is separate from the learned evader banks.

### B.4 Against AMSPBH's own evaders

![AMSPBH evaders](final_results/fig5_amspbh_evaders.png)

The last column sums evader exit and crash event rates. Flags can co-occur; J counts the union of capture, exit and crash, not the sum of their rates.

Estimator w/o RLS (uniform) has the highest mean J against these evaders (0.875), followed by Estimator w/ RLS (uniform) at 0.797, Plain (uniform) at 0.690 and AMSPBH at 0.615. The RLS and fixed-estimator arms do not have a consistent ordering across seeds here.

### B.5 Against Estimator w/ RLS evaders

![Estimator w/ RLS evaders](final_results/fig6_rls_evaders.png)

Rates average the two other-seed F36 Hedge-campaign evaders per pursuer seed, then the three pursuer seeds ([RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)). J counts the union of capture, evader crash and evader exit; outcome flags can co-occur. The uniform RLS, uniform fixed-estimator, uniform Plain and AMSPBH pursuers have mean J 0.419, 0.297, 0.369 and 0.246, respectively. The last column sums evader exit and crash event rates.

### B.6 Against the APF evader

![APF evader](final_results/fig7_apf_evader.png)

The APF evader is Sanchez Roncero et al.'s scripted evader (§ A.5), which no pursuer trained against ([RESULTS § F37 amendment 3](RESULTS.md#f37-apf)). The last column sums evader exit and crash event rates; outcome flags can co-occur.
- **Every pursuer neutralises it almost always.** J is 0.945-0.976, with AMSPBH highest and the uniform fixed-estimator arm lowest.
- **Capture varies little:** 0.763-0.795. AMSPBH is highest; the three uniform arms are within 0.032.
- **The evader still fails on its own in 0.16-0.24 of episodes** (crash plus exit), so capture is the more informative measure here.
- **Scripted evaders are easy for every learned pursuer.** The differences between the variants appear only against learned evaders (§ B.3-B.5). In Sanchez Roncero et al.'s own evaluation too, AMSPBH was strongest against the APF evader.

### B.7 Final pursuers against evaders by stage

![By evader stage](final_results/fig8_by_evader_stage.png)

Each campaign's final stage-24 pursuer against its own campaign's evaders of stages 1-23 (in-campaign evaluation, mean of three seeds, bands = seed min-max; [RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)). The evader sets differ by campaign. All four pursuers have J above 0.94 through stage 15. At stage 23, J ranges from 0.51 for uniform fixed-estimator and AMSPBH to 0.86 for uniform RLS; Plain (uniform) is 0.69.

### B.8 Pursuers against current evader variants

![Pursuers vs current evader variants, using cross-variant and own-variant cross-seed banks](final_results/fig9_evader_sources.png)

Each non-own-variant bar uses the cross-variant bank: F25 evaders plus the other two uniform-trained arms for uniform pursuers, and all three uniform-trained arms for AMSPBH ([RESULTS § F37 amendment 5](RESULTS.md#f37-uniform-banks) and [amendment 6](RESULTS.md#f37-amendment-6)). Each own-variant bar uses the cross-seed bank, pairing the pursuer with that variant's stage-23 evaders from the other two seeds. Thus every source column includes all four pursuer arms; own-variant bars average two evader seeds per pursuer, while other bars average three source-seed campaigns. Whiskers show pursuer-seed min-max.

### B.9 Seed-averaged win matrices

In-campaign evaluation, mean of three seeds. Row p_k is the pursuer of generation k (stage 2(k−1), so p13 = the stage-24 pursuer); column e_k is the evader of generation k (stage 2k−1, so e12 = stage 23, e13 = stage 25). Cell colors show J; a dash marks an unevaluated pair. Every pair is evaluated once, when the newer of the two policies is evaluated. AMSPBH's matrix was measured under Roncero's rules (same endings, so J means the same).

![Seed-averaged win-rate matrices](final_results/winrate_combined.png)

The matrices show each campaign's in-campaign trajectory, not a head-to-head ranking: the campaigns have different evader sets and the AMSPBH matrix uses Roncero's rules. All four late pursuers still beat early evaders, while performance falls against later generations. Use the final set for a matched cross-arm comparison; the new banks are arm-specific.

---

## C. Summary

1. **With uniform sampling, both estimator arms generalise better than Plain and AMSPBH.**
   - On the legacy F37 common bank, Estimator w/ RLS gains +0.216 over uniform Plain and +0.278 over AMSPBH; Estimator w/o RLS gains +0.122 and +0.183. All four paired gains have the same sign on all three seeds.
   - Estimator w/ RLS also raises post-switch J over uniform Plain by +0.331 and cuts failure-penalized time by 4.77 s, both on all seeds.
2. **The RLS-vs-fixed ordering is not consistent across tests.**
   - Under uniform sampling, the RLS arm's legacy common-bank J is +0.094 higher than the fixed arm's, but the paired signs are mixed; its post-switch J is +0.125 higher (also mixed), while failure-penalized time is 1.95 s lower on all seeds.
   - The Hedge-trained readout ablation finds that toggling RLS only at evaluation changes little (D8); it does not establish a uniform-sampling training effect.
3. **The quality of the prediction matters more than how the readout adapts.**
   - Swapping in a better-trained estimator at test time raises J by 0.03-0.07 without retraining (D2).
   - Offline, readout rules move prediction error by at most 0.01, while data and architecture move it by 0.02-0.04 (D2, D7).
   - Under Hedge, a fixed-readout GRU estimator that predicts better offline gives a worse pursuer in closed loop (D2).
4. **No pursuer is robust to a dedicated exploiter.** Main-arm exploitability ranges from 0.716 to 0.880; uniform Plain is most exploitable against the AMSPBH-rule exploiter.
5. **A scripted evader does not separate the variants.** Against Roncero's APF evader every pursuer reaches J 0.945-0.976; the estimator arms' advantage appears against learned evaders.
6. **In-campaign matrices are not cross-variant rankings.** Evader sets differ by campaign; the legacy F37 common bank compares all main arms against the same ten opponents per seed. The established Hedge-trained F36/F35 evader sources are generally harder than Plain and AMSPBH sources.
7. **Uniform sampling is not a universal improvement** ([D3](#d3-hedge-uniform-floor-ablation)). Against Hedge γ = 0.7, uniform sampling raises legacy common-bank J by +0.083 for V2 and +0.039 for V1 on all seeds, but Plain's +0.012 is mixed.
8. **Uniform Plain is better than AMSPBH on the legacy common bank but not on every test.** Its legacy common-bank J is +0.061 higher on all seeds, while its switch and exploitability comparisons are mixed or favor AMSPBH.
9. **The new cross-variant and cross-seed scores are arm-specific** ([F37 amendment 5](RESULTS.md#f37-uniform-banks)). They describe each uniform arm against its own registered opponent set; they are not matched cross-arm comparisons.

---

## D. Ablation studies

### D1. OPEN's evader prediction network vs our predictor

Offline, on the recordings used to train our estimator; the predictor is fed its own inputs at every step of the recorded episodes ([RESULTS § F41](RESULTS.md#f41)). Errors: evader position 1 / 5 / 10 steps ahead (m), and the evader's velocity change over 10 steps (m/s).

[Position-error scatter plot](final_results/fig_d1_predictor_position_error.png); regenerate with `python scripts/experiments/thesis/plot_d1_predictors.py`.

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

**Offline prediction error** (mean |error| of the evader's velocity change over 0.2 s, m/s; test set = seed-200 Plain and AMSPBH evaders plus the Luring† final evaders; [RESULTS § F34/F38](RESULTS.md#f38)):

| estimator | test, fixed / RLS | Luring† evaders, fixed / RLS |
|---|---|---|
| zero prediction | 0.551 | — |
| finite-difference persistence | 0.198 | — |
| earlier estimator (trained under earlier rules) | 0.205 / 0.187 | — / 0.231 |
| **MLP, 1.5M samples (used by both estimator variants)** | 0.160 / 0.150 | 0.194 / 0.193 |
| MLP, all 6.9M samples ("full") | 0.129 / 0.126 | 0.166 / 0.168 |
| GRU, all samples | 0.116 / 0.114 | 0.153 / 0.155 |
| GRU, 1.5M samples (used by the GRU variant) | 0.150 / 0.146 | 0.194 / 0.196 |

- **The amount of data matters more than the network.** Removing the 1.5M-sample cap lowers the MLP's error by 16 %. At equal data the GRU is only 6 % better with a fixed readout, 3 % with RLS, and equal on the Luring† evaders.
- **RLS lowers error by only 0.002-0.010 once the basis is good.**

**Closed loop** (stage-24 Hedge γ = 0.7 pursuers, evaluated with the F37 protocol; primary uniform-sampling results are in § B; [stage-23 re-analysis](RESULTS.md#final-s23)):

| pursuer | post-switch J | failure-penalized time (s) | exploitability (thesis / Roncero exploiter) | final set J | legacy cross bank J | legacy common bank J |
|---|---|---|---|---|---|---|
| Estimator w/o RLS (MLP, 1.5M) | 0.641 | 7.31 | 0.780 / 0.727 | 0.649 | 0.552 | 0.546 |
| GRU estimator, readout fixed | 0.440 | 9.37 | 0.765 / 0.735 | 0.511 | 0.440 | 0.435 |
| Estimator w/o RLS, full MLP swapped in at test | 0.680 | 6.86 | 0.738 / 0.729 | 0.695 | 0.581 | 0.574 |
| Estimator w/ RLS (MLP, 1.5M) | 0.652 | 6.88 | 0.692 / 0.715 | 0.662 | 0.594 | 0.595 |
| Estimator w/ RLS, full MLP swapped in at test | 0.719 | 6.06 | 0.677 / 0.690 | 0.708 | 0.636 | 0.635 |

- **The fixed-readout GRU's offline edge does not carry over in the Hedge campaigns.**
  - Its pursuers are worse than the MLP's on every test: final set −0.138 and legacy cross bank −0.112, both on all seeds.
  - Its campaigns collapse late: from stage 14 the pursuer neutralises its newest evader in only 0.24 of episodes, and timeouts reach 0.66.
  - Its evaders are about as hard as the MLP campaign's, so the collapse is a weaker pursuer, not harder opponents.
  - The registered head-to-head that picked the MLP for the RLS variant (score 0.635 vs 0.465) used F37's original final set (stage-23 and stage-25 evaders) ([RESULTS § F39](RESULTS.md#f39)).

**Uniform GRU + live RLS follow-up (experiment D6).** Three new 26-stage campaigns (seeds 0 / 100 / 200) used the F38b capped GRU, uniform sampling and live RLS in training and evaluation. Their F37-style evaluation completed all 81 jobs; the 216 new matchups had at least 3,270 episodes each ([RESULTS § D6](RESULTS.md#d6-uniform-gru-rls)).

| Test | GRU + RLS, mean [95% seed bootstrap CI] |
|---|---:|
| Post-switch J | 0.678 [0.629, 0.763] |
| Failure-penalized switch time (s) | 6.344 [5.163, 7.857] |
| Exploitability, thesis / Roncero rules | 0.889 [0.852, 0.963] / 0.673 [0.454, 0.859] |
| Final set / legacy cross / legacy common J | 0.648 / 0.550 / 0.554 |
| Cross-variant / cross-seed J | 0.634 / 0.460 |
| APF J | 0.925 |

Paired against uniform MLP + live RLS, post-switch J is −0.139 and legacy common-bank J −0.125, both negative on all three seeds; against uniform Plain, post-switch J is +0.193, positive on all seeds. These compare full trained arms, not an isolated architecture or RLS effect. The fixed-GRU F39 campaigns used Hedge, so comparing them with this follow-up changes both sampler and RLS; there is no uniform fixed-GRU training arm. Three-seed uncertainty is substantial.

**GRU vs MLP generalisation.** The chart shows the uniform-trained, live-RLS arms against stage-23 learned evaders. Bars show three-seed means; whiskers show seed min-max ([RESULTS § D6](RESULTS.md#d6-uniform-gru-rls), [F37 uniform banks](RESULTS.md#f37-uniform-banks)).

![GRU and MLP generalisation](final_results/fig_gru_mlp_generalisation.png)

| Bank | MLP + RLS J | GRU + RLS J |
|---|---:|---:|
| Final set | 0.771 | 0.648 |
| Cross-variant | 0.848 | 0.634 |
| Cross-seed | 0.757 | 0.460 |

The final set is shared; the cross-variant and cross-seed banks differ by arm and do not support matched cross-arm comparisons. The MLP cross-variant bank has nine opponents; the GRU bank has 12. Each cross-seed bank uses the other two seeds of its own arm.

**Full-data estimator swap at evaluation.** F37 also evaluated the same F35 and F36 pursuers after replacing their capped F34 MLP with F38's MLP trained without the 1.5M-window cap (about 6.9M training windows). The policies were **not retrained**: V1_full retains a fixed readout and V2_full uses live RLS. These are Hedge γ = 0.7 pursuers, not the uniform campaigns in § B. Offline test error falls from 0.160 to 0.129 m/s with a fixed readout and from 0.150 to 0.126 m/s with RLS ([RESULTS § F34/F38](RESULTS.md#f38), [F37](RESULTS.md#f37)).

The condition means are in the closed-loop table above. Paired full-data minus capped-estimator differences follow; * means the difference has the same sign on all three seeds. Generalisation metrics use the post-hoc stage-23 re-analysis ([RESULTS § stage-23 re-analysis](RESULTS.md#final-s23)).

| contrast | post-switch J ↑ | failure-penalized time (s) ↓ | exploitability, thesis / Roncero ↓ | final-set J ↑ | legacy cross-bank J ↑ | legacy common-bank J ↑ |
|---|---:|---:|---|---:|---:|---:|
| V1_full − V1 | +0.039* | −0.45 | −0.042 / +0.001 | +0.045* | +0.029* | +0.028* |
| V2_full − V2 | +0.066* | −0.83* | −0.015 / −0.025* | +0.046* | +0.042* | +0.039* |

- **A more accurate estimator improves J without policy retraining:** both swaps improve post-switch, final-set, legacy cross-bank and legacy common-bank J on every seed.
- The swaps face the original pursuers' exploiters; no attacker was retrained against the full-data estimator. The exploitability results therefore do not measure a newly adapted response. These tests show the effect of replacing the input at evaluation, not of training a new policy with the full-data estimator.

**Test-time RLS ablation (V1+live).** V1+live uses the same fixed-readout-trained F35 pursuers and estimator as V1, but enables RLS only at evaluation (δ = 0.01, λ = 0.999). This completes the training-readout × evaluation-readout comparison. All four conditions below use the Hedge γ = 0.7 campaigns, not the uniform campaigns in § B. Values are means over three seeds; final-set and legacy common-bank J use the stage-23 re-analysis ([RESULTS § F37](RESULTS.md#f37), [stage-23 re-analysis](RESULTS.md#final-s23)).

| pursuer | RLS during training | RLS at evaluation | post-switch J ↑ | failure-penalized time (s) ↓ | exploitability, thesis / Roncero ↓ | final-set J ↑ | legacy common-bank J ↑ |
|---|---|---|---:|---:|---|---:|---:|
| V1 | off | off | 0.641 | 7.31 | 0.780 / 0.727 | 0.649 | 0.546 |
| V1+live | off | on | 0.640 | 7.40 | 0.777 / 0.708 | 0.655 | 0.547 |
| V2_frozen | on | off | 0.654 | 6.82 | 0.698 / 0.728 | 0.662 | 0.597 |
| V2 | on | on | 0.652 | 6.88 | 0.692 / 0.715 | 0.662 | 0.595 |

- **Enabling RLS only at evaluation gives little change:** V1+live − V1 is −0.001 post-switch J, +0.005 final-set J and +0.001 legacy common-bank J; failure-penalized time rises by 0.10 s on average, with the same sign on all three seeds. Paired differences are computed before rounding.
- **Freezing RLS at evaluation also gives little change for RLS-trained pursuers:** V2 − V2_frozen is −0.001 post-switch J and −0.002 legacy common-bank J. Training-mode comparisons involve separately trained policies, not a test-time intervention on the same policy.
- V1+live is evaluated against V1's exploiters, trained against the frozen readout; its exploitability does not measure a newly trained response to live RLS. The registered F37 predictions both held on the original final set: the mean V1+live effect stayed within ±0.02 on the three J measures, and the full-data estimator improved final-set J more than V1+live on every seed.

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
- **Uniform pursuers beat their own lineage:** they beat their own campaign's latest evader in 0.86 of episodes, against 0.36-0.39 for γ = 0.3-0.7. This is not because the evaders are weak: F36's pursuers neutralise them in only 0.400 of episodes (below).

**Full test protocol (γ = 0.7 vs 1.0).** The γ = 1.0 pursuers went through every test of § A.5, with their own exploiters ([RESULTS § F37 amendment 4](RESULTS.md#f37-uniform)). The final set and legacy common bank are the same evaders for both; the uniform pursuers' legacy cross bank also holds the Estimator w/ RLS campaign of their own seed. The registered prediction (uniform beats γ = 0.7 on legacy common-bank J on all three seeds) **held**.

![Uniform vs Hedge, J](final_results/fig11_uniform_vs_hedge_j.png)

![Uniform vs Hedge, exploitability](final_results/fig12_uniform_vs_hedge_exploitability.png)

| measure | Estimator w/ RLS (γ = 0.7) | uniform (γ = 1.0) | difference (s0 / s100 / s200) |
|---|---|---|---|
| post-switch J ↑ | 0.652 | **0.817** | +0.164 (+0.273 / +0.160 / +0.059) |
| failure-penalized time (s) ↓ | 6.88 | **4.32** | −2.56 (−3.20 / −2.79 / −1.70) |
| exploitability, thesis / Roncero exploiter ↓ | **0.692** / **0.715** | 0.737 / 0.716 | +0.045 (−0.157 / +0.015 / +0.277) / +0.001 (−0.240 / +0.117 / +0.127) |
| final set J ↑ | 0.662 | **0.771** | +0.109 (+0.152 / +0.147 / +0.026) |
| legacy common bank J ↑ | 0.595 | **0.679** | +0.083 (+0.056 / +0.137 / +0.057) |
| J vs AMSPBH evaders ↑ | 0.795 | 0.797 | +0.002 (+0.084 / −0.021 / −0.058) |
| J vs Estimator w/ RLS evaders ↑ | **0.452** | 0.419 | −0.033 (−0.205 / +0.060 / +0.046) |
| J vs APF evader ↑ | 0.955 | 0.957 | +0.002 (+0.020 / −0.004 / −0.008) |

- **Uniform sampling gives the better pursuer against learned evaders.** Post-switch J, failure-penalized time, final set and legacy common bank all improve on all three seeds. The switch gain is about as large as the estimator's gain over Plain (+0.177), and the legacy common-bank gain about half of it (+0.145).
- **It wins through captures, not evader failures:** on the legacy common bank capture rises from 0.482 to 0.598 and timeouts fall from 0.134 to 0.039.
- **It is not less exploitable.** Exploitability changes sign across seeds under both exploiter rules. The exploiters beat the uniform pursuers mostly by drawing them out of the arena (pursuer exit 0.544 vs 0.221), where the Hedge pursuers mostly let the evader survive to the time limit (timeout 0.471).
- **No gain against the hardest evaders.** Against the Estimator w/ RLS evaders J is 0.033 lower (mixed), and the uniform pursuers exit or crash in 0.516 of episodes against 0.257 (all seeds).
- Scripted (APF) and AMSPBH evaders do not separate the two.

**Head to head** (stage-24 pursuers against the other campaign's stage-23 evaders, all 3 × 3 seed pairs; [RESULTS](RESULTS.md#f37-uniform)):

| pursuer | evaders | J (s0 / s100 / s200) | capture | pursuer exit | timeout |
|---|---|---|---|---|---|
| Estimator w/ RLS (γ = 0.7) | uniform campaigns | 0.400 (0.376 / 0.332 / 0.493) | 0.246 | 0.411 | 0.139 |
| uniform (γ = 1.0) | Estimator w/ RLS | 0.388 (0.380 / 0.504 / 0.281) | 0.291 | 0.530 | 0.070 |
| Estimator w/ RLS (reference) | Estimator w/ RLS, other seeds | 0.452 (0.648 / 0.441 / 0.266) | 0.292 | 0.246 | 0.293 |

- **Level head to head:** neither campaign's final pursuer beats the other's final evaders more often (0.40 vs 0.39, mixed seeds).
- **The uniform campaigns' evaders are as hard as the Estimator w/ RLS ones** for the γ = 0.7 pursuers (0.400 vs 0.452), so uniform sampling's gains on the legacy common bank do not come from training against weaker evaders.

**Seed-averaged win matrices** (in-campaign evaluation, mean of three seeds; rows and columns as in § B.9):

![Win matrices, Hedge γ = 0.7 vs uniform](final_results/winrate_uniform_vs_hedge.png)

- Both matrices have the § B.9 structure: each pursuer beats the evaders before it and loses to the later ones (J above the diagonal 0.04-0.51 for γ = 0.7, 0.06-0.46 for uniform).
- The uniform campaign's late pursuers keep beating their own late evaders. The final pursuer neutralises evaders 1-11 in 0.93-1.00 of episodes and evader 12 (stage 23) in 0.86 (s0 / s100 / s200: 0.95 / 0.75 / 0.87). The γ = 0.7 final pursuer drops to 0.43-0.80 against evaders 7-11 and 0.39 against evader 12 (0.87 / 0.11 / 0.19).
- These are in-campaign numbers, so they do not rank the two campaigns; the head-to-head above shows the uniform evaders are not easier.

### Uniform sampling follow-up: fixed estimator and Plain arms (D5)

D5 extends the full F37 protocol to the F35 fixed-estimator (V1) and F33 Plain (B2) setups with uniform sampling on both roles. Values are paired against their Hedge γ = 0.7 baselines by seed; the legacy common bank uses the same ten stage-23 evaders per seed. Full metrics and episode outcomes are in [RESULTS § D5](RESULTS.md#d5-uniform-v1-b2) and the [D5 analysis JSON](D5_uniform_v1_b2/results.json).

| measure | V1 Hedge | V1 uniform | Δ (s0 / s100 / s200) | B2 Hedge | B2 uniform | Δ (s0 / s100 / s200) |
|---|---:|---:|---|---:|---:|---|
| Legacy common-bank J ↑ | 0.546 | 0.584 | **+0.039** (+0.040 / +0.057 / +0.018) | 0.450 | 0.462 | +0.012 (−0.071 / +0.125 / −0.017) |
| Post-switch J ↑ | 0.641 | 0.691 | +0.050 (+0.005 / +0.007 / +0.138) | 0.475 | 0.485 | +0.010 (−0.114 / +0.283 / −0.139) |
| Failure-penalized time (s) ↓ | 7.31 | 6.27 | −1.04 (−0.73 / −0.60 / −1.79) | 9.45 | 9.09 | −0.36 (+1.73 / −3.18 / +0.37) |
| Thesis-rule exploitability ↓ | 0.780 | 0.725 | −0.055 (−0.123 / +0.160 / −0.202) | 0.794 | 0.821 | +0.026 (+0.231 / −0.083 / −0.069) |
| Legacy cross-bank J ↑ | 0.552 | 0.577 | +0.024 (+0.019 / +0.033 / +0.021) | 0.441 | 0.464 | +0.023 (−0.036 / +0.088 / +0.016) |
| Final-set J ↑ | 0.649 | 0.699 | +0.049 (−0.016 / +0.075 / +0.089) | 0.607 | 0.570 | −0.037 (−0.071 / +0.003 / −0.044) |

The registered V1 legacy common-bank prediction held: +0.039, paired 95% bootstrap CI [+0.018, +0.057], positive on all three seeds. The B2 prediction failed: +0.012, CI [−0.071, +0.125], with mixed seed signs. V1 also improves post-switch J and legacy cross-bank J on every seed, but neither arm shows a consistent exploitability change. Uniform sampling therefore helps this fixed-estimator setup in these tests, but the result does not generalize to Plain.

The in-campaign matrices for both uniform arms are included with the primary results in § B.9.

Against the legacy common bank, captures rise from 0.440 to 0.482 for V1 and 0.297 to 0.340 for B2, while timeouts fall from 0.186 to 0.098 and 0.234 to 0.124. Pursuer exits also rise (0.240 to 0.282 for V1; 0.297 to 0.389 for B2), so these outcome shifts should not be reduced to capture rate alone. Event flags can co-occur.

**Hedge γ = 0.7 benchmark matrices** (the prior main-series in-campaign plots; AMSPBH is unchanged):

![Win-rate matrices, Hedge baselines](final_results/winrate_hedge_combined.png)

### D4. Full win-rate study of the Estimator w/ RLS campaign

All RL pursuers of the three seeds against each evader generation (episodes pooled over seeds; outcome flags can co-occur, so a row may sum above 100 %; [RESULTS § F36 post-hoc](RESULTS.md#f36-matrix-posthoc)). The Hedge γ = 0.7 matrix is included above; the uniform F36 setup is in § B.9.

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

Lines: mean of three seeds for the two MLP variants; bands: seed min-max. The GRU is in the table only.

- **Error roughly doubles as the evaders improve.** After the scripted stage P0, error falls to 0.12-0.15 at P2 and roughly doubles by the last stages for both MLP variants.
- **The cause is distribution shift.** The estimator was trained on evaders from Plain and AMSPBH self-play, so the harder late evaders of the estimator campaigns are outside its training data.
- **RLS does not stop the growth.** With RLS, error is only slightly lower in the late stages (0.276 vs 0.290 at P24).
- **The fixed-readout GRU stays lower (0.18 at P24), yet its Hedge pursuer is the weakest of these three (D2).**

### D7. Readout adaptation rules

Offline, on the learned basis ([RESULTS § F40](RESULTS.md#f40)). Rules:
- fixed readout;
- RLS;
- a Kalman filter (as in Neural-Fly);
- Bayesian readout with online changepoint detection (as in ALPaCA/MOCA);
- a multiple-model bank over per-evader readouts.

Test error (m/s):

| basis | fixed | RLS | Kalman filter | changepoint | bank | bank on Luring† evaders (RLS) |
|---|---|---|---|---|---|---|
| MLP | 0.160 | 0.150 | 0.149 | 0.149 | 0.152 | 0.188 (0.193) |
| GRU (capped) | 0.150 | 0.146 | 0.146 | 0.146 | 0.147 | 0.191 (0.196) |

Error around an evader switch (MLP; the switch pair includes the Luring† final evader):

| direction, window | fixed | RLS | Kalman filter | changepoint | bank |
|---|---|---|---|---|---|
| Luring† → plain, 50 steps before | 0.183 | 0.180 | 0.178 | 0.177 | 0.171 |
| Luring† → plain, 0-25 steps after | 0.266 | 0.266 | 0.265 | 0.263 | 0.260 |
| plain → Luring†, 50 steps before | 0.172 | 0.161 | 0.160 | 0.160 | 0.164 |
| plain → Luring†, 0-25 steps after | 0.235 | 0.241 | 0.242 | 0.240 | 0.233 |

- **All adaptive rules land within 0.003 of each other** on steady evaders, about 0.01 below the fixed readout.
- **A switch raises error by 40-50 % for every rule, and no rule removes the jump.**
- **Adaptive rules start worse after a switch.** After plain → Luring†, RLS, Kalman and changepoint are worse than the fixed readout in the first 0.5 s, because they start from the readout fitted to the first evader.
- **The bank is the only rule with a consistent edge, and it is small** (best or near-best in 6 of 8 switch windows, by 0.002-0.012).
- **The basis decides prediction quality, not the readout rule.**

### D8. RLS live at evaluation

Same Hedge γ = 0.7 stage-24 pursuers; only the evaluation-time readout changes ([RESULTS § F37](RESULTS.md#f37), [stage-23 re-analysis](RESULTS.md#final-s23)).

| pursuer, readout at evaluation | post-switch J | failure-penalized time (s) | exploitability (thesis / Roncero exploiter) | final set J | legacy cross bank J | legacy common bank J |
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
| Sanchez Roncero et al. 2026 (AMSPBH) | Hedge self-play with a memoryless pursuer observing opponent position + velocity; lists online adaptation and recurrent policies as future work | Reimplemented as the AMSPBH baseline under its own rules. Adding a learned opponent estimator gives a better pursuer: legacy common bank +0.145 to +0.194, and +0.180 to +0.222 against AMSPBH's own evaders, all seeds. In the tested comparisons, MLP readout adaptation gives no consistent gain, and the fixed-readout GRU Hedge arm underperforms the fixed-MLP Hedge arm; the uniform GRU + RLS follow-up is not an isolated RLS ablation (D2, D8). |
| Tang et al. 2026 (AgilePE) | gives the pursuer a temporal window of opponent state; PFSP self-play | Our estimator also reads a 0.2 s window but compresses it into a predicted velocity change; it predicts 3-4x better than OPEN's evader predictor (D1). Not compared with AgilePE's policy directly. |
| Gavin & Bronz 2026 | 3v1 net capture; pursuer observes opponent position + velocity; trajectory prediction out of scope | Not comparable setting (1v1 here). Our results speak to the trajectory-prediction question they leave open: prediction helps, online adaptation of the predictor does not. |
| All three | real-world flights (Roncero, AgilePE) | Not part of these results. |
