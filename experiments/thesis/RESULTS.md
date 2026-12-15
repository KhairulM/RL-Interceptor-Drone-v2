# Results (thesis experiments)

Measured results only. Each section is filled when the experiment finishes, with exact numbers, CIs, number of seeds/episodes, and any deviation from [the plan](RESEARCH_PLAN.md). Predictions are in the plan and are compared here as "prediction held / did not hold".

**Standing conventions (apply to every section).**
- J = neutralisation rate (capture, evader crash or evader out of bounds), mean over seeds; [ ] = 95 % bootstrap CI over seeds (with 2 seeds, the range of the two values); "supported" = paired CI excludes 0 (coarse with 3-5 seeds). M0 = plain pursuer (observes evader position + velocity, no acceleration).
- Training radius and primary results: 0.10 m. **0.15 m values are eval-only exact re-scores** of the same episodes ([R15_rescore/](R15_rescore/), `rescore.py`). Every policy and exploiter was trained for 0.10 m, so **J at 0.15 m is an upper bound and exploitability a lower bound for a 0.15 m game**. Sections below write "(0.15 m convention)" for this. Exception: F7 trained its pursuers and exploiters at 0.15 m.

## Summary (updated 2026-12-15 KST; details in the sections below)

One finding per bullet, 0.10 m unless marked; numbers are copied from the linked sections.

- **D6 (uniform GRU estimator + live RLS, three seeds; [section](#d6-uniform-gru-rls)):** relative to the uniform MLP + live-RLS arm, post-switch J is -0.139 and legacy common-bank J -0.125, both lower on every seed; thesis-rule exploitability is +0.152, with mixed seed signs. Relative to uniform Plain, post-switch J is +0.193 on every seed. This is not a GRU RLS-on/off ablation: the existing fixed-GRU campaign used Hedge.

- **F35/F36/F37 (final block under V7: plain B2, MLP estimator fixed V1 / with RLS V2, GRU fixed V3, AMSPBH B1; 3 seeds; [section](#f37)):**
  - **The learned estimator helps; RLS adds nothing consistent.** V2 - B2 post-switch J is +0.177 (capture +0.231) and legacy F37 common-bank J +0.105, both positive on all three seeds; V1 - B2 gives about the same switch gain (+0.166), so V2 - V1 is mixed on every measure except V7-rule exploitability (-0.088). V2 live - frozen is within ±0.013 on every measure.
  - **A more accurate estimate at test time raises J by 0.03-0.07** (uncapped-MLP swap, positive on all seeds for V2), but every pursuer stays highly exploitable (0.68-0.83), mostly through evader survival to the time limit.
  - **The post-switch J reflects play against the second evader, not adaptation:** it is within -0.023 to +0.051 of the fixed control against that evader.
  - **Estimator campaigns breed harder evaders**, which reverses the in-campaign ranking and biases F37's legacy cross-bank J. The GRU arm's late collapse is a weaker pursuer (legacy common bank -0.109 vs V1, all seeds).
  - **RLS switched on only at test time does nothing either:** V1_live - V1 (F35 pursuers with live RLS) is within ±0.019 on every measure.
  - **Stage-23-only pools and switch time (post-hoc, [section](#final-s23)) keep every ranking.** Legacy F37 common-bank J (the same 10 evaders for every pursuer of a seed): Estimator w/ RLS 0.595, w/o RLS 0.546, Plain 0.450, AMSPBH 0.401; both estimator arms beat Plain on all seeds. Failure-penalized time after a switch: 6.88 / 7.31 / 9.45 / 8.26 s. Against AMSPBH's own evaders every thesis-rule pursuer beats the AMSPBH pursuer (J +0.146 to +0.222, all seeds).
  - **A scripted APF evader (Sanchez Roncero et al.) does not separate the pursuers** ([F37 amendment 3](#f37-apf)): J 0.955-0.976 for all four main variants, AMSPBH highest; capture 0.729 (Plain) to 0.795 (AMSPBH), Estimator w/ RLS 0.794.
  - **Uniform opponent sampling beats Hedge γ 0.7 on closed-loop J but not on exploitability** ([F37 amendment 4](#f37-uniform); D4 γ = 1.0 vs F36, both estimator with live RLS). Legacy F37 common-bank J is 0.679 vs 0.595 (+0.056 / +0.137 / +0.057), so the registered prediction held. Post-switch J is +0.164 and failure-penalized time −2.56 s, both on all seeds. Exploitability is mixed (+0.045 thesis rule, +0.001 Roncero rule), and against F36's evaders there is no gain (−0.033, mixed): the uniform pursuers exit the arena more.
  - **D5's uniform-sampling benefit depends on the pursuer arm** ([D5](#d5-uniform-v1-b2)): V1 (fixed estimator) legacy F37 common-bank J rises by +0.039 (95% paired bootstrap CI [+0.018, +0.057], positive on all three seeds), holding its prediction; Plain rises only +0.012 (CI [−0.071, +0.125], mixed signs), failing its prediction. Thus the D4 result does not generalize to every pursuer setup.
  - **F37 amendment 5 evaluates the newly defined uniform-arm banks** ([section](#f37-uniform-banks)): cross-variant J is 0.848 / 0.735 / 0.461 for RLS / fixed estimator / Plain; cross-seed J is 0.757 / 0.549 / 0.634. The banks differ by arm, so these are descriptive per-arm scores, not matched cross-arm contrasts. All 99 matchups passed the 2,048-episode minimum; 27 F25 matchups were reused and 72 were newly evaluated.
  - **F37 amendment 6 adds AMSPBH to both new banks** ([section](#f37-amendment-6)): B1 cross-variant J is 0.455 [0.363, 0.535] and cross-seed J is 0.615 [0.581, 0.680]. All 33 B1 matchups passed the 2,048-episode minimum; 27 were newly evaluated and 6 cross-seed records were reused from F37. These are descriptive B1 scores on its arm-specific banks.
  - **The F39 rerun reproduced the first run bit for bit** (all 78 checkpoints, the V3 exploiters and all 198 shared evaluation files are identical), so the campaigns are deterministic given the seed on this machine and F37's numbers are final. Re-running a seed is not a new sample.

- **F36 post-hoc win matrix and cross-play (3 seeds; [analysis](#f36-matrix-posthoc)):** across all RL pursuers, capture falls from 80.0% against E1 to 5.0% against E25, while pursuer OOB rises from 2.4% to 43.3% and timeout reaches 40.5%. Pursuer speed plateaus around 1.7 m/s from E11 onward as evader speed and flee alignment increase; this is consistent with harder evaders interacting with learned pursuer behavior, not evidence that evaders intentionally induce OOB. In F37's cross-play, F36 evaders are harder than F33 evaders for both F25 pursuers (J 0.255 vs 0.542) and F33 pursuers (0.266 vs 0.545).

- **F28/F30/F31/F32 (evader survival sweep on the V-rules, one seed per arm; [section](#f32)):** raising survival from 0.5 to 1.0 lowers the gen 4-6 in-campaign diagonal from 0.847 to about 0.40, but survival 1.0-2.0 gives 0.396 / 0.557 / 0.408 / 0.403 with no monotone trend and larger swings between generations than between arms. No arm meets all of F32's targets T1-T5; by the registered stopping rule **V7 (survival 1.25) is taken forward** (3/5 met: upper 0.121, lower 0.981, capture share 0.78; misses diagonal 0.557 and gen 6 pursuer exit 0.156). The three-seed confirmation has not run.

- **F26 (short unchanged-V3 reward diagnostic, one seed):** in the learned-opponent stages, action smoothness plus commanded-rate costs contribute 88.55 % of the pursuer's and 80.79 % of the evader's absolute weighted reward magnitudes. Precision contributes only 0.18 % for the pursuer. Evader dense penalties average 0.829 per step against +0.100 survival, giving mean dense reward -0.729. These flag scale/exposure imbalance, not proven reward hacking or converged-policy behavior ([F26](#f26)).

- **F24 (F23 + Hedge on both roles + 0.3 m boundary margin, 3 seeds):** not uniformly better than F23. Mean cross-campaign J is 0.790 (F23 0.813), own-rule attacker J 0.789 (0.840) and lure attacker J 0.450 (0.261), but each changes sign across seeds. The only seed-consistent contrast is lower post-switch capture (-0.064 on all seeds; post-switch J unchanged). Each seed fails differently: s100 leaves the arena (cross pursuer OOB 0.331) and is lured into crashes (0.803); s200 is out-survived (attacker timeouts 0.60). Seed 0 keeps J >= 0.771 on all four tests, the best worst case of any F23/F24 pursuer. Live-vs-frozen RLS +0.005 (prediction held); timeout > pursuer-OOB did not hold ([F24](#f24)).

- **F23 (v3 + acceleration estimator/RLS, 3 seeds):** preliminary cross-campaign J is 0.813 and same-rule fresh-exploiter J is 0.840; against fresh thesis-rule lure exploiters J is 0.261, with large seed variation. F23 used uniform sampling, not its preregistered Hedge; F14 contrasts are historical and non-causal. Full switch and reward-diagnostic analysis remains pending ([F23](#f23)).

- **F16 (population methods under Roncero's rules, 3 seeds; PSD dropped):** neither QD-DPP nor general-sum PSRO beats Roncero's Hedge. QD-DPP - Hedge final G1 is -0.013 (inconclusive; its sampling differs from Hedge's by only 2-5 % TV), but its attack-bank worst case is notably lower (final -0.250, mixture -0.235, thesis endings). PSRO is notably worse (final G1 -0.231, strong-16 -0.386) because its meta-game Nash is pure in 34 of 36 generations, so each oracle trains against one frozen opponent. Directions hold at 0.15 m and under Roncero endings, except that QD-DPP's final-pursuer attack deficit vanishes under Roncero endings ([F16](#f16)).

- **F20 (single-rules exploiters swapped between F8 and RLS-26, 3 seeds):** each attacker exploits only the pursuer it was trained against. RLS-26 captures F8's hovering attackers in 93-98 % of episodes; F8 is crashed by RLS's diving attackers in only 1-21 % of episodes (RLS: 94-97 % on seeds 0 / 100) ([F20](#f20)).

- **F21 (RLS parameter ablation in full self-play, 3 seeds):** reducing the forgetting factor from 0.999 (~20 s nominal memory) to 0.98 (~1 s) alone did not improve switch capture (paired change -0.002). Raising the covariance cap increased readout drift but not capture; adding a 10x larger initial covariance/absolute cap to fast RLS decreased capture by 0.077 vs fast+cap on all seeds. None of the tested variants showed a consistent switch/generalization benefit; descriptive, three seeds ([F21](#f21)).

- **F19 (plain pursuer at 26 stages, 3 seeds):** at matched budget the v2d rules alone give no exploitability gain over F8 (+0.002) and no switching gain (post-switch capture 0.546 vs F8 0.592); RLS-26 is notably less exploitable than plain-26 (+0.321) and captures switching evaders notably more often (+0.163). Plain-26 is notably less lurable (lure J +0.370). The 13-stage plain result (exploitability 0.124) does not persist to 26 stages (0.371) ([F19](#f19)).

- **F18 (offline estimator replay on recorded trajectories, 3 seeds):** the stage-24 RLS pursuer's estimate errs by 0.18-0.34 m/s against every evaluation set (offline test 0.143); strong-16 is only 3-17 % worse than the v2d cross pool (P1 not held), the F8 switch evader is the hardest (+11-53 %). Live RLS lowers the error by only 2-9 % and moves the readout by a median 6-13 % of its norm within 2 s. Against the lure exploiter the seed-0 RLS pursuer crashes in 94 % of episodes, F8 times out in 62 % ([F18](#f18)).

**Latest thesis-level conclusions (F14, F15, F17 and F21 complete; exploratory, 3 seeds each)**
- **F17 removes F14's rule confound but does not support a G1/G2 gain from the estimator:** at 0.10 m, paired F17-minus-F8 G1 is +0.010 (seed differences -0.013/-0.013/+0.055), while own-Roncero-exploiter J is -0.363 (-0.428/-0.132/-0.528; lower in all three pairs, meeting the registered descriptive degradation threshold). The RLS pursuer's switch post-switch J is +0.051 but seed-variable; capture is +0.098 in all three pairs. Live-minus-frozen post-switch J is only +0.004 ([F17](#f17-roncero-acc)).
- **The joint goal is not met:** learned acceleration + RLS under v2d improves resistance to same-rules exploiters relative to the Roncero-rule F8 reference, but not the combined G1 generalization score. At 13 stages, G1/G2 gaps are -0.050/+0.364; at 26 stages, -0.035/+0.323. Neither schedule beats F8 on both measures ([F14](#f14)).
- **The generalization components disagree:** at 26 stages the strong held-out RL gap is -0.103, while the campaign-balanced cross-campaign gap is +0.034. These are different tests, and G1's average must not hide the remaining strong-set deficit. Extending training improves G1 by only +0.015 ([F14](#f14)).
- **Training with RLS and updating RLS at test time are different effects:** at 26 stages, RLS-trained pursuers exceed no-RLS-trained pursuers by +0.140 G1 and +0.156 post-switch J. Freezing the same RLS-trained pursuer only at evaluation reduces post-switch J by 0.009. This is a small live-update benefit, not evidence that online updating explains most of the training-arm difference ([F14](#f14)).
- **The estimator is not uniformly better than plain observations:** in Stage C's 13-stage comparison, RLS G1 is 0.833 versus plain v2d's 0.880, although same-rules-exploiter exploitability falls from 0.124 to 0.009. Beating the no-RLS-trained estimator arm is not the same as beating the plain pursuer ([F14](#f14)).
- **F15 adds the missing F8 pursuer switch baseline:** at 0.10 m, post-switch J/capture is 0.822/0.592 for F8 versus 0.874/0.710 for stage-24 RLS. The mean J gap (+0.052) is seed-variable (RLS-minus-F8: +0.001/-0.067/+0.220), so it fails the registered all-three-seed direction criterion; RLS capture is higher on all three seeds. Live RLS exceeds the same checkpoint frozen at evaluation by only +0.009 J/capture ([F15](#f15-switch-baseline)).
- **F21 tests the RLS timescale concern in closed-loop self-play:** shortening lambda's nominal memory from about 20 s to 1 s alone leaves post-switch capture unchanged (-0.002 paired mean). A higher cap increases the readout movement, but fast+cap still has -0.039 switch capture vs baseline; increasing initial covariance and its absolute cap further lowers capture by 0.077 vs fast+cap on all three seeds. Readout update effects remain small (live-minus-frozen capture +0.009 baseline, +0.002 fast+cap). These comparisons are descriptive and show no control benefit from the tested higher update rates; they do not establish equivalence or an optimal setting ([F21](#f21)).

**Diagnostics (X0-X4)**
- The game is mostly transitive; self-play pools are redundant (22 RL evaders = 3.8 distinct behaviours) ([X1](#x1), [X2](#x2)).
- The pursuer loses up to 0.37 J to a specialist on unseen learned evaders. Most of this gap is missing opponent state: adding the evader's acceleration lifts J 0.65 -> 0.94 (train), 0.47 -> 0.77 (held-out RL), 0.31 -> 0.97 (exploiters) ([X3](#x3), [X4](#x4)).

**RQ1: opponent sampling**
- Fixed pool (5 seeds): QD-DPP beats hardness-prioritised samplers (held-out RL +0.19 vs multi-metric, +0.13 vs win-rate PFSP) but **not uniform** (+0.04, n.s.); hardness-only prioritisation is worse than uniform there ([D1](#d1)).
- The DPP caps a duplicated opponent's sampling mass but does not protect performance ([D1b](#d1b)); duplication robustness appears only without a uniform floor ([D1c](#d1c), exploratory).
- No sampler lowers exploitability (0.44-0.69, [D2](#d2)); with the acceleration input the sampler has no effect ([F1](#f1)).
- Self-play, samplers on both roles (2 seeds, descriptive): **Hedge (Roncero) is best** (held-out RL +0.10, worst held-out cluster +0.16 vs uniform, both seeds); QD-DPP is not better than uniform (-0.04 / -0.05); PFSP gives the most diverse evaders (Vendi 2.99 vs 2.46) but the most specialised pursuer (other campaigns' evaders -0.23); every pursuer stays ~fully exploitable (0.97-0.98) ([F3](#f3)).
- A diversity term in evader training does not help: F6 makes the evaders more diverse (Vendi 3.25 vs Hedge 2.50) but the pursuer much weaker (held-out RL -0.262, other campaigns -0.471) ([F6](#f6)); the redesigned F6b restores luring but not diversity (Vendi 2.365 vs 2.499) and stays below Hedge (held-out RL -0.128, worst cluster -0.190) ([F6b](#f6b)).
- Under Roncero's rules (F16, 3 seeds): QD-DPP ties Hedge on G1 (-0.013, inconclusive) but is more exploitable by the common attack bank (bank-worst -0.250 final / -0.235 mixture, thesis endings); full general-sum PSRO is notably worse (G1 -0.231) ([F16](#f16)).
- **Answer to RQ1: not robustly. QD-DPP beats badly tuned hardness prioritisation on a fixed pool (D1), but is not better than uniform (D1, F3), below Roncero's Hedge in self-play under the thesis rules (F3, 2 seeds), and not better than Hedge under Roncero's rules (F16, 3 seeds).**

**RQ2: opponent model / online adaptation**
- Noise-free: a learned acceleration estimate equals the finite difference (n.s.), and both beat M0 (+0.18 train, +0.23 held-out RL, +0.49 exploiters) ([A2b](#a2b)). Online RLS adds nothing; ESN and raw history are worse than none ([A1b](#a1b)).
- On the fixed pool the acceleration input dominates (train +0.20, exploiters +0.46; held-out bimodal per seed) ([F1](#f1)) and lowers exploitability 0.672 -> 0.397 (paired -0.275 [-0.522, -0.044]) ([F2a](#f2a)).
- Sensor noise (policies trained clean): the finite-difference input collapses (train 0.94 -> 0.33); learned + RLS holds (0.80) and beats it on every split (+0.20 to +0.49). **RLS beats the frozen estimator** (+0.09 train, +0.24 exploiters), the fixed-pool closed-loop evidence for online adaptation ([A3c](#a3c)); F14 separately finds a small policy-switch benefit in self-play.
- No evader velocity observed: every pursuer is weak (~0.29 vs 0.65) ([A3b](#a3b)); an estimated velocity lifts train J to 0.38 (EMA) / 0.40 (learned; true velocity 0.62) but does not help on held-out RL ([A3d](#a3d)). Offline, a noise-trained GRU is the best estimator (velocity -36 % vs the closed-loop MLP) ([A3e](#a3e)); a spectral-norm penalty changes the error by <= 2 %, not adopted ([A3f](#a3f)).
- Self-play, finite-difference acceleration (1 campaign per arm): better on held-out RL (0.89 vs 0.78), not on the other campaign's evaders (0.74 vs 0.86); prediction did not hold ([F2b / F2c](#f2)).
- Self-play with noise and no true velocity (3 seeds per arm): learned estimators beat the EMA filter on other campaigns' evaders (+0.196 [+0.132, +0.291]) and X3 exploiters (+0.441 [+0.254, +0.541]) but are **more** exploitable (0.872 vs 0.675) ([F4](#f4)).
- Self-play, learned estimate + RLS under the older schedule (3 seed pairs): clean, held-out RL +0.091 [+0.055, +0.116] and worst cluster +0.128 [+0.042, +0.174] on all 3 pairs, not other campaigns' evaders (-0.027); under noise below plain (other campaigns -0.140 [-0.232, -0.065]), mainly from running RLS (-0.103). **F5 does not reproduce the A3c noise-robustness gain**; this does not exclude F14's later, small clean policy-switch benefit ([F5](#f5), [F14](#f14)).
- Policy switches, selected v2d rules (F14, 3 seeds): post-switch J/capture at 13 stages are 0.844/0.669 (RLS), 0.840/0.666 (frozen at evaluation), and 0.712/0.539 (no-RLS training); at 26 stages, 0.874/0.710, 0.864/0.700, and 0.717/0.569. F15 adds F8 at the 26-stage switch budget (0.822/0.592). These are survivor-conditioned, seed-balanced descriptive means, not paired counterfactual outcomes for identical episode states ([F14](#f14), [F15](#f15-switch-baseline)).

**Self-play robustness and the floor-lure exploit (F2-F14, F8d)**
- F10 seeds 0/100/200 (13 x 50M, no GAE fix): mean held-out RL J 0.924, strong-finals J 0.711, and thesis-exploiter exploitability 0.525; seed-level exploitability ranges from 0.172 to 0.808. The short-run result is seed-variable, not uniformly robust ([F10 seeds](#f10-seeds)).
- F14 selected v2d over thesis/no-fix using the registered G1+G2 sum (+0.215 vs -0.250). Its RLS arm's same-rules-exploiter exploitability is 0.009 at 13 stages and 0.050 at 26 stages (F8 0.373); the longer schedule does not improve this measure. Each pursuer faces its own trained exploiter, not a common attacker, so this is empirical, training-budget-limited exploitability, not an exact best-response guarantee ([F14](#f14)).
- Under the reference papers' protocol (9 x 300M) every self-play pursuer is ~fully exploitable (0.94-0.98; F2c, F3, F5, F6, F6b) and the exploiters win almost only by making it crash (97 % in F2c), a near-miss dive at a low evader. Inside the campaigns each evader stage lures the current pursuers (0.79-0.99 crash) and the next pursuer stage patches it; pool-trained pursuers are not lured (crash <= 0.03) ([F5 post-hoc](#f5-posthoc)).
- A 0.15 m training radius, with or without a pursuer floor penalty, does not remove the weakness (exploitability 0.963 / 0.968 vs exploiters trained under the 0.15 m rules, 1 seed per arm). **Decision rule: the rules stay** (0.10 m, no floor penalty) ([F7](#f7)).
- Under Roncero et al.'s reward and episode endings (26 stages x 50M, 2 seeds) the exploit disappears: no evader stage lures, and a thesis-rules exploiter crashes the final pursuer in only 0.010 / 0.030 of episodes (F3 hedge 0.975 / 0.988). Vs F3 hedge: held-out RL +0.157 / +0.060, exploitability 0.631 / 0.513 by near-miss timeouts. The game stays as transitive as F3's ([F8](#f8), [post-hoc](#f8-posthoc)).
- Against the final evaders of 16 other campaigns the final F8 pursuer beats Hedge's by +0.189 / +0.126, and F8 already beats Hedge's final pursuer at stage 8 (250M pursuer frames vs Hedge's 1.5B) ([F8d](#f8d)).
- One Roncero component at a time (1 seed): **the control arm (thesis rules, GAE truncation fix, 13 x 50M) is already hardly lurable** (lure 0.36, exploiter crash 0.056, exploitability 0.440); removing the timeout terms restores luring (0.75; exploiter crash 0.955); truncation endings stop evaders from learning to lure (0.03) but leave the pursuer lurable (0.834) ([F9](#f9)).
- **The GAE fix is not necessary for seed-0 lure resistance, but the shorter schedule is not sufficient across seeds:** F10 seed 0 has exploiter crash 0.031 and exploitability 0.172 without the fix, while seeds 100/200 have crash 0.825/0.572 and exploitability 0.808/0.597. F10's three-seed mean exploitability is 0.525 versus F13's 0.699 with the fix; the comparison is descriptive and does not establish a seed-robust schedule-only cure ([F10](#f10), [F10 seeds](#f10-seeds)).
- Plain v2d (26 x 50M, original 2-seed F11 comparison): the pursuer resists a v2d-rules exploiter (crash 0.016 / 0.028) but **is lured by a thesis-rules exploiter (crash 0.309 / 0.636; F8 0.010 / 0.030, F10 seed 0 0.031)**. Held-out RL is 0.875/0.869 and strong-finals J 0.845/0.751, below the corresponding F8 values. This negative plain-policy comparison is distinct from F14's later 3-seed, estimator-equipped comparison and its same-rules G2 metric ([F11](#f11), [F14](#f14)).
- **F13 (original thesis rules, 13 x 50M, GAE fix; 3 seeds including reused F9 control):** F11 v2d beats F13 on all four registered mean measures, which led to resuming F12 under v2d and completing its follow-up in F14. This is descriptive (3 vs 2 seeds): held-out RL means are nearly tied (0.872 vs 0.871), and F13's two new seeds missed the registered held-out-RL and exploiter-crash thresholds ([F13](#f13), [F14](#f14)).

**Capture radius 0.15 m** (0.15 m convention; F6b added 2026-11-10; F8 reports both radii itself)
- Most directions hold; many 0.10 m gaps were partly final-approach precision.
- RQ1: QD-DPP still beats the hardness samplers on a fixed pool and still not uniform (D1); Hedge - uniform in self-play shrinks to held-out RL +0.022 (F3). Exploitability falls to 0.09-0.22 pool-trained (D2) and 0.50-0.81 in self-play (F3).
- RQ2: the acceleration input still dominates but less (train +0.153, exploiters +0.180; F1). Under noise RLS - frozen gains less (train +0.072, CI includes 0; exploiters +0.073; A3c). F5's clean held-out RL gain shrinks to +0.021; F4 nf - ema held-out RL becomes significant (+0.170 [+0.028, +0.404]) and the exploitability difference disappears.
- Diagnostics and F2c: the adaptation gap rests on 2 exploiters (X3); gate G1 still passes (X4); the game is more transitive (X1). F2c acc exploitability 0.327 vs plain 0.746 (one exploiter each).
- F14's conclusion is unchanged: RLS G1/G2 gaps are -0.023/+0.120 at 13 stages and -0.019/+0.107 at 26 stages; longer training does not make both positive ([F14](#f14)).

**Completed / open (updated 2026-11-16 12:03 KST)**: F14 and the F15 switch-baseline evaluation are complete. F15 reused 36 audited F14 cells and added 12 F8 evaluations; all four arm smoke checks passed. Results are descriptive over three training seeds and do not establish a causal or seed-robust F8-vs-RLS difference. [F17](RESEARCH_PLAN.md#f17) (F8 rules + learned acceleration estimator/RLS on the pursuer; tests whether summary row 10's rule confound hides an estimator effect on G1/G2) is registered and running; no F17 results yet. F16 has since completed (see the F16 paragraph below). Default held-out test for new experiments: v10 + F8d's 16 strong finals. Other open items remain separate: opponent sensor noise (A3b-d, F4, F5; audit), seed-CI method, F5 Exp 2 (paused), exploiter-augmented pool, and the F16 sampler/diversity comparison.

**F16 complete (2026-11-25):** Hedge vs QD-DPP vs PSRO under Roncero's rules, three paired seeds; PSD was dropped after its smoke (amendment 1). See [F16](#f16). **Running:** [F22](RESEARCH_PLAN.md#f22), a training-only F14-style RLS-26 campaign in a 2 m-ceiling arena (seed 0; deployment candidate, no predictions).

## Contents

- Cross-experiment: [Self-play synthesis](#synthesis) · [Relation to the reference papers](#refs)
- Diagnostics: [X0 replay](#x0) · [L0 literature](#l0) · [X1 cross-play](#x1) · [X2 descriptors](#x2) · [X3 gap](#x3) · [X4 oracles / G1](#x4)
- RQ1 on a fixed pool: [D1 sampler](#d1) · [D1b duplicates](#d1b) · [D1c no floor](#d1c) · [D2 exploitability](#d2)
- RQ2 opponent model: [A1a](#a1a) · [A1b](#a1b) · [A2a](#a2a) · [A2b](#a2b) · [A3a](#a3a) · [A3b](#a3b) · [A3c](#a3c) · [A3d](#a3d) · [A3e](#a3e) · [A3f](#a3f)
- Final runs on a fixed pool: [F1](#f1) · [F2a](#f2a)
- Self-play: [F2b / F2c](#f2) · [F3](#f3) ([transitivity](#f3-posthoc)) · [F4](#f4) · [F5](#f5) ([post-hoc](#f5-posthoc)) · [F6](#f6) · [F7](#f7) · [F6b](#f6b) · [F8](#f8) ([post-hoc](#f8-posthoc), [F8d](#f8d)) · [F9](#f9) · [F10](#f10) ([three seeds](#f10-seeds)) · [F11](#f11) · [F13](#f13) · [F14: generalization, exploitability and policy switches](#f14) · [F15: switch baseline](#f15-switch-baseline) · [F16: population methods under Roncero's rules](#f16) · [F17](#f17-roncero-acc) · [F18](#f18) · [F19](#f19) · [F20](#f20) · [F21](#f21) · [F23](#f23) · [F24](#f24) · [F31/F32](#f32) · [F34/F38 estimator](#f38) · [F39 head-to-head](#f39) · [F40 readout rules](#f40) · [F41 OPEN EPN](#f41) · [F35-F37 final evaluation](#f37) ([stage-23 re-analysis](#final-s23)) · [audit 2026-11-10](#audit-2026-11-10)
- Follow-up: [D6 uniform GRU + RLS](#d6-uniform-gru-rls)

<a id="d6-uniform-gru-rls"></a>
## D6: uniform GRU estimator + live RLS

Three V7 self-play campaigns, seeds 0 / 100 / 200, 26 x 50M frames, uniform opponent sampling and thrust ratio 1.0; F38b's capped GRU and tuned live RLS in training and evaluation. Two-stage smoke passed; all 78 checkpoints and training/evaluation worker settings were audited. All 81 evaluation jobs completed, including six new 100M-frame exploiters. Across the 216 new matchup records, the minimum is 3,270 episodes; nine matching F25 records were reused for the cross-variant bank. No frozen-RLS evaluation was requested. No predictions were registered. Raw per-seed records, exact values and bootstrap intervals: [results.json](D6_uniform_gru_rls/results.json); [summary](D6_uniform_gru_rls/summary.md).

| Metric | Mean [95% seed bootstrap CI] | s0 / s100 / s200 |
|---|---:|---|
| Post-switch J | 0.678 [0.629, 0.763] | 0.763 / 0.642 / 0.629 |
| Failure-penalized switch time (s) | 6.344 [5.163, 7.857] | 5.163 / 6.010 / 7.857 |
| Exploitability, thesis-rule | 0.889 [0.852, 0.963] | 0.852 / 0.963 / 0.852 |
| Exploitability, Roncero-rule | 0.673 [0.454, 0.859] | 0.454 / 0.859 / 0.706 |
| Final-set J, stage-23 | 0.648 [0.557, 0.771] | 0.771 / 0.557 / 0.615 |
| Legacy cross-bank J, stage-23 | 0.550 [0.465, 0.594] | 0.594 / 0.590 / 0.465 |
| Legacy common-bank J, stage-23 | 0.554 [0.430, 0.621] | 0.621 / 0.611 / 0.430 |
| APF J | 0.925 [0.872, 0.962] | 0.941 / 0.872 / 0.962 |
| Cross-variant J | 0.634 [0.518, 0.791] | 0.791 / 0.518 / 0.593 |
| Cross-seed J | 0.460 [0.278, 0.637] | 0.637 / 0.465 / 0.278 |

Paired D6 minus uniform MLP + RLS: post-switch J -0.139 [-0.242, -0.061], per seed -0.061 / -0.242 / -0.114; failure-penalized time +2.023 s [+0.738, +2.764]; legacy common-bank J -0.125 [-0.137, -0.105], per seed -0.105 / -0.132 / -0.137. Thesis-rule exploitability changes by +0.152 [-0.062, +0.325] and Roncero-rule by -0.044 [-0.132, +0.112], both mixed across seeds. D6 minus uniform fixed MLP has common-bank J -0.031 [-0.159, +0.054], mixed signs. D6 minus uniform Plain has post-switch J +0.193 [+0.017, +0.339] and final-set J +0.078 [+0.005, +0.224], both positive on all three seeds; common-bank J +0.091 [-0.009, +0.203] is mixed. Intervals over only three seeds are coarse.

The cross-variant bank has 12 opponents (three F25 plus all nine evaders from the existing uniform arms), whereas the existing arms' banks contain nine; these are arm-specific descriptive scores, not paired cross-arm contrasts. In-campaign P24 versus E23 J is 0.652 / 0.768 / 0.265; the opponents differ by campaign. F39's fixed-GRU arm used Hedge, so D6 versus F39 changes both sampler and RLS and cannot isolate RLS. No uniform fixed-GRU training arm was run.

<a id="synthesis"></a>

## Self-play synthesis: RQ1 and RQ2 from the self-play campaigns only (0.10 m; updated 2026-11-16)

Only the self-play campaigns at the 0.10 m training radius: F2b / F2c, F3, F4, F5 Exp 1, F6, F6b, F8-F14, and X2's analysis of the earlier self-play pools. Fixed-pool experiments and F7 (trained for 0.15 m) are left out. The original F2-F6b sampler results are retained; F8-F14 test changed rules/schedules and estimator arms, not a new sampler comparison. Numbers are copied from the sections below; their 0.15 m versions are there.

**How much the evidence can carry.** F2b / F2c (1 campaign per arm), F3, F6 and F6b (2 seeds each): descriptive, no difference can be called supported. F5 Exp 1 (3 seed pairs): a CI that excludes 0 counts as supported, with coarse CIs and the disclosed optional-stopping risk of amendment 2. F4 (3 seeds per arm) supplies inferential comparisons. F14 is exploratory after inspecting earlier results, with three training seeds and descriptive contrasts; its large episode counts do not remove training-seed uncertainty. RQ1 still rests on descriptive self-play results; RQ2 has CI-backed evidence from F4/F5 and additional descriptive evidence from F14.

**RQ1: does quality + diversity opponent sampling give a more robust pursuer than hardness-only sampling? In self-play: no. Roncero's Hedge is the best sampler; more evader diversity goes with a weaker pursuer.**

| evidence | result |
|---|---|
| Self-play pools are redundant (H1a) | Yes: 22 RL evaders from three campaigns = 3.8 effectively distinct behaviours (X2); F3 arm means 2.35-2.99 of 4 per campaign |
| Best sampler (F3, sampler on both roles, 2 seeds) | Hedge: vs uniform held-out RL +0.100, worst held-out cluster +0.161, positive on both seeds |
| QD-DPP (F3) | Not better than uniform (held-out RL -0.041, worst cluster -0.052); below Hedge (-0.140 / -0.213) |
| PFSP, hard opponents only (F3) | Most diverse evaders (Vendi +0.529 vs uniform), most specialised pursuer (other campaigns' evaders -0.226) |
| Diversity term in evader training (F6, Hedge + PSD-PSRO) | Evaders more diverse (Vendi 3.253 vs 2.499); pursuer much weaker (held-out RL -0.262, other campaigns' evaders -0.471) |
| Redesigned diversity term (F6b, 2 seeds) | Did not increase diversity (Vendi 2.365 vs 2.499); held-out RL -0.128, worst cluster -0.190, other campaigns -0.002 vs Hedge. In-campaign lure crash rates restored to 0.949-0.991. |
| Exploitability | 0.97-0.98 for every sampler (F3); 0.979 for F6 and 0.983 for F6b: no sampler or diversity term changes it materially |

- H1c (QD sampling improves the worst case and lowers exploitability) did not hold in self-play.
- H1b (robustness to duplicated opponents) was tested on a fixed pool only (D1b, D1c), not in self-play.

**RQ2: does an opponent model / online adaptation help? Results depend on the protocol: F5 improves held-out performance without lowering exploitability; F14's RLS-trained arm improves over no-RLS training, with only a small incremental live-update benefit. It still does not beat F8 on combined generalization.**

| evidence | result |
|---|---|
| Finite-difference acceleration input (F2c, 1 seed per arm) | Held-out RL +0.116, test set +0.069; worse vs the other campaign's evaders (0.741 vs 0.863) and the train pool (-0.106); exploitability 0.965 vs 0.974; the acc campaign barely leapfrogs |
| Learned acceleration estimate + RLS, clean (F5 Exp 1, 3 pairs) | Held-out RL **+0.091 [+0.055, +0.116]**, worst cluster **+0.128 [+0.042, +0.174]**, positive on all 3 pairs; other campaigns' evaders -0.027 (CI includes 0); exploitability 0.957 vs 0.974 |
| Online adaptation, RLS vs the same estimator frozen (F5) | Clean: -0.001 on held-out RL. Under eval noise: held-out RL +0.031, other campaigns' evaders **-0.103 [-0.140, -0.069]** |
| Sensor noise at eval only (F5) | Learned estimate below plain vs self-play evaders (other campaigns **-0.140 [-0.232, -0.065]**); finite difference collapses (-0.472, 1 seed) |
| Noisy training, no true velocity (F4, 3 seeds) | Learned estimators vs EMA filter: other campaigns' evaders **+0.196 [+0.132, +0.291]**, X3 exploiters **+0.441 [+0.254, +0.541]**, held-out RL +0.122 (CI includes 0); but more exploitable, **+0.197 [+0.125, +0.277]** (0.872 vs 0.675), by pursuer crash in 2 of 3 seeds |
| Selected v2d rules, 13/26 stages (F14, 3 seeds) | RLS G1/G2 gaps vs F8: -0.050/+0.364 at 13 stages, -0.035/+0.323 at 26. RLS - no-RLS G1: +0.087/+0.140. Same-rules-exploiter exploitability: RLS 0.009/0.050 vs no-RLS training 0.465/0.273; the attackers are separately trained against each pursuer. |
| Live RLS updates during learned-policy switches (F14) | RLS - frozen-at-evaluation post-switch J/capture: +0.004/+0.003 at 13 stages, +0.009/+0.009 at 26. RLS - no-RLS training at 26 stages: +0.156/+0.141. Training-arm gains are much larger than the incremental live-update margin. |

- Held-out gains appear in F2c, F5 (clean) and F4 (noisy), but do not imply general robustness. In F14, RLS improves over the no-RLS-trained estimator arm yet still trails F8 on the strong held-out set (-0.103 at 26 stages); its cross-campaign gap is positive (+0.034).
- F5's clean live-update effect is negligible and its noisy cross-campaign effect negative, unlike A3c. F14 adds small positive policy-switch effects under a different protocol; it does not reproduce A3c's sensor-noise result.
- H2a / H2b (adaptation gap, oracles) were measured on a fixed pool only (X3, X4).

**Common to both questions.** The older 9 x 300M campaigns (F2c, F3, F5, F6, F6b) stay ~0.94-0.98 exploitable, mostly by pursuer crash; this is not a universal ceiling for self-play. F8 changes rules and schedule and removes the crash exploit on its original two seeds. F9/F10 seed 0 show that the GAE fix is not necessary for lure resistance at 13 x 50M, but F10/F13 seed expansion shows that the short schedule alone is not reliably sufficient. F14 separates generalization from same-rules exploitability: the RLS arm improves the latter relative to F8 without closing the strong held-out deficit. Neither more measured opponent diversity nor more training stages alone establishes a generally robust pursuer.

<a id="refs"></a>

## Relation to the reference papers (updated 2026-11-16 06:34 KST)

Reference papers (the thesis is positioned against these three): **[AgilePE]** Tang et al. 2026, arXiv:2608.14135; **[Roncero]** Sanchez Roncero et al. 2026 (AMSPBH), arXiv:2506.02849v3; **[Gavin]** Gavin & Bronz, ICUAS 2026 (DOI 10.1109/ICUAS69441.2026.11598610). Numbers are **not** comparable across papers (different arenas, capture definitions, metrics, simulators); the comparison is between *claims and mechanisms*, tested in our setting. "Status" says whether our data agrees, disagrees under our protocol, extends the claim, or does not test it.

**Setting comparison**

| | ours | Roncero | AgilePE | Gavin |
|---|---|---|---|---|
| game | 1v1 | 1v1 | 1v1 | 3v1, net capture |
| platform / sim | Crazyflie, OmniDrones (Isaac) | Crazyflie brushless, Isaac Lab | quadrotor, OmniDrones + RK4 kinematic backend | quadrotor, JAX sim |
| arena | 4 x 4 x 2.9 m | 4 x 5 x 2 m | 6 x 6 x 3 m | 32 x 32 x 16 m (evader 12 x 12 x 6) |
| action / rate | CTBR, 50 Hz | CTBR, 50 Hz (500 Hz rate loop) | CTBR, 60 Hz | CTBR, 100 Hz |
| pursuer observes | own state, opponent rel. position + velocity (full state, memoryless MLP) | same (memoryless MLP) | own state + **temporal window** of opponent state, FOV-masked | own state, opponent rel. position + velocity |
| opponent sampler | uniform, win-rate softmax, multi-metric softmax, QD-DPP (ours) | Hedge over win rate (gamma 0.7, eta 2) | PFSP over win rate | PFSP over outcome score (time + crash), f = (1-x)^2, 50 % latest |
| outcome metric | J = capture + evader crash + evader OOB | pursuer win = capture or evader OOB | in-FOV rate, capture rate | catch / evade / crash rates, censored time to catch |
| seeds, episodes | 3-5 seeds, >= 2048 eps per pair (typ. ~5k) | 3 seeds, 3072 eps per matchup | not stated | not stated, 10k eps per pair |
| real hardware | **no** | yes (42 flights) | yes | no |

All numbers in this table are at the 0.10 m training radius. At 0.15 m (see the Summary and each section) rows 1, 6 and 7 weaken: Hedge - uniform in self-play +0.022 on held-out RL, acceleration input +0.153 train / +0.180 exploiters, RLS - frozen under noise +0.072 train (CI includes 0). Exploitability values at 0.15 m are lower bounds (exploiters trained for 0.10 m); F7 shows that exploiters trained under 0.15 m rules still fully exploit self-play pursuers trained for 0.15 m.

**Claims and what our data shows** (rows 1-9 retain the earlier experiment-specific comparisons; row 10 and the scope note update the conclusions through F14)

| # | claim in the reference papers | our evidence | status |
|---|---|---|---|
| 1 | Prioritising hard opponents (Hedge / PFSP) improves on uniform population sampling. Roncero Fig. 5: Hedge beats uniform AMSPB by +0.05 to +0.27 win rate in 8 of 9 settings (3 seeds). AgilePE: PFSP stronger than FSP (single runs). | D1 (5 seeds, fixed 20-evader pool), minus uniform: win-rate softmax (S-W, closest to Hedge/PFSP) train **-0.054 [-0.081, -0.026]**, held-out RL **-0.088 [-0.145, -0.035]**, worst held-out cluster **-0.088 [-0.147, -0.030]**, worse on 5/5 seeds; multi-metric softmax (S-M, closest to Gavin's outcome score) train **-0.150 [-0.259, -0.047]**, exploiters **-0.166 [-0.302, -0.047]**, held-out RL -0.143 [-0.306, +0.021]. D2: no sampler lowers exploitability. Self-play, sampler on both roles (F3, 2 seeds): Hedge beats uniform on held-out RL (+0.100) and the worst held-out cluster (+0.161) on both seeds; PFSP without a uniform share is mixed on held-out RL (+0.038) and much worse against other campaigns' evaders (-0.226). | **Replicates directionally in self-play (Hedge, F3, 2 seeds), not on a fixed pool (D1).** PFSP without a uniform share specialises (F3, D1c). The fixed-pool test differs: one pursuer against a fixed pool (no co-evolving generations), uniform floor 0.5 (Roncero 0.7), softmax (T = 0.9) instead of a power eta = 2. Latest-opponent-only self-play (Roncero's AMSDRL, Gavin's SP) was not run, so "population beats latest-only" is not tested. D1c (exploratory): with **no** uniform floor hardness prioritisation collapses (train -0.29), in line with Roncero's advice to keep gamma large; a warning for PFSP without a uniform share (AgilePE does not report one). |
| 2 | Self-play with PFSP "sustains tactical diversity" (AgilePE); the population "contains distinct pursuit and evasion behaviours" (Roncero). Neither paper measures diversity. | X2: 22 RL evaders from three self-play campaigns = **3.8 effectively distinct behaviours** (Vendi score), 7 clusters; consecutive stages are 36 % closer than random same-campaign pairs. F3 (2 seeds): evader Vendi per campaign (max 4) pfsp 2.985 > hedge 2.499 ~ uniform 2.456 > qd_dpp 2.350; pfsp - uniform +0.529 on both seeds. F6: a PSD-PSRO diversity term on Hedge raises Vendi to 3.253 (+0.754), but the term was saturated (a survival bonus), its evaders stopped luring, and its pursuer is much weaker (held-out RL -0.262, other campaigns' evaders -0.471). F6b (redesigned, unsaturated): the evaders keep luring but Vendi is 2.365 vs Hedge 2.499, and the pursuer stays below Hedge on held-out RL (-0.128, mixed seeds). | **Extends:** first quantitative measure; the pool is diverse across campaigns but highly redundant within one. **Consistent with AgilePE:** PFSP self-play produces the most diverse evaders (F3), but its pursuer is the most specialised. **More evader diversity does not by itself give a better pursuer** (F3 pfsp, F6), and a diversity term weak enough to keep the evaders effective adds no diversity (F6b). |
| 3 | Our addition: sample by quality *and* diversity (QD-DPP). No reference paper uses diversity in sampling. | D1: QD-DPP beats both hardness samplers (vs S-M held-out RL +0.185 [+0.110, +0.259]; vs S-W +0.131 [+0.038, +0.223]) but is **not** better than uniform (+0.042 [-0.069, +0.131]). D1b: bounds the sampling mass of duplicates, does not protect performance. F1: no sampler effect once the acceleration input is present. D2: not less exploitable. F3 (self-play, 2 seeds): not better than uniform (held-out RL -0.041, worst cluster -0.052), below Hedge (-0.140 / -0.213), least diverse evaders (Vendi 2.350). F6 / F6b: see row 2. | **New, negative:** diversity repairs the damage of badly tuned hardness prioritisation on a fixed pool (D1); in self-play it is no better than uniform and worse than Roncero's Hedge (F3). |
| 4 | Population training generalises to unseen opponents (Roncero: unseen APF evader; Gavin: SP/PFSP pursuers vs other evaders). | Scripted opponents: held-out scripted evaders are neutralised at J 0.99-1.00 by every pursuer. Learned opponents: against the independent v10 lineage the generalist loses up to 0.37 J to a specialist; fresh exploiters reach J 0.22-0.43 against it (X3); mean exploitability per sampler 0.44-0.69 (D2). With the reference papers' co-evolution protocol (F2b/F2c, 1 seed per arm) the final pursuers neutralise held-out scripted evaders at only 0.83-0.88 and the train pool's v9 evaders at 0.34-0.48, and are **~fully exploitable (0.97)** by pursuer crash (97 %); so is every later self-play pursuer (F3c 0.97-0.98; F5 Exp 1 0.95-0.97; F6 0.98), and a 0.15 m training radius does not change this (F7: 0.963 / 0.968). **Under Roncero's own reward and episode endings (F8, 2 seeds) the crash exploit disappears**: a thesis-rules exploiter crashes the final pursuer in only 0.010 / 0.030 of episodes, the pursuer beats F3 hedge on held-out RL (+0.157 / +0.060), and exploitability is 0.631 / 0.513 by near-miss timeouts. F9 (1 seed): the thesis rules with the GAE truncation fix and 50M-frame stages are already hardly lurable (exploiter crash 0.056); without the timeout terms the pursuer is lurable again (0.955). Gavin's rules give the evader the same lure incentive as the thesis rules (literature notes). | **Consistent for scripted, contradicted for learned opponents.** None of the three papers reports exploitability or held-out RL lineages; under their protocol the gap is larger, not smaller. **Extends Roncero:** his rules remove the crash exploit that the thesis and Gavin's rules allow and give a pursuer that generalises better than Hedge under the thesis rules (F8); part of the effect comes from the training setup (GAE truncation fix, 50M-frame stages; F9). |
| 5 | Seeds may converge to different strategies (Roncero, limitations). | Generalist (uniform sampler) train J 0.56-0.87 across 5 seeds; held-out generalisation is **bimodal per seed**: 1-2 of 5 seeds fail on all later v10 evaders (J 0.10-0.29) while the others reach 0.74-0.97 (F1). | **Extends:** quantifies it; with 3 seeds (Roncero) effects of +/- 0.1 can come from one seed. |
| 6 | Observation design: Roncero and Gavin give the pursuer opponent position + velocity to a memoryless MLP; Gavin leaves "trajectory prediction" out of scope; AgilePE adds a temporal window of opponent state. | Adding the opponent's acceleration (finite difference of two consecutive observations) is the **largest effect in this thesis**: train 0.722 -> 0.940 (+0.199 [+0.128, +0.270]), exploiters 0.497 -> 0.983 (+0.464 [+0.239, +0.638]), held-out RL 0.634 -> 0.838 (CI includes 0, bimodal seeds) (F1, 5 seeds). A learned estimate does the same (A2b: within +/- 0.04, n.s.). Exploitability 0.672 -> 0.397, paired -0.275 [-0.522, -0.044] (F2a). A raw 10-step history stack (our analogue of a temporal window) is *worse* than no history (train -0.254 [-0.355, -0.152]) (A1b). Under co-evolution the gain is smaller: F2c (1 seed per arm) held-out RL +0.12, whole test set +0.07, worse on the other campaign's evaders (0.74 vs 0.86), exploitability 0.965 vs 0.974; F5 Exp 1 (learned estimate, 3 pairs) held-out RL +0.091 [+0.055, +0.116], worst held-out cluster +0.128 [+0.042, +0.174], other campaigns' evaders -0.027, exploitability unchanged (0.96 vs 0.97). At 0.15 m the held-out gain shrinks to +0.021. | **New:** a memoryless pursuer with position + velocity (Roncero, Gavin) is limited by the missing opponent acceleration far more than by opponent sampling, when trained against a fixed pool; under co-evolution the gain is smaller, limited to held-out evaders, largely final-approach precision (0.15 m re-score), and it never lowers exploitability. Caveat: AgilePE's window length and architecture are not given, so the history-stack result is not a test of AgilePE itself. |
| 7 | Future work in Roncero: online adaptation, recurrent policies. | Noise-free, online RLS adaptation of a learned opponent model adds nothing in closed loop (A1b, A2b); a random reservoir (ESN) is worse than no adaptation. **Under sensor noise it helps**: RLS vs frozen basis +0.09 train, +0.24 exploiters, CIs exclude 0 (A3c, policies trained noise-free). Recurrent policies (GRU) **not tested**; a recurrent *estimator* (GRU, trained on noisy inputs) is the most accurate opponent-state estimator under noise offline (A3e: velocity -36 % vs the MLP used in closed loop). In self-play (F5 Exp 1, 3 pairs) RLS vs frozen changes nothing clean (all within +/- 0.015); under noise held-out RL +0.031, but other campaigns' evaders -0.103 [-0.140, -0.069]. | **New, conditional:** online opponent-model adaptation pays off under sensor noise against a fixed pool (A3c), not with perfect state (Roncero's setting); in self-play (F5) it does not pay off. |
| 8 | Sensor noise: AgilePE reports robustness under real sensor noise (mocap + IMU); Roncero and Gavin assume perfect state. | With 2 cm / 8 cm/s noise (eval only, policies trained clean) the finite-difference acceleration input collapses (train 0.94 -> 0.33, below the plain pursuer 0.70); the learned estimator + RLS keeps 0.80 and beats it by +0.47 train / +0.38 held-out RL / +0.49 exploiters (A3c, 5 seeds). Without any evader velocity every pursuer is weak (~0.29) (A3b); an *estimated* velocity from noisy positions gives train 0.29 -> 0.38-0.40 (true velocity 0.62), no gain on held-out RL (A3d). Self-play with noise in training and evaluation (F4): learned estimators generalise better than the EMA filter (other campaigns' evaders +0.196, X3 exploiters +0.441) but make the pursuer more exploitable (+0.197). Self-play with noise at eval only (F5): the finite-difference pursuer falls below plain (other campaigns' evaders -0.472); the learned estimate is below plain against the self-play evaders (-0.140), through more pursuer crashes with RLS running. | **New:** opponent-acceleration inputs must be learned, not differenced, once sensing is noisy; the perfect-state results of Roncero and Gavin would not transfer to such inputs. Under co-evolution with noisy sensing the learned estimator trades better generalisation for higher exploitability. |
| 9 | Real-world transfer (all three), multi-pursuer coordination (Gavin), FOV-limited sensing (AgilePE). | Not studied. | **Not tested.** |
| 10 | Follow-up to population generalization and online adaptation (rows 4, 6, 7): does estimator + RLS under the selected rules improve on a Roncero-rule pursuer? | F14, 3 seeds, common thesis evaluation endings: at 26 stages, RLS G1 gap -0.035 (strong held-out -0.103, cross-campaign +0.034), G2 same-rules-exploiter J gap +0.323. Policy-switch J improves +0.009 over freezing the same RLS-trained pursuer at evaluation and +0.156 over no-RLS training. | **Mixed, exploratory:** better same-rules-exploiter resistance, not better combined generalization; small incremental test-time adaptation gain. This supersedes the blanket "never lowers exploitability" / "does not pay off in self-play" conclusions in rows 6/7, which describe F2c/F5 rather than F14. Different rules across F8 and v2d and separate exploiters prevent attributing G2 solely to the estimator. |
| 11 | Roncero's Hedge population sampling (row 1) vs diversity-aware sampling and equilibrium-based populations (PSRO; PSD as in the literature notes), under Roncero's own rules. | F16, 3 seeds, common banks: QD-DPP - Hedge final G1 -0.013 (inconclusive), attack-bank worst case notably lower (final -0.250, mixture -0.235, thesis endings, 0.10 m); general-sum PSRO - Hedge G1 -0.231 (notable), because the empirical game's Nash is pure in 34 of 36 generations. PSD was not run (KL objective diverged in the smoke). | **Consistent with Roncero:** Hedge is not beaten by either alternative in his setting. **New, negative for RQ1:** the DPP's diversity term changes sampling by only 2-5 % TV under Hedge quality and does not help; PSRO on shaped general-sum returns collapses to single-opponent best responses. Not a test of PSD. |

**Scope of the older comparisons above.** Rows 4, 6 and 7 retain the original experiment-specific evidence, not universal conclusions about all schedules. F10's three-seed expansion and F14 qualify the earlier seed-0 schedule explanation: short stages can remove luring, but not reliably across seeds; low same-rules exploitability can coexist with a strong-held-out deficit. Roncero-rule F8 here is our implementation in the thesis simulator, not a direct evaluation of the paper's released pursuer.

<a id="x0"></a>

## X0_replay (done 2026-10-26)

Final pursuer of each campaign re-evaluated against 3 RL evaders recorded in its `matchups.json`, with the new multi-episode estimator (cutoff 1500 steps, 4096 envs). Full table: [X0_replay/summary.md](X0_replay/summary.md).

| campaign | reproduced (\|delta capture\| <= 0.05) | max \|delta\| | max \|z\| | verdict |
|---|---|---|---|---|
| v6 | 1 / 3 | 0.906 | 119.7 | **invalid**: evaders leave the arena in 85-99.8 % of episodes under the current env rules; excluded |
| v9 | 3 / 3 | 0.022 | 1.0 | valid |
| v10 | 3 / 3 | 0.009 | 0.8 | valid |
| v11 | 3 / 3 | 0.030 | 2.0 | valid |

- Estimator check (v11): multi-episode capture 0.982 / 0.793 / 0.837 (21.7k-23.6k episodes) vs classic first-episode eval 0.982 / 0.794 / 0.827 (~1.37k episodes). They agree within sampling error.
- Prediction (plan): "v9/v10/v11 within 0.05, v6 fails". **Held.**
- Side observation: `v10/evader:s7` is neutralised only 1.7 % of the time by the v10 final pursuer (capture 0.4 %).

<a id="l0"></a>

## L0 literature / gate G2 (done 2026-10-26)

Notes: [L0_literature/notes.md](L0_literature/notes.md). Novelty verdicts (research agent, arXiv-verified):

| method | novel in general? | novel for agile quadrotor PE? | decision |
|---|---|---|---|
| QD-DPP opponent sampling | likely, as a sampling rule (DPP diversity is known as a best-response regulariser) | yes | keep (main) |
| NF-OA opponent adaptation | mechanism known (Neural-Fly, RMA), not for opponent modelling | yes | keep (main) |
| BayesID | no (BPR / Bayes-ToMoP / GSCU) | likely | dropped to P2 |

<a id="x1"></a>

## X1_crossplay (done 2026-10-26)

14 pursuers (last 4 stages of v9 / v10 / v11 + scripted pure pursuit and APF) x 32 evaders (22 RL + 10 scripted), multi-episode eval, 256-3,482 episodes per cell (median 1,745). Primary metric: neutralisation J. Details: [X1_crossplay/summary.md](X1_crossplay/summary.md), heatmaps `fig_payoff_neut.png`, `fig_payoff_capture.png`.

| subset | additive-logit R² (one strength per player) | rank-reversal fraction (delta 0.1) |
|---|---|---|
| all 14 pursuers | 0.777 | 0.045 |
| RL pursuers only | 0.835 | 0.024 |
| all, capture rate instead of J | 0.831 | 0.014 |

**At 0.15 m** ([R15_rescore/X1_crossplay/summary.md](R15_rescore/X1_crossplay/summary.md); 0.15 m convention):

| subset | additive-logit R² (one strength per player) | rank-reversal fraction (delta 0.1) |
|---|---|---|
| all 14 pursuers | 0.822 | 0.028 |
| RL pursuers only | 0.848 | 0.010 |
| all, capture rate instead of J | 0.883 | 0.005 |

What changes at 0.15 m:
- The game is more transitive; the prediction "Elo R² 0.8-0.9" now holds for all pursuers too (0.822).
- The gain is in the v9 and v11 pursuers (mean J +0.068 to +0.229) and APF (+0.141). The v10 pursuers and pure pursuit change by at most 0.036, so their failures are not near-misses.
- Campaign final pursuers: v9/s20 mean J 0.981, worst evader 0.921 (v9/evader:s11); v11/s12 mean 0.963, worst 0.684 (v9/evader:s17), 0.728 vs v9/evader:s19; v10 pursuers mean J 0.285-0.378, capture <= 0.173. "Some final pursuer < 0.6 vs another campaign's evader" still holds, but only through the v10 pursuers (v10/s12: 0.000 vs v9/evader:s13).
- Hardest evaders are the same three, in the same order: v9/evader:s19 (mean J 0.368), s17 (0.396), s15 (0.439).

Findings (at 0.10 m):

- The game is **mostly transitive**: one strength axis explains 78-84 % of the logit-J variance, and only 1-4 % of (pursuer pair, evader pair) comparisons reverse. Prediction "Elo R² 0.8-0.9": held for RL pursuers (0.835), slightly below for all pursuers (0.777).
- Campaign final pursuers differ strongly. v9/s20: mean J 0.909, worst evader 0.711. v11/s12: mean 0.868, worst 0.216 (vs v9/evader:s19). v10 pursuers: mean J 0.27-0.35, capture <= 0.14 (the no-warm-start campaign did not produce a working pursuer). Prediction "some final pursuer < 0.6 vs another campaign's evader": **held** (v11/s12 0.216 vs v9/s19; all v10 pursuers).
- Hardest evaders across all pursuers: v9/evader:s19 (mean J 0.151), s17 (0.220), s15 (0.285).

<a id="x2"></a>

## X2_descriptors (done 2026-10-26)

Descriptor per evader = response block (J and censored time-to-neutralise vs the 14 X1 pursuers) + trajectory block (mean/std of 9 per-step behaviour features), equal block weights. Details: [X2_descriptors/summary.md](X2_descriptors/summary.md), `fig_mds.png`.

| group | n | Vendi score (effective number of distinct evaders) |
|---|---|---|
| all | 32 | 4.54 |
| RL | 22 | 3.79 |
| scripted | 10 | 1.84 |
| v9 / v10 / v11 | 10 / 6 / 6 | 3.32 / 2.30 / 2.59 |

- Mean descriptor distance: consecutive stages 1.15, any two evaders of the same campaign 1.79, across campaigns 1.83 (consecutive stages are 36 % closer than an average same-campaign pair).
- k-medoids (k = 2..8, silhouette): best k = 7 (silhouette 0.461). Stage-1 evaders of all three campaigns fall together (all seeded from the same scripted opponents); v10 s7/s9/s11 form their own cluster with no training evader in it; v10 s1/s3/s5 share clusters with training evaders.
- Prediction H1a "4-7 clusters, consecutive stages near-duplicates, each campaign covers 2-3 clusters": clusters **held** (7); redundancy **held** (22 RL evaders = 3.8 effective); "2-3 clusters per campaign" **did not hold** (v9 spans 4 clusters, v10 3, v11 3).
- Pre-registered split written to `X2_descriptors/split.json`: train = v9 + v11 RL evaders + {hover, circular, flee, weave} (20); held-out = v10 RL (6) + {zigzag, fast_flee, 4 switch evaders @0.5} (6) + X3 exploiters.
- **Note (added 2026-11-04, after F2c; affects how held-out RL numbers are read):** the v10 RL evaders are **weaker than the train pool's late v9 / v11 evaders for pursuers that never trained on the pool**. v10 is the campaign without warm start whose pursuers never worked (X1: J 0.27-0.35), so its evaders never had to learn the lure-into-crash tactic of late v9 / v11 evaders. Mean J by evader group (late = stage >= 7):

  | pursuers | v9 late | v11 late | v10 late | v10 early |
  |---|---|---|---|---|
  | F2b plain / acc final (self-play, never saw the pool) | 0.28 / 0.12 | 0.34 / 0.15 | 0.65 / 0.83 | 0.91 / 0.96 |
  | X1: last 4 stages of v9 and v11 (trained on v9 / v11 evaders) | 0.51 | 0.60 | 0.82 | 0.91 |
  | X1: scripted pure pursuit / APF | 0.21 | 0.22 | 0.24 | 0.28 |
  | D1 pool-trained (QD / S-M / S-W) | 0.41 / 0.19 / 0.31 | 0.82 / 0.47 / 0.64 | 0.61 / 0.41 / 0.45 | 0.74 / 0.57 / 0.64 |
  | F1 pool-trained with acceleration input (QD_acc / SU_acc) | 0.84 / 0.85 | 0.97 / 0.98 | 0.63 / 0.93 | 0.83 / 0.94 |

  So "held-out RL > train pool" for a self-play pursuer (F2c) reflects an easier held-out set, not better generalisation; for pool-trained pursuers (D1, F1) v10 late is the harder set, as expected for unseen opponents, and scripted pursuers find all groups alike. Not universal: the F4 self-play pursuers score lower on held-out RL than on the train pool. The late v9 / v11 evaders beat the F2b pursuers by making them crash (pursuer crash 0.68-0.89), not by crashing themselves (evader crash + OOB 0.02-0.14 in every group).

<a id="x3"></a>

## X3_gap (done 2026-10-26)

Generalist pi_G = pursuer trained from scratch on the train split, uniform opponents, 150M frames, seeds 0-2. Exploiters = evaders trained from scratch (100M frames) against frozen pi_G seed 0. Specialist = pi_G seed 0 fine-tuned 20M frames on one test evader, evaluated only against that evader. Full table: [X3_gap/summary.md](X3_gap/summary.md).

- Generalist mean J on the train pool: **0.748 / 0.640 / 0.562** (seeds 0 / 1 / 2). Seed variance is large.
- Gap Delta = J(specialist) - J(pi_G seed 0):

| group | evaders | Delta |
|---|---|---|
| held-out scripted (zigzag, fast_flee, 4 switch evaders @0.5) | 6 | -0.001 to 0.001 (pi_G already ~1.0) |
| held-out RL v10 | 6 | 0.013, 0.176, 0.048, **0.341**, **0.365**, **0.313** (s1, s3, s5, s7, s9, s11) |
| exploiters | 3 | **0.759, 0.777, 0.572** (pi_G J 0.239 / 0.220 / 0.427 -> specialist 0.998-0.999) |

**At 0.15 m** ([R15_rescore/X3_gap/summary.md](R15_rescore/X3_gap/summary.md); 0.15 m convention): generalist mean J on the train pool **0.817 / 0.760 / 0.685** (seeds 0 / 1 / 2).

| group | evaders | Delta |
|---|---|---|
| held-out scripted (zigzag, fast_flee, 4 switch evaders @0.5) | 6 | -0.000 to 0.001 (pi_G already ~1.0) |
| held-out RL v10 | 6 | 0.001, 0.015, -0.182, 0.044, 0.106, 0.061 (s1, s3, s5, s7, s9, s11) |
| exploiters | 3 | **0.472, 0.363**, 0.025 (pi_G J 0.528 / 0.637 / 0.975 -> specialist 1.000) |

What changes at 0.15 m:
- The gap shrinks to **2 evaders with Delta >= 0.15** (exploiters g0e0, g0e1; 0.10 m: 7). No held-out RL evader keeps a gap of 0.15 (largest 0.106, v10 s9), because pi_G seed 0 gains more from the wider radius than the specialists do; on v10 s5 the specialist is now worse than pi_G (0.379 vs 0.562). H2a is still supported, but only by the exploiters.
- Predictions: "exploiters Delta >= 0.25 for >= 2 of 3" still **holds**; "held-out RL Delta 0.05-0.2" still does not hold, now because 4 of 6 are below 0.05; "heuristics Delta < 0.05" holds.
- Exploiters are much weaker: against pi_G seed 0 they reach timeout in 2.5-47.2 % of episodes (0.10 m: 57.3-77.6 %), 0 % pursuer crash; g0e2 is no longer an exploiter; against generalist seeds 1-2 they concede J 0.43-0.90.

Findings (at 0.10 m):

- **7 evaders with Delta >= 0.15** (v10 s3/s7/s9/s11, all 3 exploiters). H2a (a real adaptation gap exists) **supported**.
- Exploiters win by evading, not by forcing crashes: vs pi_G seed 0 they reach timeout in 57-78 % of episodes, with 0 % pursuer crash. They also beat generalist seeds 1-2 (J 0.17-0.49) and mostly seed 3 (0.48-0.82), but not seed 4 (0.86-1.00), so they are only partly seed-specific.
- Predictions: "exploiters Delta >= 0.25 for >= 2 of 3" **held** (3/3); "held-out RL Delta 0.05-0.2" **did not hold** (3 of 6 are 0.31-0.37); "heuristics Delta < 0.05" **held**.
- Caveat: specialists were not evaluated on the train pool, so this measures the reachable gain on one evader, not a policy that is good on everything.

<a id="x4"></a>

## X4_oracles (done 2026-10-27 04:43) and gate G1

Pursuers trained like the X3 generalist (train split, uniform, 150M frames, 3 seeds) plus one extra input. Mean J (per-seed in brackets); gap closed = mean over the 7 evaders with Delta >= 0.15 of (J_method - J_M0 seed-mean) / Delta. Full: [X4_oracles/summary.md](X4_oracles/summary.md).

| input | train | held-out RL | held-out scripted | exploiters* | gap closed (n evaders) |
|---|---|---|---|---|---|
| none (M0 = X3 generalist) | 0.650 [0.75, 0.64, 0.56] | 0.473 [0.60, 0.45, 0.37] | 0.998 | 0.309 [0.30, 0.31, 0.32] | 0.00 (7) |
| O1 opponent descriptor (8-D PCA) | 0.541 [0.54, 0.54, 0.54] | 0.430 [0.41, 0.42, 0.47] | 0.995 | n/a | -0.34 (4) |
| **O2a opponent acceleration** (finite difference of true velocity) | **0.939** [0.96, 0.95, 0.91] | **0.773** [0.46, 0.93, 0.93] | 0.992 | **0.973** [0.93, 1.00, 0.99] | **1.08** (7) |
| O2b opponent's latest CTBR command | 0.740 [0.59, 0.81, 0.83] | 0.337 [0.29, 0.35, 0.37] | 0.998 | 0.322 [0.30, 0.25, 0.42] | -0.22 (7) |

\* exploiters were trained against M0 seed 0. Against them, M0 seeds 1-2 reach 0.17-0.49, O2a 0.87-1.00.

**At 0.15 m** ([R15_rescore/X4_oracles/summary.md](R15_rescore/X4_oracles/summary.md); 0.15 m convention):

| input | train | held-out RL | held-out scripted | exploiters* | gap closed (n evaders)\*\* |
|---|---|---|---|---|---|
| none (M0 = X3 generalist) | 0.754 [0.82, 0.76, 0.69] | 0.686 [0.84, 0.65, 0.57] | 0.999 | 0.704 [0.71, 0.68, 0.72] | 0.00 (2) |
| O1 opponent descriptor (8-D PCA) | 0.542 [0.54, 0.54, 0.54] | 0.431 [0.41, 0.42, 0.47] | 1.000 | n/a | n/a (0) |
| **O2a opponent acceleration** (finite difference of true velocity) | **0.987** [0.99, 0.99, 0.98] | **0.848** [0.57, 0.99, 0.99] | 1.000 | **0.997** [0.99, 1.00, 1.00] | **0.94** (2) |
| O2b opponent's latest CTBR command | 0.838 [0.72, 0.90, 0.89] | 0.396 [0.36, 0.40, 0.42] | 1.000 | 0.546 [0.45, 0.45, 0.74] | -0.48 (2) |

\* Against the exploiters, M0 seeds 1-2 reach 0.43-0.90, O2a 0.98-1.00. \*\* Gap closed uses Delta re-computed at 0.15 m (X3 above): only exploiters g0e0 and g0e1 keep Delta >= 0.15. O1 was not evaluated against the exploiters, so it has no gap evaders.

What changes at 0.15 m:
- O2a is still the best input everywhere, but its gain over M0 roughly halves because M0 gains more from the wider radius: train +0.233 (0.10 m: +0.289), held-out RL +0.162 (+0.300), exploiters +0.293 (+0.664). O2a seed 0 is still weak on held-out RL.
- O1 barely moves, so its deficit to M0 grows (-0.213 in distribution; 0.10 m: -0.109). It still collapses on v10 s7/s9/s11 (J 0.001-0.021 on all 3 seeds, vs 0.415-0.937 for M0): not near-misses.
- O2b still helps in distribution (+0.084), hurts more on held-out RL (-0.291; 0.10 m: -0.136), and is now also worse than M0 on the exploiters (-0.158; 0.10 m: +0.013).
- **Gate G1 still passes** (O2a closes 94 % of the gap; bar 30 %), but the gap set shrinks from 7 evaders to 2, both exploiters trained against M0 seed 0 at 0.10 m.

Findings (at 0.10 m):

- **O2a is not privileged**: it is computable from two consecutive full-state observations, but the memoryless MLP pursuer cannot form it. Its large gain (train +0.29, held-out RL +0.30, exploiters +0.66) says most of the X3 "adaptation gap" is **missing opponent state (its current acceleration)**, which a policy needs to intercept a manoeuvring target.
- **O1 hurts and fails catastrophically out of distribution**: J ~= 0.00 against v10 s7/s9/s11 on all 3 seeds (their descriptors are outside the training range), versus 0.20-0.64 for M0. Conditioning on opponent identity overfits.
- **O2b** helps in-distribution (+0.09) but not on held-out evaders (-0.14).
- Caveat: the oracle inputs are noise-free; with sensor noise (velocity std 0.05-0.08 m/s at 50 Hz) a finite difference is very noisy, so F1 must evaluate under observation noise with a filtered estimate.
- Predictions: "O2 helps most (+0.05-0.15)": O2a helped far more (+0.30 to +0.66); O2b did not help on held-out, so the direction held for O2a and the magnitude did not. "O1 helps little in-distribution (< 0.03)": **did not hold** (O1 is -0.11 in-distribution and collapses out of distribution).
- **Gate G1: passed** (an oracle closes >= 30 % of the gap: O2a 108 %). Phase A runs as planned. A1b must beat the O2a / ESO input (reused as baseline "ESO_O2a"), not only M0. M0h (frame stack) and NF-frozen separate "more history" from "online adaptation".

<a id="d1"></a>

## D1_sampler (FINAL: 5 seeds, done 2026-10-27 20:49)

Pursuer trained on the train split (20 evaders), 150M frames, opponent probabilities refreshed every 25M frames (temperature 0.9, uniform floor 0.5). S-U = X3 generalists (seeds 0-4). Mean J, 95 % bootstrap CI over 5 seeds ([D1_sampler/summary.md](D1_sampler/summary.md)):

| sampler | train | held-out RL (v10) | held-out scripted | exploiters* | held-out worst cluster | held-out worst evader |
|---|---|---|---|---|---|---|
| S-U uniform | 0.722 [0.625, 0.813] | 0.634 [0.447, 0.824] | 0.997 | 0.497 [0.306, 0.750] | 0.529 [0.326, 0.750] | 0.345 [0.104, 0.641] |
| S-W win rate | 0.668 [0.552, 0.784] | 0.546 [0.365, 0.761] | 0.995 | 0.466 [0.302, 0.675] | 0.440 [0.236, 0.690] | 0.272 [0.048, 0.604] |
| S-M multi-metric | 0.572 [0.457, 0.700] | 0.492 [0.337, 0.646] | 0.985 | 0.331 [0.161, 0.603] | 0.381 [0.214, 0.563] | 0.202 [0.050, 0.381] |
| **QD-DPP** | **0.752** [0.689, 0.812] | **0.676** [0.533, 0.846] | 0.996 | 0.496 [0.298, 0.750] | **0.556** [0.387, 0.755] | **0.358** [0.146, 0.640] |

\* exploiters were trained against S-U seed 0 (biased against S-U); D2 is the fair test.

Seed-paired differences QD-DPP minus baseline (mean [95 % bootstrap CI], seeds with QD better):

| vs | train | held-out RL | held-out worst cluster | held-out worst evader |
|---|---|---|---|---|
| S-M (current method) | **+0.180 [+0.090, +0.274]** 5/5 | **+0.185 [+0.110, +0.259]** 5/5 | **+0.176 [+0.049, +0.302]** 4/5 | **+0.156 [+0.020, +0.318]** 4/5 |
| S-W (PFSP / Hedge-style) | **+0.084 [+0.010, +0.189]** 4/5 | **+0.131 [+0.038, +0.223]** 5/5 | **+0.116 [+0.023, +0.214]** 4/5 | **+0.087 [+0.024, +0.185]** 5/5 |
| S-U uniform | +0.031 [-0.020, +0.104] 2/5 | +0.042 [-0.069, +0.131] 4/5 | +0.027 [-0.076, +0.105] 4/5 | +0.013 [-0.045, +0.057] 4/5 |

**At 0.15 m** ([R15_rescore/D1_sampler/summary.md](R15_rescore/D1_sampler/summary.md); 0.15 m convention):

| sampler | train | held-out RL (v10) | held-out scripted | exploiters* | held-out worst cluster | held-out worst evader |
|---|---|---|---|---|---|---|
| S-U uniform | 0.818 [0.738, 0.900] | 0.799 [0.655, 0.942] | 0.999 | 0.806 [0.702, 0.924] | 0.702 [0.513, 0.890] | 0.489 [0.195, 0.783] |
| S-W win rate | 0.764 [0.655, 0.866] | 0.698 [0.524, 0.872] | 0.998 | 0.751 [0.584, 0.911] | 0.586 [0.385, 0.808] | 0.328 [0.070, 0.676] |
| S-M multi-metric | 0.666 [0.552, 0.783] | 0.639 [0.457, 0.827] | 0.996 | 0.545 [0.327, 0.807] | 0.518 [0.304, 0.736] | 0.329 [0.073, 0.590] |
| **QD-DPP** | **0.848** [0.793, 0.903] | **0.853** [0.756, 0.948] | 0.999 | **0.824** [0.712, 0.943] | **0.760** [0.627, 0.894] | **0.529** [0.266, 0.792] |

Seed-paired differences QD-DPP minus baseline at 0.15 m (mean [95 % bootstrap CI], seeds with QD better):

| vs | train | held-out RL | held-out worst cluster | held-out worst evader |
|---|---|---|---|---|
| S-M (current method) | **+0.181 [+0.090, +0.270]** 5/5 | **+0.214 [+0.075, +0.350]** 5/5 | **+0.243 [+0.082, +0.416]** 4/5 | **+0.200 [+0.037, +0.391]** 4/5 |
| S-W (PFSP / Hedge-style) | **+0.084 [+0.009, +0.181]** 4/5 | **+0.155 [+0.060, +0.246]** 5/5 | **+0.174 [+0.081, +0.268]** 5/5 | **+0.201 [+0.080, +0.370]** 5/5 |
| S-U uniform | +0.029 [-0.018, +0.094] 2/5 | +0.054 [-0.013, +0.114] 4/5 | +0.059 [-0.003, +0.126] 4/5 | +0.040 [-0.020, +0.087] 4/5 |

What changes at 0.15 m:
- QD-DPP still beats S-M and S-W (all eight paired CIs exclude 0), and the held-out gaps grow.
- QD-DPP vs uniform is still not supported (all four CIs include 0; the worst cluster only just). Seed 3 is still reversed (held-out RL -0.066).
- Hardness-only prioritisation still hurts relative to uniform.
- J against the X3 exploiters rises most: in about 0.3 of those episodes the closest distance was between 0.10 and 0.15 m. QD-DPP now has the highest exploiter J, but the gap to S-U is small.

Sampling distributions (all refreshes, all seeds): effective number of opponents exp(entropy) out of 20: S-W 19.6, S-M 18.8, QD-DPP 19.2; mean max probability 0.062 / 0.081 / 0.085.

- **QD-DPP beats both hardness-prioritised samplers** (S-M, S-W) on train, held-out RL, worst cluster and worst evader; the paired CIs exclude 0 (supported under the plan's rule).
- **QD-DPP vs uniform: not supported** (mean differences +0.01 to +0.04, CIs include 0; seed 3 is reversed). The interim 3-seed reading "QD ahead of every baseline on held-out RL on all seeds" did not survive for uniform.
- Hardness-only prioritisation **hurts** relative to uniform; adding the diversity term repairs this. The advantage is not simply flatter sampling: S-W is flatter than QD-DPP yet worse.
- Caveat: all distributions are close to uniform (uniform floor 0.5, temperature 0.9) while the J differences are large; with seed variance this large, the effect sizes are uncertain even where the CI excludes 0.
- Prediction H1c "QD >= S-M on held-out worst cluster by 0.03-0.08, equal in-distribution": QD's advantage over S-M is larger than predicted (+0.176) and also present in-distribution (+0.180), so the "equal" part **did not hold**.

<a id="d1b"></a>

## D1b_duplicates (done 2026-10-27 06:32; 3 seeds)

Train pool + 5 extra copies of the hardest train RL evader by X3 generalist J (**v9/evader:s15**), i.e. 6 copies among 25 opponents. Samplers S-M and QD-DPP, same settings as D1 (uniform floor 0.5). [D1b_duplicates/summary.md](D1b_duplicates/summary.md).

Sampling mass on the duplicated cluster (5 refreshes x 3 seeds): **S-M 0.255-0.314, QD-DPP 0.199-0.217** (uniform share would be 0.24; the 0.5 uniform floor alone gives the copies 0.12). The DPP bound works as designed.

Performance change caused by duplication (seed-paired, D1b minus D1, mean over 3 seeds; train (D1's train mean also without v9/evader:s15; corrected 2026-11-10, was mixed groups)):

| sampler | train (non-duplicated evaders) | held-out RL | held-out worst cluster | exploiters |
|---|---|---|---|---|
| S-M | -0.187 [-0.340, -0.120, -0.101] | -0.096 [-0.371, +0.051, +0.032] | -0.134 | +0.097 |
| QD-DPP | -0.166 [-0.139, -0.182, -0.177] | **-0.230** [-0.326, -0.226, -0.138] | **-0.237** | -0.198 |

Absolute J under duplication: S-M train 0.411, held-out RL 0.374, worst cluster 0.241; QD-DPP 0.580, 0.370, 0.218.

**At 0.15 m** ([R15_rescore/D1b_duplicates/summary.md](R15_rescore/D1b_duplicates/summary.md); 0.15 m convention). Performance change caused by duplication (seed-paired, D1b minus D1, mean over 3 seeds [per-seed values]):

| sampler | train (non-duplicated evaders) | held-out RL | held-out worst cluster | exploiters |
|---|---|---|---|---|
| S-M | -0.208 [-0.295, -0.178, -0.150] | -0.144 [-0.436, +0.006, -0.001] | -0.173 | -0.016 |
| QD-DPP | -0.165 [-0.123, -0.225, -0.148] | **-0.257** [-0.261, -0.356, -0.153] | **-0.243** | -0.433 |

Absolute J under duplication at 0.15 m: S-M train 0.482, held-out RL 0.481, worst cluster 0.333; QD-DPP 0.679, 0.540, 0.422.

What changes at 0.15 m:
- H1b is still not supported: QD-DPP still loses more held-out J under duplication than S-M.
- S-M's held-out drop grows and now exceeds the predicted 0.05-0.10; it still comes from seed 0 alone.
- In absolute terms QD-DPP is now ahead of S-M under duplication on held-out RL and the worst cluster (at 0.10 m the two were level).
- On the exploiters QD-DPP's drop grows (-0.198 -> -0.433) and S-M's change goes from +0.097 to -0.016.

Findings (at 0.10 m):

- **H1b not supported in performance terms.** Lower sampling mass on the duplicates did not make QD-DPP more robust: it lost more than S-M on held-out evaders (-0.23 vs -0.10). Prediction "S-M drops 0.05-0.10, QD-DPP < 0.02": S-M's drop held (-0.10 held-out, -0.19 train); QD-DPP's **did not hold**.
- Limits of this test: (1) the 0.5 uniform floor is not duplicate-robust and controls half the probability mass; (2) 3 seeds with large seed variance (S-M seed 0 in D1 was an outlier, 0.769 train J), which inflates S-M's apparent drop on seed 0 and nothing else.
- Possible follow-up (not run): D1b with `uniform_mix = 0`.

<a id="d1c"></a>

## D1c_nofloor (done 2026-10-28 19:25; EXPLORATORY, designed after seeing D1b; 3 seeds; no pre-registered prediction)

D1b repeated without the uniform floor (`uniform_mix = 0`): S-M vs QD-DPP, normal pool ("nodup") and the pool with 5 extra copies of v9/evader:s15 ("dup"). Otherwise as D1 (150M frames, refresh every 25M, temperature 0.9). [D1c_nofloor/nodup/summary.md](D1c_nofloor/nodup/summary.md), [dup/summary.md](D1c_nofloor/dup/summary.md).

| pool | sampler | train | held-out RL | held-out scripted | exploiters | worst held-out cluster |
|---|---|---|---|---|---|---|
| nodup | S-M | 0.283 [0.269, 0.307] | 0.363 [0.318, 0.395] | 0.612 [0.539, 0.649] | 0.450 [0.339, 0.554] | 0.230 [0.203, 0.254] |
| nodup | QD-DPP | 0.420 [0.402, 0.455] | 0.390 [0.366, 0.406] | 0.910 [0.875, 0.928] | 0.260 [0.202, 0.326] | 0.273 [0.243, 0.292] |
| dup | S-M | 0.262 [0.211, 0.291] | 0.310 [0.238, 0.360] | 0.473 [0.265, 0.580] | 0.574 [0.521, 0.647] | 0.131 [0.026, 0.208] |
| dup | QD-DPP | 0.387 [0.372, 0.400] | 0.386 [0.374, 0.398] | 0.940 [0.926, 0.950] | 0.336 [0.264, 0.477] | 0.252 [0.237, 0.264] |

Seed-paired differences (mean [95 % CI], 3 seeds):

| comparison | train | held-out RL | worst held-out cluster | exploiters |
|---|---|---|---|---|
| no floor - floor (D1, same seeds), S-M | **-0.315 [-0.527, -0.171]** | -0.107 [-0.330, +0.019] | -0.144 [-0.422, +0.005] | **+0.246 [+0.153, +0.403]** |
| no floor - floor (D1, same seeds), QD-DPP | **-0.326 [-0.404, -0.264]** | **-0.210 [-0.409, -0.067]** | -0.182 [-0.396, +0.005] | -0.139 [-0.401, +0.067] |
| dup - nodup, S-M | -0.022 [-0.057, +0.016] | **-0.053 [-0.080, -0.017]** | **-0.100 [-0.177, -0.026]** | +0.124 [+0.002, +0.309] |
| dup - nodup, QD-DPP | **-0.033 [-0.066, -0.002]** | -0.004 [-0.032, +0.020] | -0.021 [-0.055, +0.013] | +0.076 [-0.062, +0.275] |
| QD - S-M, nodup | **+0.137 [+0.129, +0.148]** | +0.027 [-0.011, +0.080] | **+0.042 [+0.009, +0.080]** | **-0.190 [-0.257, -0.085]** |
| QD - S-M, dup | **+0.126 [+0.081, +0.188]** | **+0.076 [+0.026, +0.161]** | **+0.122 [+0.048, +0.238]** | **-0.238 [-0.380, -0.044]** |

**At 0.15 m** ([R15_rescore/D1c_nofloor/nodup/summary.md](R15_rescore/D1c_nofloor/nodup/summary.md), [dup/summary.md](R15_rescore/D1c_nofloor/dup/summary.md); 0.15 m convention):

| pool | sampler | train | held-out RL | held-out scripted | exploiters | worst held-out cluster |
|---|---|---|---|---|---|---|
| nodup | S-M | 0.332 [0.327, 0.341] | 0.449 [0.399, 0.477] | 0.755 [0.712, 0.808] | 0.466 [0.357, 0.564] | 0.307 [0.242, 0.341] |
| nodup | QD-DPP | 0.466 [0.436, 0.500] | 0.465 [0.457, 0.478] | 0.921 [0.884, 0.950] | 0.441 [0.326, 0.615] | 0.310 [0.274, 0.330] |
| dup | S-M | 0.300 [0.225, 0.344] | 0.386 [0.267, 0.464] | 0.583 [0.307, 0.729] | 0.593 [0.546, 0.661] | 0.241 [0.073, 0.334] |
| dup | QD-DPP | 0.442 [0.412, 0.464] | 0.475 [0.468, 0.484] | 0.952 [0.943, 0.961] | 0.507 [0.436, 0.609] | 0.295 [0.256, 0.356] |

Seed-paired differences at 0.15 m (mean [95 % CI], 3 seeds; floor = D1 at 0.15 m, same seeds):

| comparison | train | held-out RL | worst held-out cluster | exploiters |
|---|---|---|---|---|
| no floor - floor (D1, same seeds), S-M | **-0.358 [-0.546, -0.225]** | **-0.176 [-0.438, -0.023]** | -0.200 [-0.505, +0.006] | -0.002 [-0.282, +0.170] |
| no floor - floor (D1, same seeds), QD-DPP | **-0.379 [-0.424, -0.349]** | **-0.332 [-0.477, -0.234]** | **-0.356 [-0.559, -0.241]** | **-0.368 [-0.629, -0.075]** |
| dup - nodup, S-M | -0.031 [-0.102, +0.018] | **-0.063 [-0.132, -0.014]** | **-0.066 [-0.169, -0.003]** | **+0.127 [+0.008, +0.305]** |
| dup - nodup, QD-DPP | -0.025 [-0.052, +0.029] | +0.010 [-0.006, +0.024] | -0.015 [-0.068, +0.026] | +0.067 [-0.179, +0.283] |
| QD - S-M, nodup | **+0.135 [+0.108, +0.159]** | +0.016 [-0.020, +0.079] | +0.003 [-0.063, +0.088] | -0.025 [-0.151, +0.052] |
| QD - S-M, dup | **+0.141 [+0.068, +0.240]** | **+0.088 [+0.004, +0.204]** | +0.054 [-0.062, +0.283] | -0.086 [-0.184, +0.063] |

What changes at 0.15 m:
- Removing the floor is still harmful, and more clearly so (for QD-DPP all four CIs now exclude 0). S-M's apparent exploiter gain disappears (n.s.); S-M still fails held-out scripted evaders (0.755, against 0.996 with the floor).
- The duplicate-robustness reading still holds but is weaker: duplication lowers S-M's held-out RL and worst-cluster J (CIs exclude 0, the latter only just) and leaves QD-DPP unchanged.
- QD-DPP's advantage over S-M shrinks to train J and held-out RL with duplicates; the worst-cluster advantage is no longer significant.
- QD-DPP's deficit on the X3 exploiters is no longer significant: it was mostly near misses between 0.10 and 0.15 m.

Sampling mass on the duplicated evader (6 copies of 25; uniform share 0.24): S-M 0.29-0.36, QD-DPP 0.16-0.20. Mass on the 4 scripted training evaders (uniform share 0.16 in the 25-opponent pool): 0.03-0.11 per refresh for S-M, 0.07-0.13 for QD-DPP.

- **Removing the uniform floor is harmful for both samplers**: train J drops by about 0.32 for both (CIs exclude 0; D1's train mean also without v9/evader:s15, corrected 2026-11-10). The pursuer is starved of the scripted training evaders (3-13 % of the mass) and even fails held-out scripted evaders (S-M 0.61, against 0.985 with the floor); its J against the training RL evaders also drops (0.15-0.31 vs 0.32-0.72 with the floor). The two D1c runs from 10-27, before any later code change, show the same collapse, so this is not a code-change artefact.
- **Without the floor, the DPP's duplicate robustness shows in performance** (the mechanism H1b predicted): duplication lowers S-M's held-out RL and worst-cluster J (CIs exclude 0) and leaves QD-DPP's unchanged (n.s.). QD-DPP keeps the duplicated evader's mass below its uniform share (0.16-0.20 vs 0.24); S-M inflates it (0.29-0.36).
- QD-DPP is better than S-M on train, held-out scripted and the worst cluster, and **worse on the X3 exploiters** (-0.19 / -0.24).
- Reading: H1b holds as a mechanism only when the hardness term controls most of the sampling mass, which is also the regime where hardness prioritisation is worst. With a 0.5 floor (D1b) the mechanism does not show. Exploratory: designed after D1b, 3 seeds.

<a id="d2"></a>

## D2_exploitability (FINAL: 5 seeds, done 2026-10-28 01:05)

One fresh exploiter evader (PPO from scratch, 100M frames) per D1 pursuer; exploitability = 1 - J(pursuer, its exploiter). [D2_exploitability/summary.md](D2_exploitability/summary.md).

| sampler | exploitability per seed (0-4) | mean [95 % CI] | capture vs exploiter per seed |
|---|---|---|---|
| S-U uniform | 0.697, 0.803, 0.513, 0.644, 0.705 | 0.672 [0.586, 0.745] | 0.25, 0.15, 0.45, 0.24, 0.26 |
| S-W win rate | 0.609, 0.551, 0.460, 0.574, **0.008** | 0.440 [0.219, 0.583] | 0.10, 0.13, 0.12, 0.37, 0.77 |
| S-M multi-metric | 0.830, 0.709, 0.495, 0.709, 0.713 | 0.691 [0.582, 0.782] | 0.15, 0.21, 0.45, 0.25, 0.25 |
| QD-DPP | 0.520, 0.794, 0.791, 0.559, 0.484 | 0.630 [0.513, 0.745] | 0.14, 0.15, 0.15, 0.12, 0.48 |

Seed-paired QD-DPP minus baseline: vs S-U -0.043 [-0.176, +0.129]; vs S-M -0.062 [-0.246, +0.132]; vs S-W +0.189 [+0.007, +0.371].

**At 0.15 m** ([R15_rescore/D2_exploitability/summary.md](R15_rescore/D2_exploitability/summary.md); 0.15 m convention):

| sampler | exploitability per seed (0-4) | mean [95 % CI] | capture vs exploiter per seed |
|---|---|---|---|
| S-U uniform | 0.004, 0.196, 0.015, 0.105, 0.130 | 0.090 [0.029, 0.151] | 0.98, 0.78, 0.95, 0.79, 0.84 |
| S-W win rate | 0.284, 0.253, 0.157, 0.103, 0.000 | 0.159 [0.071, 0.246] | 0.46, 0.45, 0.47, 0.88, 0.81 |
| S-M multi-metric | 0.176, 0.256, 0.062, 0.317, 0.284 | 0.219 [0.130, 0.291] | 0.81, 0.67, 0.89, 0.65, 0.70 |
| QD-DPP | 0.231, 0.015, 0.066, 0.357, 0.037 | 0.141 [0.035, 0.256] | 0.49, 0.95, 0.89, 0.33, 0.94 |

Seed-paired QD-DPP minus baseline at 0.15 m: vs S-U +0.051 [-0.094, +0.196]; vs S-M -0.078 [-0.193, +0.038]; vs S-W -0.018 [-0.146, +0.124].

What changes at 0.15 m:
- Exploitability collapses from 0.44-0.69 to 0.09-0.22: most exploiter wins at 0.10 m were timeouts in which the evader came within 0.15 m. Exploiters trained for 0.15 m would keep more distance, so this does not show that the pursuers are hard to exploit at 0.15 m.
- Still no sampler reduces exploitability reliably (all three QD-DPP paired CIs include 0); the QD-DPP vs S-W difference disappears.
- The ranking changes (S-U lowest, S-M highest, QD-DPP second); with 5 seeds and wide CIs this ordering is not reliable.

Findings (at 0.10 m):

- **No sampler reduces exploitability reliably.** QD-DPP vs uniform and vs S-M: differences not significant.
- S-W's lower mean is driven by seed 4, where the exploiter **failed to learn** (exploitability 0.008, pursuer captures 77 %). Without that seed S-W's mean is 0.548. The QD-DPP vs S-W difference (CI barely excluding 0) therefore says more about one failed exploiter than about the samplers.
- Every pursuer remains highly exploitable (typically 0.5-0.8); exploiters win by evading until timeout.
- Limitation: one exploiter per pursuer. Exploiter training itself is noisy (one of 20 failed), so the measure has extra variance beyond the pursuer seeds.
- Prediction "QD-DPP lowest exploitability, maybe within CI": QD-DPP has the second-lowest mean; differences are within the CIs except vs S-W (opposite direction, driven by a failed exploiter). **Did not hold.**

<a id="a1a"></a>

## A1a_basis (done 2026-10-27 05:22; offline, open-loop)

Trajectories of the X3 generalist (seed 0) vs the train pool and vs the test set (1,024 evenly spaced envs, ~3,000 steps each). Target: evader relative displacement over H steps. The learned basis (BasisNet, 32 features, per-evader heads + shared head) is trained on train-pool trajectories (80 % of envs); RLS (delta, forgetting) is tuned per feature kind and H on the other 20 %; the test set is not used for tuning. Full: [A1a_basis/summary.md](A1a_basis/summary.md); tuned values: `A1a_basis/tuned_rls.json`.

**Run 1 (untuned, pre-registered defaults delta 10, forgetting 0.98) failed** by covariance wind-up (NF+RLS worse than the frozen basis, H 15 test 0.198 vs 0.038 m; diverged across episodes, S2 2.24 m); kept as `summary_run1_untuned.md`. Fix: bounded-covariance RLS (trace <= initial trace) + tuning on train-pool validation envs (plan deviation, §9).

Run 2, mean |y - y_hat| (m) on the **test** set (held-out RL, scripted, exploiters):

| H (steps / s) | CV (const. velocity) | raw RLS | ESN RLS | NF frozen | NF RLS (S1) | NF RLS (S2) |
|---|---|---|---|---|---|---|
| 5 / 0.1 | 0.0098 | 0.0083 | 0.0093 | 0.0044 | 0.0039 | **0.0037** |
| 15 / 0.3 | 0.0740 | 0.0899 | 0.0883 | 0.0376 | 0.0373 | **0.0354** |
| 25 / 0.5 | 0.1799 | 0.2169 | 0.2177 | 0.0984 | 0.0956 | **0.0889** |

- The **learned basis** is the main effect: NF frozen has 45-55 % lower error than CV at every horizon. ESN and raw-history RLS are worse than CV for H >= 15.
- **Online RLS on top of the basis** adds a small, consistent improvement on held-out evaders: S1 -1 % to -11 %, S2 (readout kept across episodes against the same evader) -6 % to -16 % vs NF frozen.
- Pre-registered horizon rule -> **H\* = 5** (largest gain over CV: +0.607).
- Error grows with episode index for every method: a selection effect (envs reaching a high episode index have short episodes), not evidence for or against adaptation.
- Predictions: "NF+RLS < ESN+RLS by 30-50 % at 0.3 s on held-out" **held** (0.0373 vs 0.0883, -58 %, larger than predicted); "NF frozen in between" **did not hold** (NF frozen is nearly as good as NF+RLS); "CV good at 0.1 s" partially (CV beats ESN at 0.1 s, but NF is 2x better).

<a id="a1b"></a>

## A1b_policy (FINAL: 5 seeds, done 2026-10-28 09:58)

Pursuers on the train pool (uniform, 150M frames) with the adapter output appended to the observation: predicted evader displacement over H* = 5 steps (0.1 s), tuned RLS. S1: adapter reset every episode; S2: adapter kept across the episodes of an env (same evader). M0 = X3 generalists (5 seeds). ESO_O2a = X4 acceleration-input pursuers (3 seeds here; the 5-seed version is F1 "SU + acc"). Mean J, 95 % bootstrap CI over seeds ([A1b_policy/summary.md](A1b_policy/summary.md)):

| method | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 | 0.722 [0.625, 0.813] | 0.634 [0.447, 0.824] | 0.997 | 0.497 [0.306, 0.750] |
| ESO_O2a (3 seeds) | **0.939** [0.915, 0.958] | **0.773** [0.461, 0.933] | 0.992 | **0.973** [0.933, 0.996] |
| M0h frame stack | 0.468 [0.446, 0.490] | 0.346 [0.329, 0.370] | 0.998 | 0.614 [0.514, 0.713] |
| ESN S1 | 0.577 [0.508, 0.646] | 0.362 [0.312, 0.409] | 0.996 | 0.333 [0.266, 0.395] |
| ESN S2 | (same policy) | 0.366 [0.316, 0.414] | 0.996 | 0.333 [0.267, 0.391] |
| NF frozen | 0.743 [0.711, 0.775] | 0.481 [0.401, 0.585] | 0.997 | 0.429 [0.266, 0.620] |
| NF-OA S1 | 0.765 [0.736, 0.795] | 0.606 [0.441, 0.781] | 0.997 | 0.549 [0.319, 0.778] |
| NF-OA S2 | (same policy) | 0.604 [0.441, 0.784] | 0.997 | 0.544 [0.311, 0.777] |

\* exploiters were trained against M0 seed 0.

Seed-paired differences (mean [95 % CI]):

| comparison | train | held-out RL | exploiters |
|---|---|---|---|
| NF-OA - M0 | +0.044 [-0.062, +0.155] | -0.028 [-0.312, +0.281] | +0.052 [-0.324, +0.366] |
| NF frozen - M0 | +0.021 [-0.081, +0.115] | -0.153 [-0.372, +0.045] | -0.068 [-0.429, +0.279] |
| NF-OA - NF frozen (online adaptation) | +0.023 [-0.027, +0.073] | +0.125 [-0.117, +0.389] | +0.120 [-0.211, +0.391] |
| NF-OA S2 - S1 (across episodes) | 0.000 | -0.002 [-0.008, +0.006] | -0.005 [-0.013, +0.002] |
| ESN - M0 | **-0.145 [-0.260, -0.029]** | **-0.272 [-0.458, -0.085]** | -0.164 [-0.428, +0.040] |
| frame stack - M0 | **-0.254 [-0.355, -0.152]** | **-0.288 [-0.482, -0.115]** | +0.117 [-0.058, +0.293] |

**At 0.15 m** ([R15_rescore/A1b_policy/summary.md](R15_rescore/A1b_policy/summary.md); 0.15 m convention):

| method | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 | 0.818 [0.738, 0.900] | 0.799 [0.655, 0.942] | 0.999 | 0.806 [0.702, 0.924] |
| ESO_O2a (3 seeds) | **0.987** [0.977, 0.992] | **0.848** [0.566, 0.993] | 1.000 | **0.997** [0.992, 1.000] |
| M0h frame stack | 0.536 [0.505, 0.579] | 0.431 [0.410, 0.453] | 1.000 | 0.828 [0.759, 0.895] |
| ESN S1 | 0.699 [0.642, 0.755] | 0.545 [0.481, 0.608] | 0.999 | 0.631 [0.581, 0.676] |
| ESN S2 | (same policy) | 0.547 [0.480, 0.615] | 0.999 | 0.631 [0.574, 0.678] |
| NF frozen | 0.837 [0.816, 0.868] | 0.701 [0.604, 0.797] | 1.000 | 0.809 [0.697, 0.922] |
| NF-OA S1 | 0.853 [0.824, 0.883] | 0.795 [0.670, 0.925] | 1.000 | 0.856 [0.764, 0.948] |
| NF-OA S2 | (same policy) | 0.791 [0.663, 0.922] | 1.000 | 0.855 [0.762, 0.949] |

Seed-paired differences at 0.15 m (mean [95 % CI]; computed from the per-seed values in [R15_rescore/A1b_policy/results.json](R15_rescore/A1b_policy/results.json) with the same bootstrap):

| comparison | train | held-out RL | exploiters |
|---|---|---|---|
| NF-OA - M0 | +0.034 [-0.065, +0.140] | -0.004 [-0.210, +0.220] | +0.050 [-0.103, +0.182] |
| NF frozen - M0 | +0.019 [-0.069, +0.098] | -0.098 [-0.265, +0.069] | +0.003 [-0.205, +0.199] |
| NF-OA - NF frozen (online adaptation) | +0.016 [-0.026, +0.058] | +0.094 [-0.127, +0.316] | +0.047 [-0.092, +0.152] |
| NF-OA S2 - S1 (across episodes) | 0.000 | -0.004 [-0.011, +0.001] | -0.001 [-0.008, +0.005] |
| ESN - M0 | **-0.119 [-0.215, -0.024]** | **-0.254 [-0.406, -0.101]** | **-0.175 [-0.280, -0.078]** |
| frame stack - M0 | **-0.282 [-0.376, -0.166]** | **-0.367 [-0.499, -0.224]** | +0.023 [-0.076, +0.129] |

What changes at 0.15 m:
- The NF and online-adaptation findings are unchanged: neither NF variant beats M0 (all CIs include 0), NF-OA - NF frozen stays n.s. on every split, and S2 changes J by <= 0.004.
- ESN is now also significantly worse than M0 on the exploiters. The frame stack's exploiter edge over M0 shrinks to n.s. and its train / held-out RL deficit grows. H2c (NF-OA beats ESN) still holds: held-out RL 0.795 vs 0.545.
- ESO_O2a stays first in every column, but its lead on held-out RL is much smaller (0.848 vs 0.795 for NF-OA and 0.799 for M0); on train and exploiters it is still far ahead of every adapter.

Findings (at 0.10 m):

- With 5 seeds **neither NF variant is better than M0** (all CIs include 0); the 3-seed reading "the learned basis helps a little" did not survive (seeds 3-4 of M0 are strong).
- **Online adaptation (NF-OA vs NF frozen) is not significant**; across-episode adaptation (S2) changes J by <= 0.005.
- **ESN and the raw frame stack are significantly worse than M0** on train and held-out RL; the explicit acceleration input remains far better than every adapter (F1).
- J vs episode index rises for every method, M0 included (episode-length selection effect, not adaptation).
- Predictions: "NF-OA closes 20-40 % of Delta in S2": **did not hold**. "ESN about 0": **did not hold** (worse than M0). H2c (NF-OA beats ESN): **supported** (held-out RL 0.606 vs 0.362). H2d (gain grows with experience, vanishes when frozen): **not supported**.
- Design caveat: at H* = 0.1 s the predicted displacement is dominated by relative velocity x 0.1 s, which the policy already observes; A2 retargets the same machinery to the evader's acceleration.

<a id="a2a"></a>

## A2a_nfacc (done 2026-10-27 21:19; offline, open-loop)

Learned estimator of the evader's acceleration: same basis + RLS machinery as A1a, new target = change of the evader's own velocity over the next H steps (H dt x mean acceleration). Same trajectories as A1a; RLS tuned on the train-pool validation envs (20 % of envs not used to train the basis). [A2a_nfacc/summary.md](A2a_nfacc/summary.md). Mean error (m/s); "FD persistence" = last-step finite-difference acceleration held for H steps (the offline analogue of the O2a input); "zero" = constant velocity.

| H (steps / s) | set | zero | FD persistence | NF frozen | NF RLS (S1) | NF RLS (S2) |
|---|---|---|---|---|---|---|
| 1 / 0.02 | val | 0.0363 | **0.0045** | 0.0076 | 0.0054 | 0.0053 |
| 1 / 0.02 | test | 0.0371 | **0.0055** | 0.0088 | 0.0062 | 0.0062 |
| 5 / 0.1 | val | 0.1773 | 0.0522 | 0.0545 | 0.0501 | **0.0471** |
| 5 / 0.1 | test | 0.1803 | 0.0643 | 0.0679 | 0.0603 | **0.0561** |
| 10 / 0.2 | val | 0.3401 | 0.1599 | 0.1442 | 0.1377 | **0.1313** |
| 10 / 0.2 | test | 0.3396 | 0.1885 | 0.1744 | 0.1568 | **0.1488** |

- For one step ahead the finite difference is essentially exact and the learned estimator is worse (+13 % to +60 %). For 0.1-0.2 s ahead the learned estimator beats FD persistence, and online RLS adds to it: at H = 10 on the test set, frozen -7 %, RLS S1 -17 %, RLS S2 -21 %; so here **online adaptation helps clearly** over the frozen basis (-10 % S1, -15 % S2), more than for the displacement target in A1a.
- Pre-registered rule -> **H\* = 10** (val gain over FD: H=1 -0.198, H=5 +0.040, H=10 +0.139).
- Prediction "learned beats FD for H >= 5, small RLS gain": held at H = 10, marginal at H = 5 (S1 -6 %); the RLS gain was larger than "small" (10-15 %).

<a id="a2b"></a>

## A2b_nfacc (done 2026-10-28 21:10; 5 seeds; 3-seed version 11:04 superseded)

Pursuers on the train pool (uniform, 150M frames, noise-free) whose observation includes the **learned estimate of the evader's mean acceleration over the next 0.2 s** (A2a, H* = 10), scaled exactly like the finite-difference input O2a. Frozen basis vs basis + online RLS (tuned). [A2b_nfacc/summary.md](A2b_nfacc/summary.md). Mean J, 95 % bootstrap CI over 5 seeds:

| method | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 | 0.722 [0.625, 0.813] | 0.634 [0.447, 0.824] | 0.997 | 0.497 [0.306, 0.750] |
| finite-difference acceleration (O2a) | **0.940** [0.926, 0.951] | 0.838 [0.645, 0.942] | 0.993 | 0.983 [0.958, 0.997] |
| NF-OA displacement target (A1b) | 0.765 [0.736, 0.795] | 0.606 [0.441, 0.781] | 0.997 | 0.549 [0.319, 0.778] |
| **NF-acc frozen** | 0.909 [0.871, 0.948] | 0.838 [0.739, 0.917] | 0.996 | 0.977 [0.951, 0.993] |
| NF-acc + RLS (S1) | 0.903 [0.869, 0.936] | **0.859** [0.797, 0.918] | 0.996 | **0.987** [0.976, 0.994] |
| NF-acc + RLS (S2) | (same policy) | 0.859 [0.799, 0.917] | 0.996 | 0.988 [0.978, 0.995] |

\* exploiters were trained against M0 seed 0.

Seed-paired differences (mean [95 % CI], 5 seeds):

| comparison | train | held-out RL | exploiters |
|---|---|---|---|
| NF-acc + RLS - M0 | **+0.181 [+0.093, +0.294]** | **+0.225 [+0.091, +0.355]** | **+0.490 [+0.243, +0.677]** |
| NF-acc frozen - M0 | **+0.188 [+0.111, +0.264]** | +0.204 [-0.060, +0.457] | **+0.480 [+0.199, +0.685]** |
| NF-acc frozen - O2a | -0.030 [-0.068, +0.007] | +0.001 [-0.167, +0.187] | -0.006 [-0.044, +0.028] |
| NF-acc + RLS - O2a | -0.037 [-0.077, +0.009] | +0.021 [-0.133, +0.246] | +0.004 [-0.018, +0.033] |
| NF-acc + RLS - NF-acc frozen (online adaptation) | -0.007 [-0.066, +0.053] | +0.021 [-0.121, +0.181] | +0.010 [-0.014, +0.042] |
| S2 - S1 | 0.000 | -0.000 | +0.001 |

Held-out RL per seed: O2a 0.46 0.93 0.93 0.96 0.91; NF-acc frozen 0.80 0.90 0.94 0.90 0.65; NF-acc + RLS 0.89 0.82 0.74 0.89 0.96. Held-out v10 evaders s1/s3/s5/s7/s9/s11 per run (S1): NF-acc frozen 0.99 0.94 0.57 0.66 0.80 0.85 | 1.00 0.97 0.79 0.84 0.88 0.92 | 0.99 0.96 0.90 0.88 0.97 0.94 | 0.99 0.94 0.80 0.85 0.87 0.93 | 0.99 0.98 0.34 0.60 0.52 0.48; NF-acc + RLS 0.99 0.95 0.74 0.84 0.91 0.91 | 0.99 0.95 0.71 0.66 0.84 0.80 | 1.00 0.97 0.52 0.62 0.63 0.69 | 0.98 0.94 0.78 0.80 0.91 0.89 | 0.99 0.94 0.95 0.93 0.97 0.98.

**At 0.15 m** ([R15_rescore/A2b_nfacc/summary.md](R15_rescore/A2b_nfacc/summary.md); 0.15 m convention):

| method | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 | 0.818 [0.738, 0.900] | 0.799 [0.655, 0.942] | 0.999 | 0.806 [0.702, 0.924] |
| finite-difference acceleration (O2a) | **0.988** [0.982, 0.991] | 0.904 [0.735, 0.992] | 1.000 | 0.998 [0.995, 1.000] |
| NF-OA displacement target (A1b) | 0.853 [0.824, 0.883] | 0.795 [0.670, 0.925] | 1.000 | 0.856 [0.764, 0.948] |
| **NF-acc frozen** | 0.967 [0.945, 0.989] | 0.933 [0.862, 0.984] | 1.000 | 0.997 [0.992, 0.999] |
| NF-acc + RLS (S1) | 0.962 [0.937, 0.983] | **0.958** [0.918, 0.987] | 1.000 | **0.998** [0.996, 0.999] |
| NF-acc + RLS (S2) | (same policy) | 0.958 [0.923, 0.986] | 1.000 | 0.998 [0.996, 0.999] |

Seed-paired differences at 0.15 m (mean [95 % CI], 5 seeds; computed from the per-seed values in [R15_rescore/A2b_nfacc/results.json](R15_rescore/A2b_nfacc/results.json) with the same bootstrap):

| comparison | train | held-out RL | exploiters |
|---|---|---|---|
| NF-acc + RLS - M0 | **+0.144 [+0.075, +0.231]** | **+0.159 [+0.044, +0.274]** | **+0.193 [+0.076, +0.295]** |
| NF-acc frozen - M0 | **+0.149 [+0.086, +0.219]** | +0.135 [-0.052, +0.330] | **+0.191 [+0.069, +0.298]** |
| NF-acc frozen - O2a | **-0.021 [-0.041, -0.000]**† | +0.029 [-0.115, +0.211] | -0.001 [-0.007, +0.003] |
| NF-acc + RLS - O2a | **-0.025 [-0.054, -0.000]**† | +0.053 [-0.065, +0.240] | +0.000 [-0.003, +0.004] |
| NF-acc + RLS - NF-acc frozen (online adaptation) | -0.005 [-0.040, +0.032] | +0.024 [-0.061, +0.125] | +0.001 [-0.003, +0.007] |
| S2 - S1 | 0.000 | +0.000 | -0.000 |

† upper bounds -0.0004 and -0.0002: the CI only just excludes 0.

Held-out RL per seed at 0.15 m: O2a 0.57 0.99 0.99 0.99 0.98; NF-acc frozen 0.93 0.98 1.00 0.97 0.79; NF-acc + RLS 0.97 0.95 0.88 0.98 1.00. Held-out v10 evaders s1/s3/s5/s7/s9/s11 per run (S1), re-scored with `rescore.py`: NF-acc frozen 1.00 1.00 0.78 0.87 0.94 0.98 | 1.00 1.00 0.95 0.95 0.98 1.00 | 1.00 1.00 0.99 0.99 1.00 1.00 | 1.00 1.00 0.92 0.95 0.95 0.99 | 1.00 1.00 0.56 0.80 0.72 0.69; NF-acc + RLS 1.00 1.00 0.90 0.96 0.97 0.99 | 1.00 1.00 0.93 0.89 0.95 0.95 | 1.00 1.00 0.77 0.77 0.82 0.94 | 1.00 1.00 0.95 0.97 0.99 1.00 | 1.00 1.00 0.99 0.99 1.00 1.00.

What changes at 0.15 m:
- The gain over M0 still holds but is smaller (with RLS all CIs exclude 0; at 0.10 m +0.181, +0.225, +0.490). Frozen: the held-out RL CI still includes 0.
- Equivalence to the finite-difference input mostly holds: held-out RL and exploiter differences stay n.s.; on train the learned estimate is now marginally lower (CIs only just exclude 0), so "every CI includes 0" no longer holds strictly. "Within 0.05 of O2a" holds except NF-acc + RLS on held-out RL (+0.053, in its favour).
- The failure-mode contrast is unchanged: the finite-difference runs that collapse on v10 s5-s11 (F1 SU seed 0, QD seeds 0 and 2) stay at 0.19-0.70; the worst learned-estimate run (frozen seed 4) reaches 0.56-0.80.
- Online adaptation still adds nothing (RLS - frozen n.s. on every split; S2 = S1).

Findings (at 0.10 m):

- Retargeting the learned basis from displacement (A1b) to the evader's acceleration turns it from "no gain" into a **large gain over M0** (with RLS all CIs exclude 0; frozen: same size, held-out RL CI includes 0 because of seed 4).
- The learned estimate is **equivalent to the finite-difference input** noise-free: every paired difference is within +/- 0.04 in the mean and every CI includes 0 (the 3-seed "frozen is lower on train, -0.06 significant" no longer holds with 5 seeds).
- Failure mode on the later v10 lineage: with the finite-difference input 3 of 10 runs (F1) collapse there (0.10-0.29); with the learned estimate none of 10 does, but one (frozen seed 4) is degraded (0.34-0.60). Fewer severe failures, but not significant.
- **Online adaptation again adds nothing** (S2 = S1), although it reduced the open-loop prediction error by 10-15 % in A2a.
- Prediction "close to O2a (within 0.05) noise-free; RLS gain small": **held** on all splits with 5 seeds; RLS gain small/absent **held**.

<a id="a3a"></a>

## A3a_posonly (done 2026-10-28 18:46; offline, open-loop)

Can a learned estimator recover the evader's acceleration **without observing its velocity**? Same X3-generalist trajectories (seed 0, 1,024 envs, re-recorded with the pursuer's own position). Input: 10-step window of [relative position, own position, own velocity]; target = change of the evader's velocity over the next H steps; frozen basis (online RLS would need the unobservable evader velocity as its target), trained on clean ("clean") or noise-augmented ("aug") inputs. Baselines: zero (constant velocity) and FD = second difference of the evader position, held for H steps, raw or EMA-filtered (alpha tuned on noisy val). Noise model = `observation.noise` stds: relative and own position 0.02 m, own velocity 0.05 m/s. [A3a_posonly/summary.md](A3a_posonly/summary.md). Mean error (m/s):

| H (steps / s) | set | inputs | zero | FD | FD + EMA | NF clean | NF aug |
|---|---|---|---|---|---|---|---|
| 5 / 0.1 | val | clean | 0.177 | **0.057** | - | 0.127 | 0.130 |
| 5 / 0.1 | val | noisy | 0.177 | 27.6 | 0.847 | 0.153 | **0.132** |
| 5 / 0.1 | test | clean | 0.180 | **0.071** | - | 0.153 | 0.155 |
| 5 / 0.1 | test | noisy | 0.180 | 27.6 | 0.849 | 0.180 | **0.157** |
| 10 / 0.2 | val | clean | 0.340 | **0.167** | - | 0.241 | 0.247 |
| 10 / 0.2 | val | noisy | 0.340 | 55.3 | 1.696 | 0.281 | **0.249** |
| 10 / 0.2 | test | clean | 0.340 | **0.197** | - | 0.288 | 0.290 |
| 10 / 0.2 | test | noisy | 0.340 | 55.3 | 1.699 | 0.331 | **0.293** |

- **Noise-free, finite differences of position win clearly** (FD error 2.2x lower at H=5, 1.5x at H=10). Without the velocity input the learned estimator is much worse than A2a's velocity-based one (H=10 val 0.241 vs 0.144), while position-FD is about as good as velocity-FD (0.167 vs 0.160).
- **With sensor noise, position FD is useless** (2 cm noise differentiated twice at 50 Hz gives 28-55 m/s); the best EMA (alpha 0.05, the edge of the pre-registered grid) is still 4-5x worse than predicting zero.
- The **noise-augmented learned estimator is the only method better than zero under noise** (-26 % val, -13 to -14 % test); the clean-trained basis degrades under noise (+20 % val error), the augmented one costs only 2 % on clean inputs.
- Pre-registered choices: H\* = 10 (both "gains vs FD" are negative, -1.22 at H=5 and -0.44 at H=10; the rule takes the larger), basis = aug, FD EMA alpha = 0.05. A3b uses these.
- Prediction "learned beats FD clearly with noise, roughly equal without": the noisy part **held**; the noise-free part **did not hold** (FD is clearly better).
- Run 1 was invalid (the trajectory recorder stored positions as float16, ~2 mm steps at 2-3 m, inflating the noise-free FD error to 0.26-0.56 m/s); re-recorded in float32, run 1 kept in `A3a_posonly/run1_fp16/`. The learned-estimator errors and the pre-registered choices were the same in both runs. A1a / A2a used the same recorder with velocity-based inputs, where the effect is much smaller (e.g. velocity FD one step ahead, 0.0045 m/s in A2a, is partly quantisation); they were not re-run.

<a id="a3b"></a>

## A3b_posonly (done 2026-10-29 02:15; 3 seeds; closed loop)

Pursuers whose observation has **no evader velocity** (`observation.agent_rel_vel=false`; relative position only), train pool, uniform, 150M frames, noise-free training. P_none: nothing added. P_fd: second difference of the evader position (`oracle.accel_source=pos`). P_nf: frozen A3a learned estimator (aug basis, H = 10). Both estimators give the evader's **acceleration**, not its velocity; the policy is memoryless. Eval noise-free ("clean") and with the sensor-noise model ("noisy"); P_fd also with the tuned EMA ("noisyema"; third seed added 10-29 18:40). [A3b_posonly/summary.md](A3b_posonly/summary.md). Mean J, 95 % bootstrap CI over 3 seeds:

| policy / eval | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 (velocity observed, ref., clean) | 0.650 [0.562, 0.748] | 0.473 [0.369, 0.604] | 0.998 | 0.309 [0.295, 0.324] |
| P_none clean | 0.289 [0.280, 0.300] | 0.296 [0.244, 0.331] | 0.866 [0.824, 0.914] | 0.374 [0.256, 0.528] |
| P_none noisy | 0.288 [0.283, 0.293] | 0.291 [0.239, 0.322] | 0.863 [0.825, 0.907] | 0.381 [0.269, 0.530] |
| P_fd clean | **0.378** [0.342, 0.413] | 0.215 [0.200, 0.223] | **0.984** [0.982, 0.987] | 0.268 [0.261, 0.281] |
| P_fd noisy | 0.073 [0.043, 0.113] | 0.084 [0.042, 0.140] | 0.086 [0.073, 0.099] | 0.343 [0.221, 0.470] |
| P_fd noisy + EMA | 0.254 [0.248, 0.260] | 0.162 [0.152, 0.181] | 0.874 [0.819, 0.907] | 0.341 [0.278, 0.378] |
| P_nf clean | 0.303 [0.269, 0.321] | 0.269 [0.252, 0.278] | 0.902 [0.850, 0.936] | 0.233 [0.222, 0.253] |
| P_nf noisy | 0.302 [0.269, 0.321] | 0.263 [0.255, 0.268] | 0.898 [0.852, 0.928] | 0.229 [0.222, 0.239] |

\* exploiters were trained against M0 seed 0 (a velocity-observing pursuer).

Capture rate / pursuer crash rate (mean over 3 seeds; added 10-29 18:40 from the same eval files). J also counts evader crashes and evader out-of-bounds, so J can be well above the capture rate:

| policy / eval | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| P_none clean | 0.177 / 0.010 | 0.187 / 0.009 | 0.676 / 0.016 | 0.026 / 0.005 |
| P_none noisy | 0.178 / 0.010 | 0.186 / 0.010 | 0.678 / 0.017 | 0.027 / 0.004 |
| P_fd clean | 0.286 / 0.013 | 0.132 / 0.011 | 0.796 / 0.014 | 0.076 / 0.008 |
| P_fd noisy | **0.001 / 0.928** | **0.001 / 0.917** | **0.001 / 0.915** | 0.001 / 0.664 |
| P_fd noisy + EMA | 0.168 / 0.014 | 0.085 / 0.014 | 0.627 / 0.021 | 0.139 / 0.016 |
| P_nf clean | 0.198 / 0.004 | 0.171 / 0.004 | 0.700 / 0.004 | 0.035 / 0.002 |
| P_nf noisy | 0.198 / 0.004 | 0.170 / 0.005 | 0.698 / 0.004 | 0.038 / 0.001 |

- The P_fd noisy collapse is a **crash** failure, not a missed-intercept failure: the pursuer crashes in ~92 % of episodes and captures almost never (0.001). Its J of 0.34 against the exploiters therefore comes from evader crashes / out-of-bounds, not from captures.

Seed-paired differences (mean [95 % CI], 3 seeds):

| comparison | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| P_nf - P_none (clean) | +0.014 [-0.031, +0.041] | -0.027 [-0.062, +0.032] | +0.036 [-0.064, +0.095] | **-0.140 [-0.302, -0.003]** |
| P_fd - P_none (clean) | **+0.089 [+0.062, +0.127]** | **-0.081 [-0.131, -0.021]** | **+0.119 [+0.070, +0.163]** | -0.105 [-0.267, +0.025] |
| P_nf - P_none (noisy) | +0.014 [-0.023, +0.037] | -0.028 [-0.056, +0.026] | +0.035 [-0.055, +0.090] | **-0.152 [-0.308, -0.030]** |
| P_nf - P_fd (noisy) | **+0.229 [+0.156, +0.277]** | **+0.178 [+0.125, +0.226]** | **+0.812 [+0.753, +0.855]** | -0.113 [-0.231, +0.007] |
| P_fd noisy - clean | **-0.305 [-0.350, -0.267]** | **-0.130 [-0.158, -0.083]** | **-0.898 [-0.910, -0.885]** | +0.074 [-0.043, +0.189] |
| P_nf noisy - clean | -0.001 [-0.004, +0.000] | -0.006 [-0.011, +0.003] | -0.003 [-0.009, +0.002] | -0.004 [-0.014, +0.006] |

**At 0.15 m** ([R15_rescore/A3b_posonly/summary.md](R15_rescore/A3b_posonly/summary.md); 0.15 m convention). The M0 row (seeds 0-2) is from [R15_rescore/A3d_velest/summary.md](R15_rescore/A3d_velest/summary.md); the capture / crash rates and the paired differences were computed from the re-scored eval files with `rescore.py`, with the same seed pairing and bootstrap as at 0.10 m. Mean J, 95 % bootstrap CI over 3 seeds:

| policy / eval | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 (velocity observed, ref., clean) | 0.754 [0.685, 0.817] | 0.686 [0.567, 0.844] | 0.999 | 0.704 [0.683, 0.717] |
| P_none clean | 0.348 [0.322, 0.382] | 0.383 [0.336, 0.408] | 0.905 [0.881, 0.952] | 0.408 [0.306, 0.557] |
| P_none noisy | 0.345 [0.325, 0.373] | 0.374 [0.335, 0.397] | 0.904 [0.879, 0.946] | 0.412 [0.318, 0.550] |
| P_fd clean | **0.517** [0.441, 0.593] | 0.350 [0.309, 0.372] | **0.991** [0.990, 0.992] | 0.418 [0.369, 0.448] |
| P_fd noisy | 0.075 [0.045, 0.114] | 0.086 [0.044, 0.142] | 0.089 [0.075, 0.103] | 0.344 [0.222, 0.471] |
| P_fd noisy + EMA | 0.335 [0.335, 0.335] | 0.307 [0.271, 0.344] | 0.936 [0.882, 0.968] | 0.538 [0.408, 0.610] |
| P_nf clean | 0.363 [0.333, 0.379] | 0.363 [0.346, 0.375] | 0.928 [0.889, 0.954] | 0.291 [0.278, 0.309] |
| P_nf noisy | 0.362 [0.333, 0.379] | 0.352 [0.346, 0.357] | 0.930 [0.891, 0.954] | 0.283 [0.272, 0.305] |

Capture rate / pursuer crash rate at 0.15 m (mean over 3 seeds):

| policy / eval | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| P_none clean | 0.258 / 0.003 | 0.300 / 0.002 | 0.744 / 0.005 | 0.074 / 0.003 |
| P_none noisy | 0.257 / 0.003 | 0.291 / 0.002 | 0.747 / 0.005 | 0.072 / 0.002 |
| P_fd clean | 0.464 / 0.004 | 0.310 / 0.004 | 0.850 / 0.008 | 0.250 / 0.004 |
| P_fd noisy | **0.002 / 0.927** | **0.004 / 0.916** | **0.004 / 0.912** | 0.004 / 0.663 |
| P_fd noisy + EMA | 0.280 / 0.006 | 0.258 / 0.005 | 0.778 / 0.010 | 0.374 / 0.008 |
| P_nf clean | 0.284 / 0.000 | 0.289 / 0.000 | 0.768 / 0.001 | 0.103 / 0.000 |
| P_nf noisy | 0.282 / 0.000 | 0.286 / 0.000 | 0.773 / 0.001 | 0.101 / 0.000 |

Seed-paired differences at 0.15 m (mean [95 % CI], 3 seeds):

| comparison | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| P_nf - P_none (clean) | +0.015 [-0.049, +0.056] | -0.020 [-0.062, +0.040] | +0.023 [-0.063, +0.073] | -0.117 [-0.279, +0.004] |
| P_fd - P_none (clean) | **+0.169 [+0.119, +0.252]** | -0.033 [-0.098, +0.037] | **+0.087 [+0.041, +0.110]** | +0.010 [-0.119, +0.143] |
| P_nf - P_none (noisy) | +0.018 [-0.040, +0.050] | -0.022 [-0.051, +0.020] | +0.026 [-0.055, +0.074] | **-0.129 [-0.278, -0.013]** |
| P_nf - P_fd (noisy) | **+0.288 [+0.219, +0.330]** | **+0.266 [+0.213, +0.312]** | **+0.842 [+0.789, +0.879]** | -0.061 [-0.166, +0.050] |
| P_fd noisy - clean | **-0.442 [-0.528, -0.396]** | **-0.264 [-0.297, -0.230]** | **-0.903 [-0.915, -0.890]** | -0.075 [-0.147, +0.023] |
| P_nf noisy - clean | -0.001 [-0.003, +0.000] | **-0.011 [-0.021, -0.000]** | +0.003 [-0.000, +0.006] | **-0.008 [-0.014, -0.004]** |

What changes at 0.15 m:
- Not observing the evader's velocity is still crippling; the train gap to M0 grows (P_none 0.345-0.348 vs M0 0.754).
- The noise collapse of the position second difference still holds and is larger (P_fd noisy - clean -0.442 on train). P_fd noisy barely gains from the larger radius (capture 0.002, pursuer crash 0.93): a crash failure. P_nf still beats P_fd under noise and stays nearly noise-free (all noisy - clean within 0.011), though two of these tiny differences now exclude 0.
- Noise-free FD vs no estimator: the train gain grows; the held-out RL loss shrinks and its CI now includes 0, so "FD hurts on held-out RL" no longer holds at 0.15 m.
- The learned estimator still does not beat no estimator (n.s. on train and held-out; on the exploiters the clean deficit's CI now touches 0, the noisy one still excludes 0). The prediction outcomes do not change.

Findings (at 0.10 m):

- **Not observing the evader's velocity is crippling**: train J 0.29 vs 0.65 for M0 (seeds 0-2, not seed-paired runs but the same seeds/pool/frames). Neither acceleration estimate makes up for it: the memoryless policy gets acceleration but no velocity.
- **Under sensor noise, the position second difference destroys the policy** (train 0.38 -> 0.07; scripted evaders 0.98 -> 0.09); EMA filtering recovers part of it (0.25, still below P_none). The learned estimator is **unaffected by noise** (all noisy - clean differences <= 0.006) and beats FD under noise (CIs exclude 0): the closed-loop confirmation of A3a's noise result.
- But the learned estimator **does not beat no estimator at all** (n.s. on train / held-out, *worse* on the exploiters, -0.14 to -0.15, CI excludes 0). Noise-free, FD helps on train and scripted evaders but hurts on held-out RL.
- Prediction "P_fd ~ P_nf noise-free; P_nf > P_fd with noise; both > P_none": "P_nf > P_fd with noise" **held**; "P_fd ~ P_nf noise-free" **did not hold** (FD higher on train/scripted, lower on held-out RL); "both > P_none" **did not hold**.
- Design limitation (found only now, stated plainly): A3b removes the evader velocity *and* offers only an acceleration estimate, so it tests "acceleration without velocity", not a learned estimator that recovers the evader's velocity from noisy positions. The pre-registered F4 campaigns use the same inputs and inherit this limitation (see PROGRESS.md, 10-29 02:40).

<a id="a3c"></a>

## A3c_noise_ref (done 2026-10-29 03:47; eval only, 5 seeds)

The velocity-observing policies (all **trained noise-free**) evaluated with the sensor-noise model (`observation.include_noise=true`: 2 cm position, 8 cm/s relative velocity, IMU noise; the acceleration inputs are computed from the noisy observations). [A3b_posonly/summary.md](A3b_posonly/summary.md) (shared table). Mean J, 95 % bootstrap CI over 5 seeds:

| policy | train clean -> noisy | held-out RL clean -> noisy | held-out scripted noisy | exploiters clean -> noisy |
|---|---|---|---|---|
| M0 | 0.722 -> 0.695 | 0.634 -> 0.602 | 0.996 | 0.497 -> 0.408 |
| finite-difference acceleration | 0.940 -> **0.328** | 0.838 -> **0.342** | 0.797 | 0.983 -> 0.450 |
| NF-acc frozen | 0.909 -> 0.710 | 0.838 -> 0.646 | 0.976 | 0.977 -> 0.697 |
| NF-acc + RLS (S1) | 0.903 -> **0.796** [0.756, 0.844] | 0.859 -> **0.718** [0.584, 0.840] | 0.993 | 0.987 -> **0.941** [0.913, 0.962] |

Seed-paired differences under noise (mean [95 % CI], 5 seeds):

| comparison (noisy eval) | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| NF-acc + RLS - finite difference | **+0.468 [+0.360, +0.575]** | **+0.376 [+0.202, +0.557]** | **+0.197 [+0.117, +0.301]** | **+0.492 [+0.376, +0.610]** |
| NF-acc frozen - finite difference | **+0.382 [+0.346, +0.416]** | **+0.304 [+0.245, +0.360]** | **+0.179 [+0.097, +0.279]** | **+0.247 [+0.075, +0.404]** |
| NF-acc + RLS - M0 | +0.101 [-0.002, +0.233] | **+0.116 [+0.015, +0.217]** | -0.003 [-0.005, -0.001] | **+0.533 [+0.311, +0.686]** |
| NF-acc frozen - M0 | +0.015 [-0.084, +0.114] | +0.044 [-0.233, +0.298] | -0.021 [-0.033, -0.009] | +0.289 [-0.064, +0.499] |
| finite difference - M0 | **-0.367 [-0.492, -0.254]** | **-0.260 [-0.496, -0.038]** | **-0.199 [-0.303, -0.121]** | +0.042 [-0.181, +0.205] |
| **NF-acc + RLS - NF-acc frozen** (online adaptation) | **+0.086 [+0.008, +0.164]** | +0.072 [-0.134, +0.307] | **+0.018 [+0.007, +0.028]** | **+0.244 [+0.110, +0.395]** |

Degradation noisy - clean (same policy): finite difference train -0.611, held-out RL -0.496, exploiters -0.533; NF-acc frozen -0.200 / -0.192 / -0.280; NF-acc + RLS -0.107 / -0.142 / -0.046; M0 -0.027 / -0.032 / -0.089 (all CIs exclude 0).

**At 0.15 m** ([R15_rescore/A3b_posonly/summary.md](R15_rescore/A3b_posonly/summary.md), shared table; 0.15 m convention). The seed-paired differences and the degradations were computed from the re-scored eval files with `rescore.py` (same pairing and bootstrap). Mean J, 95 % bootstrap CI over 5 seeds:

| policy | train clean -> noisy | held-out RL clean -> noisy | held-out scripted noisy | exploiters clean -> noisy |
|---|---|---|---|---|
| M0 | 0.818 -> 0.793 | 0.799 -> 0.770 | 0.999 | 0.806 -> 0.738 |
| finite-difference acceleration | 0.988 -> **0.502** | 0.904 -> **0.599** | 0.921 | 0.998 -> 0.679 |
| NF-acc frozen | 0.967 -> 0.826 | 0.933 -> 0.867 | 0.997 | 0.997 -> 0.919 |
| NF-acc + RLS (S1) | 0.962 -> **0.898** [0.854, 0.944] | 0.958 -> **0.899** [0.790, 0.971] | 1.000 | 0.998 -> **0.992** [0.985, 0.997] |

Seed-paired differences under noise at 0.15 m (mean [95 % CI], 5 seeds):

| comparison (noisy eval) | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| NF-acc + RLS - finite difference | **+0.396 [+0.272, +0.518]** | **+0.299 [+0.118, +0.517]** | **+0.078 [+0.048, +0.126]** | **+0.313 [+0.193, +0.460]** |
| NF-acc frozen - finite difference | **+0.324 [+0.264, +0.387]** | **+0.267 [+0.155, +0.409]** | **+0.075 [+0.045, +0.122]** | **+0.240 [+0.095, +0.393]** |
| NF-acc + RLS - M0 | **+0.105 [+0.021, +0.216]** | **+0.129 [+0.038, +0.221]** | **+0.001 [+0.000, +0.001]** | **+0.255 [+0.134, +0.374]** |
| NF-acc frozen - M0 | +0.032 [-0.035, +0.091] | +0.097 [-0.121, +0.314] | -0.002 [-0.005, +0.000] | +0.181 [-0.000, +0.327] |
| finite difference - M0 | **-0.292 [-0.425, -0.181]** | -0.170 [-0.425, +0.078] | **-0.078 [-0.125, -0.047]** | -0.059 [-0.172, +0.043] |
| **NF-acc + RLS - NF-acc frozen** (online adaptation) | +0.072 [-0.010, +0.158] | +0.032 [-0.112, +0.195] | **+0.003 [+0.001, +0.006]** | **+0.073 [+0.023, +0.134]** |

Degradation noisy - clean at 0.15 m (same policy): finite difference train -0.486, held-out RL -0.305, exploiters -0.319; NF-acc frozen -0.141 / -0.067 / -0.078; NF-acc + RLS -0.064 / -0.059 / -0.006; M0 -0.025 / -0.029 / -0.068 (all CIs exclude 0).

What changes at 0.15 m:
- The finite difference is still the worst input under noise and still degrades most, so the prediction still holds. It stays below M0 on train, but the held-out RL deficit's CI now includes 0; its scripted J under noise is 0.921 (was 0.797).
- NF-acc + RLS is still the most robust acceleration input and now beats M0 under noise on every split (the train CI now excludes 0). The exploiter margin halves because M0's noisy exploiter J rises more (0.408 -> 0.738) than the RLS policy's (0.941 -> 0.992, near the ceiling).
- The online-adaptation gain (RLS - frozen) shrinks: on train its CI now includes 0; on the exploiters it falls from +0.244 to +0.073 (CI still excludes 0). So at 0.15 m the gain is clear only on the exploiters, and smaller.

Findings (at 0.10 m):

- **The finite-difference acceleration input, the best input noise-free, becomes the worst under noise**: below M0 (-0.37 train, -0.26 held-out RL), even losing scripted evaders (0.80).
- **The learned estimator with online RLS is the most robust policy with an acceleration input** and the only one that stays above M0 under noise (held-out RL +0.12, exploiters +0.53, CIs exclude 0; train +0.10, CI touches 0); it beats the finite difference on every split by +0.20 to +0.49.
- **Online adaptation helps under noise** (RLS - frozen: train +0.09, exploiters +0.24, CIs exclude 0), the first closed-loop gain from online adaptation in this thesis (noise-free it added nothing: A1b, A2b). Plausible reason (an interpretation, not tested): the RLS readout is refit on the noisy inputs it actually receives, while the frozen basis was trained on clean ones.
- M0 itself is nearly noise-proof (-0.03), so the acceleration inputs are where noise robustness is decided.
- Caveat: all policies were trained without noise; policies trained with noise may learn to discount a noisy finite difference. F4 (self-play with noise in training) is where that is tested.
- Prediction "finite-difference acceleration degrades most": **held**.

<a id="a3d"></a>

## A3d_velest (offline done 2026-10-29 11:16; closed loop done 22:00, 3 seeds)

Can a learned estimator recover the evader's **velocity** from noisy positions? A3a trajectories; input = 10-step window of [relative position, own position, own velocity] (no evader velocity); target = the evader's current world velocity. [A3d_velest/summary_offline.md](A3d_velest/summary_offline.md). Mean error |v - v_hat| in m/s (evader speed scale: predicting zero gives 0.87-0.90):

| set | inputs | first difference (raw) | first difference + EMA (alpha 0.1, tuned) | learned, clean basis | learned, noise-aug. basis |
|---|---|---|---|---|---|
| val | clean | **0.009** | 0.269 | 0.105 | 0.139 |
| val | noisy | 3.180 | 0.439 | 0.281 | **0.217** |
| test | clean | **0.010** | 0.264 | 0.126 | 0.161 |
| test | noisy | 3.181 | 0.435 | 0.292 | **0.232** |

Reference: the measured relative velocity of A3c (8 cm/s noise per axis) has error 0.128.

- Noise-free, differencing positions is almost exact (0.01 m/s); the learned estimator is worse (0.11-0.13).
- With 2 cm position noise raw differencing is useless (3.2 m/s); the EMA filter brings it to 0.43-0.44 m/s (with lag). The learned estimator is **35 % (clean basis) to 50 % (noise-augmented basis) more accurate** than the tuned filter; both are 2-3x worse than a measured velocity with A3c's noise level.
- Pre-registered basis rule (A3a's: "aug" only if better on noisy val *and* clean-val error <= 1.1x "clean"): "aug" is better on noisy val but its clean-val error is 1.32x, so the rule selects the **clean basis**. A3d's closed loop and F4 v2 use it as registered, although the augmented basis would be more accurate under noise.
- Prediction "NF_aug < FD_ema on noisy val/test; noise-free FD_raw best": **held**.

### A3d closed loop (done 2026-10-29 22:00; 3 seeds)

Pursuers that observe an **estimated** evader velocity instead of the true one (`observation.rel_vel_source`), train pool, uniform, 150M frames, noise-free training. **V_ema**: EMA-filtered first difference (alpha 0.1). **V_nf**: frozen learned velocity (clean basis, as the rule chose) **plus** the A3a learned acceleration (one shared noisy measurement per step). References: M0 observes the true velocity (A3c; noisy eval adds 8 cm/s velocity noise); P_none observes no velocity (A3b). [A3d_velest/summary.md](A3d_velest/summary.md). Mean J [95 % CI over 3 seeds]:

| policy / eval | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 noisy (true velocity + noise) | 0.622 [0.529, 0.736] | 0.439 [0.311, 0.589] | 0.996 | 0.273 [0.229, 0.339] |
| P_none noisy (no velocity) | 0.288 [0.283, 0.293] | 0.291 [0.239, 0.322] | 0.863 [0.825, 0.907] | 0.381 [0.269, 0.530] |
| V_ema clean | 0.423 [0.380, 0.458] | 0.267 [0.225, 0.313] | 0.992 [0.987, 0.996] | 0.192 [0.137, 0.248] |
| V_ema noisy | 0.383 [0.344, 0.404] | 0.222 [0.185, 0.259] | 0.959 [0.917, 0.987] | 0.158 [0.124, 0.199] |
| V_nf clean | 0.431 [0.391, 0.506] | 0.271 [0.251, 0.303] | 0.996 [0.993, 0.998] | 0.277 [0.159, 0.452] |
| V_nf noisy | 0.402 [0.379, 0.448] | 0.254 [0.233, 0.280] | 0.985 [0.982, 0.988] | 0.195 [0.146, 0.242] |

\* exploiters were trained against M0 seed 0.

Seed-paired differences (noisy eval unless stated):

| comparison | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| V_nf - V_ema | +0.019 [-0.021, +0.044] | +0.032 [-0.026, +0.096] | **+0.026 [+0.002, +0.068]** | +0.037 [-0.004, +0.119] |
| V_nf - V_ema (clean) | +0.008 [-0.040, +0.049] | +0.004 [-0.062, +0.078] | **+0.004 [+0.001, +0.011]** | +0.085 [-0.033, +0.315] |
| V_nf - P_none | **+0.114 [+0.092, +0.155]** | -0.036 [-0.089, +0.041] | **+0.122 [+0.075, +0.160]** | **-0.186 [-0.384, -0.027]** |
| V_ema - P_none | **+0.095 [+0.056, +0.117]** | **-0.069 [-0.088, -0.055]** | **+0.096 [+0.067, +0.130]** | **-0.224 [-0.380, -0.145]** |
| V_nf - M0 | **-0.220 [-0.357, -0.149]** | **-0.185 [-0.356, -0.061]** | **-0.011 [-0.014, -0.007]** | **-0.078 [-0.097, -0.055]** |
| V_ema - M0 | **-0.239 [-0.336, -0.185]** | **-0.217 [-0.330, -0.087]** | **-0.036 [-0.079, -0.009]** | **-0.116 [-0.215, -0.053]** |

Capture rate / evader out-of-bounds rate, noisy eval (mean over 3 seeds, same eval files; outcome flags are not mutually exclusive):

| policy | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| M0 | 0.522 / 0.049 | 0.344 / 0.047 | 0.820 / 0.078 | 0.151 / 0.084 |
| P_none | 0.178 / 0.084 | 0.186 / 0.084 | 0.678 / 0.081 | **0.027 / 0.297** |
| V_ema | 0.284 / 0.067 | 0.158 / 0.035 | 0.771 / 0.085 | 0.050 / 0.066 |
| V_nf | 0.283 / 0.093 | 0.176 / 0.049 | 0.800 / 0.079 | 0.085 / 0.067 |

**At 0.15 m** ([R15_rescore/A3d_velest/summary.md](R15_rescore/A3d_velest/summary.md); 0.15 m convention). The capture / out-of-bounds rates were computed from the re-scored eval files with `rescore.py`. Mean J [95 % CI over 3 seeds]:

| policy / eval | train | held-out RL | held-out scripted | exploiters* |
|---|---|---|---|---|
| M0 noisy (true velocity + noise) | 0.731 [0.660, 0.796] | 0.645 [0.484, 0.834] | 0.999 | 0.627 [0.549, 0.676] |
| P_none noisy (no velocity) | 0.345 [0.325, 0.373] | 0.374 [0.335, 0.397] | 0.904 [0.879, 0.946] | 0.412 [0.318, 0.550] |
| V_ema clean | 0.552 [0.470, 0.622] | 0.421 [0.362, 0.487] | 0.997 [0.993, 1.000] | 0.382 [0.282, 0.483] |
| V_ema noisy | 0.499 [0.431, 0.551] | 0.341 [0.311, 0.393] | 0.988 [0.969, 0.999] | 0.275 [0.189, 0.390] |
| V_nf clean | 0.519 [0.443, 0.652] | 0.380 [0.293, 0.525] | 0.999 [0.999, 1.000] | 0.443 [0.278, 0.693] |
| V_nf noisy | 0.484 [0.427, 0.585] | 0.347 [0.288, 0.447] | 0.998 [0.997, 0.998] | 0.324 [0.219, 0.435] |

Seed-paired differences at 0.15 m (noisy eval unless stated):

| comparison | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| V_nf - V_ema | -0.015 [-0.087, +0.033] | +0.006 [-0.104, +0.129] | +0.009 [-0.001, +0.029] | +0.049 [-0.071, +0.246] |
| V_nf - V_ema (clean) | -0.033 [-0.122, +0.031] | -0.041 [-0.195, +0.111] | +0.002 [-0.000, +0.007] | +0.061 [-0.126, +0.411] |
| V_nf - P_none | **+0.140 [+0.102, +0.211]** | -0.027 [-0.102, +0.112] | **+0.094 [+0.051, +0.119]** | -0.088 [-0.331, +0.116] |
| V_ema - P_none | **+0.154 [+0.096, +0.190]** | -0.034 [-0.086, +0.002] | **+0.085 [+0.051, +0.120]** | -0.137 [-0.303, +0.021] |
| V_nf - M0 | **-0.247 [-0.369, -0.153]** | **-0.298 [-0.545, -0.170]** | **-0.001 [-0.002, -0.000]** | **-0.303 [-0.337, -0.241]** |
| V_ema - M0 | **-0.232 [-0.282, -0.187]** | **-0.304 [-0.441, -0.173]** | **-0.011 [-0.030, -0.001]** | **-0.352 [-0.488, -0.266]** |

Capture rate / evader out-of-bounds rate at 0.15 m, noisy eval (mean over 3 seeds):

| policy | train | held-out RL | held-out scripted | exploiters |
|---|---|---|---|---|
| M0 | 0.670 / 0.030 | 0.599 / 0.025 | 0.863 / 0.058 | 0.521 / 0.071 |
| P_none | 0.257 / 0.068 | 0.291 / 0.067 | 0.747 / 0.067 | **0.072 / 0.285** |
| V_ema | 0.431 / 0.048 | 0.303 / 0.019 | 0.843 / 0.064 | 0.178 / 0.059 |
| V_nf | 0.392 / 0.074 | 0.294 / 0.033 | 0.849 / 0.063 | 0.224 / 0.061 |

What changes at 0.15 m:
- An estimated velocity recovers a little more of the train gap (36-40 %; 0.10 m: 28-34 %) but still does not generalise: on held-out RL neither estimator beats no velocity, and EMA's deficit (significant at 0.10 m) is now n.s. The held-out RL gap to M0 widens because M0 gains more from the larger radius.
- The learned estimator no longer leads EMA: no V_nf - V_ema CI excludes 0, clean or noisy (the 0.10 m scripted gain becomes +0.009 [-0.001, +0.029]); "V_nf > V_ema" still does not hold, now not even in direction on train.
- The exploiter deficits against P_none are now n.s.; P_none's exploiter J is still mostly evader out-of-bounds (0.285), not capture (0.072).
- "Both below M0" still holds on every split; the held-out RL and exploiter margins grow, the train margins are similar.

Findings (at 0.10 m):

- An estimated velocity recovers 28-34 % of the gap between no velocity and the true velocity on the training pool (0.29 -> 0.38-0.40 vs 0.62) and most of it on scripted evaders (0.86 -> 0.96-0.99 vs 1.00). It does **not** generalise: on held-out RL evaders neither estimator beats no velocity (EMA is worse, -0.07), and both stay far below M0.
- The exploiter "loss" against P_none is not a capture loss: P_none captures exploiters in 3 % of episodes (V_nf 9 %); its J of 0.38 comes from exploiters leaving the arena (evader OOB 0.30), since those exploiters were trained against a velocity-observing pursuer.
- Learned vs EMA: higher on every split, but the CI excludes 0 only on held-out scripted (+0.03); offline the velocity error is 33 % lower (0.29 vs 0.44 m/s), in closed loop this gives at most +0.02 to +0.04 J. Noise costs both arms little (clean -> noisy: V_ema -0.04, V_nf -0.03 train); the policies were trained clean.
- Confound: V_nf also receives the learned acceleration, V_ema does not, so V_nf - V_ema is an upper bound on the effect of the velocity estimator alone. Limitation from A3e: a noise-trained GRU would estimate velocity 36 % better than the MLP used here.
- Prediction "noisy eval: V_nf > V_ema on train and held-out RL; both far above P_none (0.29); both below M0 noisy": "V_nf > V_ema" **did not hold** (right direction, CIs include 0); "far above P_none" **held only on train / held-out scripted**, not on held-out RL or exploiters; "both below M0" **held** (the plan quoted M0 noisy as 0.70; in these eval files it is 0.62, which does not change the outcome).

<a id="a3e"></a>

## A3e_estimators (done 2026-10-29 20:28; offline, one training run per model)

Is the 10-step MLP window the right estimator architecture? Same data, split, noise draws, targets and masks as A3a / A3d (the zero-baseline errors match exactly). GRU (hidden 96, 31k parameters) and LSTM (hidden 80, 29k) with memory over the whole episode, trained on clean or noise-augmented inputs; constant-acceleration Kalman filter (KF) on the evader-position measurement, process noise tuned on noisy val (q = 10 for velocity, 1 for acceleration). MLP (32k), FD and FD + EMA reused from A3a / A3d. [A3e_estimators/summary.md](A3e_estimators/summary.md). Mean error in m/s, **test** set (val gives the same ordering):

| target / inputs | zero | FD + EMA | KF | MLP clean | MLP aug | GRU clean | GRU aug | LSTM clean | LSTM aug |
|---|---|---|---|---|---|---|---|---|---|
| velocity, clean | 0.868 | 0.264 | 0.123 | 0.126 | 0.161 | **0.060** | 0.139 | 0.078 | 0.149 |
| velocity, noisy | 0.868 | 0.435 | 0.288 | 0.292 | 0.232 | 0.800 | **0.186** | 0.568 | 0.193 |
| 0.2 s velocity change, clean | 0.340 | - | 0.338 | 0.288 | 0.290 | **0.244** | 0.255 | 0.282 | 0.287 |
| 0.2 s velocity change, noisy | 0.340 | 1.699 | 0.385 | 0.331 | 0.293 | 0.419 | **0.259** | 0.302 | 0.288 |

(Noise-free, raw FD is still best for velocity: 0.010.)

- **A recurrent estimator trained on noisy inputs is the most accurate under noise**: GRU aug velocity -20 % vs the MLP aug and -36 % vs the MLP clean basis used in the closed loop; acceleration -12 %. LSTM aug is close to GRU aug (velocity -17 %, acceleration -2 % vs MLP aug). Noise-free, the GRU is also better.
- **Recurrent nets trained on clean inputs break under noise** (GRU clean velocity 0.80, worse than the EMA filter): noise augmentation matters far more for them than for the MLP.
- **The Kalman filter is no better than the clean MLP** and 24 % worse than the MLP aug; for the acceleration target it is worse than predicting zero, like every position-differencing method here. It beats the EMA filter, so EMA is the weaker classical baseline.
- Predictions: (1) "noise-free velocity: KF < MLP" **did not hold** (equal: test 0.123 vs 0.126, val 0.118 vs 0.105); (2) "best recurrent (aug) beats MLP aug by >= 10 % on noisy velocity" **held** (-20 %); "KF within +/- 20 % of MLP aug" **did not hold** (+24 %); "KF and recurrent nets beat FD_ema" **held** for the KF and the aug nets, not for the clean-trained nets; (3) "noisy acceleration: GRU / LSTM aug <= MLP aug; KF worse than MLP aug" **held**.
- Pre-registered consequence: GRU aug beats the closed-loop MLP by >= 10 % (velocity -36 %, acceleration -12 %). **This is a limitation of A3d / F4**: their learned arm uses the MLP, not the best available estimator, so closed-loop gains of the learned arm over EMA are a lower bound for a recurrent estimator. Not rerun before the freeze.
- Caveats: one training run per model (no seed spread); 8 epochs with the last epoch kept, and the clean GRU was still improving at epoch 8; offline error only. A measured velocity with A3c's noise (error 0.128) is still better than every estimator from positions.

<a id="a3f"></a>

## A3f_specnorm (done 2026-11-03 14:41; offline, one training run per model)

User request after Pan et al. (RA-L 2026, "Learning on the Fly"), who train their residual-dynamics network with a spectral-norm penalty; pre-registered (plan, A3f row) before any run. The A3a / A3d positions-only MLP estimator is retrained with loss + beta * sum_l ||W_l||^2 over the basis' 3 layers and the shared head: **spec** = largest singular value (Pan et al.), **frob** = Frobenius norm (plain weight decay, the control); beta in {1e-4, 1e-3, 1e-2}, chosen on val in the basis' training condition. Same data, split, noise draws, masks and metric as A3a / A3d (the unregularised models re-evaluated with the A3f code match the stored numbers exactly, max |diff| 0). Files: `A3f_specnorm/summary.md`, `pred_err.json`.

Mean error (m/s); acc = evader velocity change over 0.2 s, vel = current evader velocity; test = held-out evaders.

| target | test inputs | MLP clean | spec clean | frob clean | MLP aug | spec aug | frob aug |
|---|---|---|---|---|---|---|---|
| acc | clean | 0.2884 | 0.2884 (0.0 %) | 0.2902 | 0.2901 | 0.2892 (-0.3 %) | 0.2895 |
| acc | noisy | 0.3309 | 0.3276 (-1.0 %) | 0.3244 | 0.2931 | 0.2921 (-0.3 %) | 0.2922 |
| vel | clean | 0.1261 | 0.1286 (+2.0 %) | 0.1269 | 0.1614 | 0.1619 (+0.3 %) | 0.1635 |
| vel | noisy | 0.2918 | 0.2905 (-0.4 %) | 0.2881 | 0.2324 | 0.2347 (+1.0 %) | 0.2347 |

Lipschitz bound prod ||W_l||_2 (normalised inputs), MLP -> spec at beta*: acc clean 6.4 -> 3.8, acc aug 5.9 -> 2.9, vel clean 36.5 -> 30.1, vel aug 36.7 -> 15.5 (frob lowers it about as much: 3.1, 2.2, 29.1, 27.9). beta* = 1e-4 (the smallest grid value) for 7 of 8 models (vel spec aug: 1e-3): on val, any stronger penalty is worse.

- Predictions: (1) "spec lowers the Lipschitz bound >= 2x" **held in 2 of 4** (aug bases 2.0x / 2.4x; clean bases 1.7x / 1.2x). (2) "clean basis, noisy test: spec >= 10 % better" **did not hold** (-1.0 % acc, -0.4 % vel). (3) "aug basis within +/- 5 %" **held** (-0.3 %, +1.0 %). (4) "clean test within +/- 5 %" **held** (0.0 to +2.0 %). (5) "spec <= frob on noisy test, clean basis" **did not hold** (frob slightly better on both targets).
- Pre-registered consequence: spec does not beat the closed-loop estimators (acc MLP aug -0.3 %, vel MLP clean -0.4 %) by >= 10 %, so it is **not a candidate** for A3d / F4.
- Exploratory (not the pre-registered beta): larger penalties make the clean-trained basis more noise-robust at a cost on clean inputs (acc spec beta 1e-2: noisy test -10.6 %, clean val +8.0 %; vel frob beta 1e-2: noisy test -9.7 %, clean val +60 %). Noise-augmented training does better on both counts (acc MLP aug: noisy test -11.4 % vs MLP clean, clean val +2.1 %), and A3e's GRU aug is better still.
- Caveats: one training run per model, so differences of 1-2 % are likely within seed noise; beta* sits at the grid edge, so the val-optimal penalty may be below 1e-4 (i.e. about zero); offline error only. Pan et al.'s network predicts the robot's own residual acceleration from its state and action; ours estimates an opponent's state from noisy position history.

<a id="f1"></a>

## F1_final (done 2026-10-28 04:22; 5 seeds, noise-free)

2x2 factorial {uniform (SU), QD-DPP (QD) sampler} x {plain obs, opponent-acceleration input (acc, finite difference as in X4 O2a)}, train pool, 150M frames. Reused runs: SU_plain = X3 generalists, QD_plain = D1 QD, SU_acc seeds 0-2 = X4 O2a. [F1_final/summary.md](F1_final/summary.md). Mean J (95 % bootstrap CI over 5 seeds):

| cell | train | held-out RL (v10) | held-out scripted | exploiters* |
|---|---|---|---|---|
| SU + plain | 0.722 [0.625, 0.813] | 0.634 [0.447, 0.824] | 0.997 | 0.497 [0.306, 0.750] |
| QD + plain | 0.752 [0.689, 0.812] | 0.676 [0.533, 0.846] | 0.996 | 0.496 [0.298, 0.750] |
| SU + acc | **0.940** [0.926, 0.951] | **0.838** [0.645, 0.942] | 0.993 | **0.983** [0.958, 0.997] |
| QD + acc | 0.933 [0.909, 0.959] | 0.730 [0.536, 0.921] | 0.993 | 0.937 [0.864, 0.988] |

\* exploiters were trained against SU + plain seed 0.

Seed-paired effects (mean [95 % CI]):

| effect | train | held-out RL | exploiters |
|---|---|---|---|
| acceleration input (main effect) | **+0.199 [+0.128, +0.270]** | +0.129 [-0.106, +0.330] | **+0.464 [+0.239, +0.638]** |
| sampler QD - SU (main effect) | +0.012 [-0.022, +0.066] | -0.033 [-0.121, +0.052] | -0.023 [-0.101, +0.042] |
| interaction | -0.037 [-0.084, +0.008] | -0.150 [-0.386, +0.041] | -0.045 [-0.270, +0.157] |
| QD - SU, plain obs | +0.031 [-0.020, +0.104] | +0.042 [-0.069, +0.131] | -0.001 |
| QD - SU, acc input | -0.006 [-0.039, +0.030] | -0.108 [-0.295, -0.005] | -0.046 [-0.094, -0.009] |

Held-out RL is **bimodal** for the acceleration-input policies. Each seed either handles the later v10 evaders (s5-s11: J 0.74-0.97) or fails on all of them (J 0.10-0.29):

| seed | SU + acc on v10 s1/s3/s5/s7/s9/s11 | QD + acc on v10 s1/s3/s5/s7/s9/s11 |
|---|---|---|
| 0 | 0.99 0.99 **0.14 0.29 0.11 0.24** | 0.95 0.97 **0.10 0.25 0.21 0.14** |
| 1 | 0.99 0.93 0.88 0.89 0.91 0.95 | 0.99 0.95 0.87 0.90 0.96 0.95 |
| 2 | 0.99 0.94 0.87 0.92 0.93 0.95 | 0.99 0.99 **0.10 0.29 0.11 0.25** |
| 3 | 0.99 0.94 0.92 0.95 0.97 0.97 | 0.99 0.95 0.86 0.87 0.92 0.94 |
| 4 | 0.99 0.96 0.82 0.89 0.89 0.92 | 0.99 0.97 0.74 0.88 0.92 0.90 |

**At 0.15 m** ([R15_rescore/F1_final/summary.md](R15_rescore/F1_final/summary.md); 0.15 m convention):

| cell | train | held-out RL (v10) | held-out scripted | exploiters* |
|---|---|---|---|---|
| SU + plain | 0.818 [0.738, 0.900] | 0.799 [0.655, 0.942] | 0.999 | 0.806 [0.702, 0.924] |
| QD + plain | 0.848 [0.793, 0.903] | 0.853 [0.756, 0.948] | 0.999 | 0.824 [0.712, 0.943] |
| SU + acc | **0.988** [0.982, 0.991] | **0.904** [0.735, 0.992] | 1.000 | **0.998** [0.995, 1.000] |
| QD + acc | 0.984 [0.974, 0.993] | 0.841 [0.689, 0.987] | 1.000 | 0.991 [0.977, 0.999] |

Seed-paired effects at 0.15 m (mean [95 % CI]):

| effect | train | held-out RL | exploiters |
|---|---|---|---|
| acceleration input (main effect) | **+0.153 [+0.094, +0.211]** | +0.047 [-0.147, +0.203] | **+0.180 [+0.086, +0.262]** |
| sampler QD - SU (main effect) | +0.013 [-0.016, +0.051] | -0.005 [-0.065, +0.051] | +0.006 [-0.061, +0.064] |
| interaction | -0.033 [-0.086, +0.008] | -0.117 [-0.301, +0.012] | -0.025 [-0.163, +0.119] |
| QD - SU, plain obs | +0.029 [-0.018, +0.094] | +0.054 [-0.013, +0.114] | +0.018 [-0.120, +0.145] |
| QD - SU, acc input | -0.004 [-0.017, +0.009] | -0.063 [-0.214, +0.024] | **-0.007 [-0.018, -0.001]** |

Held-out v10 evaders s1/s3/s5/s7/s9/s11 per seed at 0.15 m (re-scored with `rescore.py` from the per-episode files):

| seed | SU + acc on v10 s1/s3/s5/s7/s9/s11 | QD + acc on v10 s1/s3/s5/s7/s9/s11 |
|---|---|---|
| 0 | 1.00 1.00 **0.21 0.60 0.27 0.32** | 1.00 1.00 **0.19 0.70 0.44 0.31** |
| 1 | 1.00 1.00 0.97 0.97 0.98 0.99 | 1.00 1.00 0.96 0.98 1.00 1.00 |
| 2 | 1.00 1.00 0.98 0.98 0.99 1.00 | 1.00 1.00 **0.34 0.63 0.30 0.55** |
| 3 | 1.00 1.00 0.99 0.99 0.99 1.00 | 1.00 1.00 0.97 0.96 0.99 1.00 |
| 4 | 1.00 1.00 0.95 0.96 0.98 1.00 | 1.00 1.00 0.94 0.98 0.99 1.00 |

What changes at 0.15 m:
- The acceleration input is still the dominant factor on train and exploiters (CIs exclude 0), but both effects shrink; the exploiter effect most, because the plain-obs policies gain most from the larger radius (SU + plain on exploiters 0.497 -> 0.806).
- The sampler still has no main effect. The one notable QD - SU difference at 0.10 m (acc input, held-out RL) now includes 0; on the exploiters QD is still lower with the acc input, but only by -0.007.
- The v10 bimodality persists: the same seeds fail (SU seed 0; QD seeds 0 and 2) at 0.19-0.70 on s5-s11, while the other seeds reach 0.94-1.00.

Findings (at 0.10 m):

- **The acceleration input is the dominant factor**: +0.20 on train and +0.46 on exploiters (CIs exclude 0).
- **The sampler has no main effect.** With the plain observation QD-DPP is +0.03-0.04 (n.s., as in D1). With the acceleration input QD-DPP is slightly lower; the held-out RL CI excludes 0 (-0.108), but this comes from one extra seed in the failing mode (QD 2/5 vs SU 1/5 seeds), which is not meaningful with 5 seeds.
- Once the opponent's acceleration is observable, diversity-aware sampling brings no measurable benefit in this setting.
- Generalisation to the v10 lineage is a seed-level, all-or-nothing property: 1 of 5 (SU + acc) and 2 of 5 (QD + acc) runs fail on it, regardless of sampler.

<a id="f2a"></a>

## F2a_exploit_acc (done 2026-10-29 06:19; 5 seeds)

Is the pursuer with the opponent-acceleration input harder to exploit? One fresh exploiter evader (PPO from scratch, 100M frames, plain observation, seed 200 + s as in D2) against each F1 "uniform + acceleration" pursuer; compared seed-paired with D2's uniform plain-observation pursuers (same seeds, same exploiter seeds). [F2a_exploit_acc/summary.md](F2a_exploit_acc/summary.md).

| seed | plain exploitability (D2 S-U) | acc exploitability | acc: capture / timeout vs exploiter |
|---|---|---|---|
| 0 | 0.697 | 0.632 | 0.33 / 0.63 |
| 1 | 0.803 | 0.070 | 0.24 / 0.07 (exploiter mostly crashes / leaves the arena) |
| 2 | 0.513 | 0.569 | 0.37 / 0.53 |
| 3 | 0.644 | 0.439 | 0.49 / 0.42 |
| 4 | 0.705 | 0.276 | 0.70 / 0.27 |
| mean [95 % CI] | 0.672 [0.586, 0.745] | **0.397 [0.218, 0.568]** | |

Seed-paired acc - plain: **-0.275 [-0.522, -0.044]** (n = 5). Without seed 1, where the exploiter failed to learn to fly safely (J 0.93 although it is captured only 24 % of the time): -0.161 [-0.338, -0.004] (n = 4).

**At 0.15 m** ([R15_rescore/F2a_exploit_acc/summary.md](R15_rescore/F2a_exploit_acc/summary.md); 0.15 m convention):

| seed | plain exploitability (D2 S-U) | acc exploitability | acc: capture / timeout vs exploiter |
|---|---|---|---|
| 0 | 0.004 | 0.033 | 0.93 / 0.03 |
| 1 | 0.196 | 0.002 | 0.55 / 0.00 (exploiter mostly crashes / leaves the arena) |
| 2 | 0.015 | 0.020 | 0.97 / 0.02 |
| 3 | 0.105 | 0.008 | 0.97 / 0.01 |
| 4 | 0.130 | 0.007 | 0.97 / 0.01 |
| mean [95 % CI] | 0.090 [0.029, 0.151] | **0.014 [0.005, 0.025]** | |

Seed-paired acc - plain: **-0.076 [-0.146, -0.006]** (n = 5). Without seed 1: -0.047 [-0.110, +0.017] (n = 4).

What changes at 0.15 m:
- Most of the exploiters' wins at 0.10 m were near misses; the acc pursuer captures 0.93-0.97 of episodes on the 4 seeds whose exploiter learned to fly.
- Acc is still less exploitable than plain (CI excludes 0), but the gap is much smaller. Without the failed seed-1 exploiter the CI now includes 0, so the "also without the failed exploiter" part of the finding does not hold at 0.15 m.
- "The pursuer stays exploitable" does not hold at 0.15 m against these exploiters (acc 0.002-0.033 on every seed); this is a lower bound, since no exploiter was trained under 0.15 m rules for these pursuers.

Findings (at 0.10 m):

- The acceleration input **lowers exploitability** (CI excludes 0, also without the failed exploiter), in addition to its gains on train / held-out / X3 exploiters (F1). It was the only intervention in this thesis that reduced exploitability as of 10-29; no sampler did (D2). [Later also: F4's EMA filter (0.675) and F8's Roncero rules.]
- The pursuer stays exploitable: a fresh exploiter still escapes neutralisation in 28-63 % of episodes on 4 of 5 seeds, mostly by surviving to timeout.
- Prediction "lower than plain (0.672), mean 0.3-0.5, paired CI excludes 0; still clearly > 0": **held** (0.397; one seed's exploiter failed, as one of 20 did in D2).
- Bookkeeping: the driver's first summary showed 3 of 5 seeds (lane-lock bug); rebuilt from the eval files on disk.

<a id="f2"></a>

## F2b_campaigns / F2c_final_eval (campaigns done 2026-10-29 18:33; F2c done 2026-10-30 14:29; 1 seed per arm, descriptive)

Two self-play campaigns with the reference papers' co-evolution protocol, identical except the observation: **acc** (both roles observe the opponent's finite-difference acceleration, frozen opponents too) vs **plain**. Uniform opponent sampling, 9 stages x 300M frames, pursuer first, warm start, seed 0, noise-free. Pre-registered as 1 seed per arm: no significance claims. [F2c_final_eval/summary.md](F2c_final_eval/summary.md), `fig_crossplay.png`. Final pursuer of each campaign (stage 8), J:

| evaluated against | acc final | plain final | acc - plain |
|---|---|---|---|
| own campaign's RL evaders | 0.993 | 0.924 | |
| other campaign's RL evaders | 0.741 (plain evaders) | 0.863 (acc evaders) | |
| thesis test set, all 15 (pre-registered comparison) | 0.905 | 0.836 | +0.069 |
| - held-out RL (v10), mean / min | 0.893 / 0.809 | 0.777 / 0.566 | +0.116 |
| - held-out scripted, mean / min | 0.876 / 0.830 | 0.834 / 0.788 | +0.042 |
| - X3 exploiters, mean / min | 0.986 / 0.968 | 0.956 / 0.931 | +0.030 |
| thesis train pool (never seen by either campaign), mean / min | 0.495 / 0.050 | 0.601 / 0.067 | -0.106 |
| - of which v9 / v11 RL evaders / scripted | 0.340 / 0.494 / 0.887 | 0.481 / 0.640 / 0.845 | |
| exploitability (fresh exploiter, 100M frames) | 0.965 | 0.974 | -0.009 |
| - outcomes vs exploiter: capture / pursuer crash / timeout | 0.025 / 0.968 / 0.00 | 0.022 / 0.975 / 0.00 | |

Cross-play (rows = pursuer stages, columns = evader stages; full matrix in the summary):
- **plain** leapfrogs: each new stage beats the latest opponent stage (called "cycling" here before 11-09; the ordering is transitive with no forgetting, see the F3 post-hoc transitivity). Plain P2 is beaten by every later plain evader (J 0.01-0.03), P4 by E5/E7 (0.04 / 0.02), P6 by E7 (0.07); only the final P8 handles all plain evaders (0.79-0.99).
- **acc** shows almost no within-campaign leapfrogging (every acc pursuer from P4 on neutralises every acc evader at >= 0.84, P8 at >= 0.99) but fails on the late plain evaders (P8 vs plain E7: 0.30; P2-P6: 0.17-0.23). So the acc evaders are easier for every pursuer (plain P8 vs acc evaders 0.73-0.95), and the acc final pursuer is the less robust of the two against the other campaign (worst cell 0.30 vs 0.73).

**At 0.15 m** ([R15_rescore/F2c_final_eval/summary.md](R15_rescore/F2c_final_eval/summary.md); 0.15 m convention):

| evaluated against | acc final | plain final | acc - plain |
|---|---|---|---|
| own campaign's RL evaders | 0.999 | 0.974 | |
| other campaign's RL evaders | 0.944 (plain evaders) | 0.970 (acc evaders) | |
| thesis test set, all 15 (pre-registered comparison) | 0.980 | 0.953 | +0.028 |
| - held-out RL (v10), mean / min | 0.996 / 0.992 | 0.959 / 0.898 | +0.037 |
| - held-out scripted, mean / min | 0.956 / 0.945 | 0.928 / 0.902 | +0.028 |
| - X3 exploiters, mean / min | 0.996 / 0.989 | 0.988 / 0.967 | +0.008 |
| thesis train pool (never seen by either campaign), mean / min | 0.775 / 0.293 | 0.766 / 0.332 | +0.009 |
| - of which v9 / v11 RL evaders / scripted | 0.674 / 0.818 / 0.961 | 0.674 / 0.808 / 0.933 | |
| exploitability (fresh exploiter, 100M frames) | 0.327 | 0.746 | -0.419 |
| - outcomes vs exploiter: capture / pursuer crash / timeout | 0.670 / 0.327 / 0.00 | 0.252 / 0.746 / 0.00 | |

The test-set mean, the train-pool subsets and the exploiter outcome split are not in the summary; they were computed with `rescore.rates_at` on the F2c eval files (the same code reproduces the 0.10 m values above).

Cross-play at 0.15 m (full matrix in the R15 summary): **plain** still leapfrogs, but much less (P2 vs later plain evaders 0.29-0.64, P4 vs E5 / E7 0.78 / 0.47, P6 vs E7 0.76; P8 handles all plain evaders, 0.91-1.00). **acc**: every acc pursuer from P4 on neutralises every acc evader at >= 0.95, P8 at 1.00; acc pursuers are still weakest on plain E7 (P8 0.79; P2-P6 0.46-0.75). Plain P8 vs acc evaders 0.92-0.99, so the acc final pursuer is still the less robust against the other campaign (worst cell 0.79 vs 0.92).

What changes at 0.15 m:
- **The exploitability result changes.** At 0.15 m the acc pursuer captures its exploiter in 0.670 of episodes, the plain pursuer in 0.252: the acc exploiter's wins were mostly near misses, while the plain exploiter still wins mostly by making the pursuer crash. One exploiter per pursuer and one seed per arm, so this is descriptive.
- The acc advantage shrinks (test set +0.028, held-out RL +0.037), so the prediction's +0.1 part still does not hold, now also not on the held-out RL subset; its "lower exploitability" part holds at 0.15 m (-0.419), against one 0.10 m-trained exploiter per pursuer (both values are lower bounds).
- The acc pursuer's train-pool deficit disappears (v9 evaders 0.674 in both arms); on the other campaign's evaders acc is still lower.

Findings:
- Under co-evolution the acceleration input improves the final pursuer on held-out RL evaders (+0.12), much less on the rest of the test set, and **not** on the other campaign's evaders or the train pool (-0.11).
- **Both self-play pursuers are almost fully exploitable (0.97), and the exploiters win by making the pursuer crash into the ground (97 % of episodes), not by surviving to timeout** as against the fixed-pool pursuers (D2, F2a: 0.40-0.69, mostly timeouts). This suggests the self-play pursuers learned aggressive near-ground pursuit that a best response can exploit. One exploiter per pursuer.
- Both self-play pursuers do poorly on the thesis train pool (v9 evaders: 0.34 / 0.48), which they never trained against; pursuers trained directly on that pool reach 0.72 (plain) / 0.94 (acc) (F1).
- Prediction "acc final >= plain final + 0.1 J on the other campaign's evaders and on the test set, and lower exploitability": **did not hold.** Other campaign's evaders: acc is lower on either reading. Test set: +0.069 (< 0.1; only the held-out RL subset passes, +0.116). Exploitability: 0.965 vs 0.974 is no meaningful difference.
- Limitation: one seed per arm. In F1 the acceleration result was bimodal across seeds, so a single campaign per arm cannot separate an input effect from a seed effect.

<a id="f3"></a>

## F3_sampler_sp / F3c (final eval done 2026-11-05 07:42; 2 seeds per sampler, descriptive by pre-registration)

RQ1 under the reference papers' protocol: full self-play campaigns (plain observation, 9 stages x 300M frames, pursuer first, warm start, noise-free) that differ only in the opponent sampler, used **by both roles** (amendment 3): **uniform**; **hedge** = Roncero eq. (12) exactly (gamma 0.7, eta 2); **pfsp** = Hedge with gamma 0, p ~ (1 - J)^2 (the hard-opponent core of AgilePE / Gavin); **qd_dpp** = the same Hedge quality re-weighted by a DPP over behaviour descriptors. Campaign seeds 0 / 100 (uniform seed 0 = F2b plain); final pursuer (stage 8). Other / own campaign evaders exclude the stage-1 evaders, which are identical across same-seed campaigns (amendment 6). With 2 seeds **no difference can be called supported** (pre-registered). [F3_sampler_sp/summary.md](F3_sampler_sp/summary.md); per-campaign values in `results.json`. The earlier pursuer-only F3 campaigns (hedge s0/s1, qd_dpp s0, pfsp s0) are kept on disk, not analysed.

| final pursuer, J | uniform | hedge | qd_dpp | pfsp |
|---|---|---|---|---|
| held-out RL (v10) | 0.736 [0.696, 0.777] | **0.836** [0.791, 0.882] | 0.696 [0.588, 0.803] | 0.775 [0.639, 0.910] |
| held-out worst cluster | 0.593 [0.540, 0.646] | **0.754** [0.692, 0.816] | 0.541 [0.377, 0.705] | 0.665 [0.503, 0.827] |
| other campaigns' evaders | 0.852 [0.843, 0.862] | 0.888 [0.871, 0.906] | 0.878 [0.872, 0.884] | **0.626** [0.580, 0.672] |
| own campaign's evaders | 0.936 | 0.959 | 0.969 | **0.776** |
| thesis train pool | 0.570 | 0.617 | 0.562 | 0.542 |
| held-out scripted | 0.795 | 0.831 | 0.821 | 0.826 |
| X3 exploiters | 0.951 | 0.964 | 0.958 | 0.930 |
| exploitability (fresh exploiter) | 0.973 | 0.979 | 0.977 | 0.983 |
| evader Vendi (distinct RL evaders, max 4) | 2.456 | 2.499 | 2.350 | **2.985** |
| sampling: max probability (mean) | 0.521 | 0.664 | 0.664 | 0.988 |

Per seed (seed 0 / seed 1), held-out RL: uniform 0.777 / 0.696; hedge 0.791 / 0.882; qd_dpp 0.803 / 0.588; pfsp 0.910 / 0.639. Worst held-out cluster: uniform 0.646 / 0.540; hedge 0.692 / 0.816; qd_dpp 0.705 / 0.377; pfsp 0.827 / 0.503.

Seed-paired differences (mean of the 2 pairs [range]):

| pair | held-out RL | worst held-out cluster | other campaigns' evaders | train pool | exploitability | evader Vendi |
|---|---|---|---|---|---|---|
| hedge - uniform | +0.100 [+0.014, +0.186] | +0.161 [+0.046, +0.276] | +0.036 [+0.009, +0.063] | +0.047 [-0.007, +0.101] | +0.007 | +0.043 |
| qd_dpp - uniform | -0.041 [-0.108, +0.026] | -0.052 [-0.163, +0.059] | +0.026 [+0.023, +0.029] | -0.008 | +0.004 | -0.107 |
| qd_dpp - hedge | -0.140 [-0.293, +0.013] | -0.213 [-0.439, +0.013] | -0.010 | -0.055 [-0.098, -0.012] | -0.002 | -0.149 |
| pfsp - uniform | +0.038 [-0.057, +0.133] | +0.072 [-0.037, +0.181] | **-0.226** [-0.262, -0.190] | -0.028 | +0.011 | **+0.529** [+0.412, +0.647] |
| qd_dpp - pfsp | -0.079 [-0.107, -0.051] | -0.124 [-0.126, -0.122] | **+0.252** [+0.213, +0.292] | +0.020 | -0.006 | -0.636 |

Capture-only (secondary, amendment 5) gives the same ordering: hedge - uniform held-out RL +0.112, worst cluster +0.153; qd_dpp - uniform -0.019 / -0.035; pfsp - uniform on other campaigns' evaders -0.290.

**At 0.15 m** ([R15_rescore/F3_sampler_sp/summary.md](R15_rescore/F3_sampler_sp/summary.md); 0.15 m convention):

| final pursuer, J | uniform | hedge | qd_dpp | pfsp |
|---|---|---|---|---|
| held-out RL (v10) | 0.952 [0.944, 0.959] | **0.974** [0.960, 0.989] | 0.936 [0.900, 0.973] | 0.944 [0.894, 0.994] |
| held-out worst cluster | 0.880 [0.846, 0.914] | **0.897** [0.874, 0.921] | 0.859 [0.842, 0.877] | 0.884 [0.838, 0.931] |
| other campaigns' evaders | 0.940 [0.923, 0.957] | 0.965 [0.957, 0.973] | 0.949 [0.938, 0.960] | **0.898** [0.898, 0.899] |
| own campaign's evaders | 0.979 | 0.994 | 0.996 | **0.930** |
| thesis train pool | 0.715 | 0.784 | 0.729 | 0.787 |
| held-out scripted | 0.901 | 0.920 | 0.911 | 0.930 |
| X3 exploiters | 0.986 | 0.990 | 0.987 | 0.986 |
| exploitability (fresh exploiter) | 0.752 | 0.814 | 0.695 | **0.497** |
| evader Vendi (distinct RL evaders, max 4) | 2.449 | 2.475 | 2.336 | **3.019** |

Evader Vendi changes slightly because its descriptors include J vs the F3 pursuers. The sampling probabilities are training statistics and do not change.

Per seed (seed 0 / seed 1), held-out RL: uniform 0.959 / 0.944; hedge 0.960 / 0.989; qd_dpp 0.973 / 0.900; pfsp 0.994 / 0.894. Worst held-out cluster: uniform 0.914 / 0.846; hedge 0.874 / 0.921; qd_dpp 0.877 / 0.842; pfsp 0.931 / 0.838.

Seed-paired differences at 0.15 m (mean of the 2 pairs [range]):

| pair | held-out RL | worst held-out cluster | other campaigns' evaders | train pool | exploitability | evader Vendi |
|---|---|---|---|---|---|---|
| hedge - uniform | +0.022 [+0.000, +0.044] | +0.017 [-0.040, +0.075] | +0.025 [+0.001, +0.050] | +0.069 [-0.007, +0.145] | +0.062 [+0.019, +0.106] | +0.026 [-0.091, +0.143] |
| qd_dpp - uniform | -0.016 [-0.045, +0.013] | -0.021 [-0.037, -0.004] | +0.009 [+0.003, +0.015] | +0.013 [-0.007, +0.034] | -0.056 [-0.116, +0.004] | -0.113 [-0.159, -0.068] |
| qd_dpp - hedge | -0.038 [-0.089, +0.013] | -0.038 [-0.079, +0.003] | -0.016 [-0.035, +0.002] | -0.056 [-0.111, -0.000] | -0.119 [-0.222, -0.015] | -0.139 [-0.211, -0.068] |
| pfsp - uniform | -0.008 [-0.050, +0.034] | +0.004 [-0.009, +0.017] | **-0.042** [-0.058, -0.025] | +0.072 [+0.030, +0.113] | -0.254 [-0.266, -0.243] | **+0.569** [+0.441, +0.697] |
| qd_dpp - pfsp | -0.008 [-0.021, +0.006] | -0.025 [-0.054, +0.004] | **+0.051** [+0.040, +0.061] | -0.058 [-0.079, -0.037] | +0.198 [+0.150, +0.246] | -0.683 [-0.765, -0.600] |

Bold marks the cells bolded in the 0.10 m tables where the same reading still holds. Capture-only at 0.15 m: hedge - uniform held-out RL +0.022, worst cluster +0.006; qd_dpp - uniform -0.020 / +0.007; pfsp - uniform on other campaigns' evaders -0.048.

What changes at 0.15 m:
- Most of Hedge's advantage over uniform is near misses: held-out RL +0.022 (seed 0: +0.000), worst cluster +0.017, now mixed across seeds. Hedge still has the highest mean on held-out RL and the worst cluster, but "higher on both seeds" no longer holds for the worst cluster.
- PFSP's specialisation shrinks but remains (other campaigns' evaders still negative on both seeds; own campaign 0.930 vs 0.979-0.996). QD-DPP stays close to uniform, and its gap to Hedge shrinks.
- "No sampler changes exploitability" does not hold at 0.15 m: exploitability is 0.50-0.81, PFSP's pursuer is the least exploitable (both seeds) and Hedge is more exploitable than uniform (both seeds). These are lower bounds (0.15 m convention).
- Against the pre-registered "all paired differences within +/- 0.05": at 0.15 m every difference vs uniform on held-out RL, the worst cluster and other campaigns' evaders is within it, but the train pool and exploitability differences are not.

Findings:
- **Hedge (Roncero) is the best sampler in self-play on average** (the single best held-out run is PFSP seed 0, 0.910): higher than uniform on held-out RL and the worst held-out cluster on **both** seeds, though the size differs strongly between seeds (held-out RL +0.014 / +0.186); J is also higher on average on the other metrics. This is the direction Roncero reports and the **opposite** of our fixed-pool result D1 (win-rate softmax worse than uniform on 5/5 seeds); the protocols differ (co-evolution, both roles, Hedge eta = 2 with gamma 0.7 vs softmax with a 0.5 floor on a fixed pool).
- **QD-DPP does not improve on uniform** (mixed across seeds) and is below Hedge on average (held-out RL seed 0 +0.013, seed 1 -0.293); on other campaigns' evaders it is level with Hedge and slightly above uniform. Its seed 1 is the worst held-out result of all 8 campaigns.
- **PFSP (no uniform share) produces the most diverse evader populations** (both seeds) but the most specialised pursuer: clearly worse against the other campaigns' evaders (both seeds) and even against its own campaign's evaders (0.776 vs 0.94-0.97); mixed on held-out RL (+0.133 / -0.057).
- **No sampler changes exploitability**: every self-play pursuer is ~fully exploitable (0.97-0.98), as in F2c.
- Predictions (pre-registered 10-28 / amendments 1-3): "all paired differences within +/- 0.05": **did not hold** for hedge - uniform (+0.10 / +0.16) and pfsp on other campaigns' evaders (-0.23); held for exploitability and most qd_dpp - uniform differences. "D1: hedge <= uniform": **did not hold** (Roncero's "hedge > uniform" is the observed direction). "qd_dpp ~ uniform": **held** on held-out RL (-0.041), marginally outside on the worst cluster (-0.052). "pfsp <= uniform on held-out RL and worst cluster": **did not hold** on the means (+0.038 / +0.072, mixed seeds). "pfsp has the highest max sampling probability": **held** (0.988). "qd_dpp >= pfsp": **did not hold** on held-out RL / worst cluster (-0.079 / -0.124), **held** on other campaigns' evaders (+0.252). AgilePE's claim "PFSP sustains diversity" (evader Vendi pfsp >= uniform): **consistent** (+0.529, both seeds).
- Limitations: 2 seeds per sampler (descriptive only); one exploiter per pursuer; the sampler only reweights a population of 4-5 RL opponents per role, so the distributions differ less than the names suggest (except pfsp).

<a id="f3-posthoc"></a>

### F3 post-hoc: transitivity per sampler (added 2026-11-09; not pre-registered, no new runs)

X1's measures on the F3 campaigns: additive-logit R² (one strength per player) and rank-reversal fraction (delta 0.1; a pursuer pair ordered one way on one evader and the other way on another). [F3_sampler_sp/transitivity.md](F3_sampler_sp/transitivity.md) (matrices included), `transitivity.json`, `exps/f3_transitivity.py`. Within each campaign: pursuer stages 2-8 x RL evader stages 1-7, from the in-campaign stage evals, 0.10 m only (pursuer stage 0 is left out because evader stage 1 never played it):

| sampler | R² (J, mean of 2 seeds) | reversals (J, mean of 2 seeds) | final pursuer (P8) vs older evaders, min J (mean of 2 seeds) |
|---|---|---|---|
| uniform | 0.728 | 0.000 | 0.855 (vs E7) |
| hedge | 0.671 | 0.000 | 0.905 (vs E7) |
| qd_dpp | 0.672 | 0.000 | 0.935 (vs E7) |
| pfsp | 0.385 | 0.236 | 0.500 (vs E5) |

Across campaigns (the 8 F3 final pursuers x each sampler's RL evaders, stage 1 excluded; F3c evals):

| evader set | n evaders | R² 0.10 m (0.15 m) | reversals 0.10 m (0.15 m) |
|---|---|---|---|
| uniform | 6 | 0.921 (0.839) | 0.007 (0.000) |
| hedge | 6 | 0.924 (0.829) | 0.005 (0.000) |
| qd_dpp | 6 | 0.902 (0.779) | 0.000 (0.000) |
| pfsp | 6 | **0.748** (0.747) | **0.105** (0.045) |
| all 24 | 24 | 0.835 (0.765) | 0.032 (0.010) |

- **Uniform, Hedge and QD-DPP campaigns are ordinally transitive**: staircase matrices (P_k vs older evaders 0.79-1.00, vs newer evaders 0.01-0.14), no rank reversals, and the final pursuer still beats every older evader (always worst against the latest one, E7). Their R² is only 0.65-0.73 because a 4 x 4 step-shaped matrix with cells near 0.01 / 0.99 fits an additive logit poorly; the reversal fraction is the better measure here.
- **PFSP campaigns are not transitive**: the final pursuer has forgotten an older evader. This is the forgetting that Roncero attributes to latest-opponent training; PFSP without a uniform share behaves like it.
- Across campaigns the game is mostly transitive (close to X1's 0.777-0.835 / 0.024-0.045); PFSP's evaders are the exception, consistent with their higher diversity (Vendi 2.985) and with PFSP's most specialised pursuer. At 0.15 m the reversals fall to 0.000-0.045; R² also falls because most cells approach 1.
- Terminology (applied 2026-11-09): the stage-to-stage pattern previously called "cycling" in F2c is ordinally transitive in uniform / Hedge / QD-DPP campaigns, so it is now called leapfrogging; only PFSP shows forgetting (a true cycle back to an older opponent).
- Limitations: 2 seeds; 4 x 4 within-campaign matrices, half from pursuer-side and half from evader-side evals.

<a id="f4"></a>

## F4_estimator_sp v2 (campaigns done 2026-10-31 16:36; F4c done 22:09; analysis fixed 2026-11-02 10:25; 3 seeds per arm)

Self-play campaigns (reference papers' protocol: uniform sampling, 9 stages x 300M frames, pursuer first) in which the pursuer **never observes the true evader velocity** and is trained and evaluated with sensor noise. Both arms get an *estimated* evader velocity: **ema** = EMA-filtered finite difference of noisy positions (A3d V_ema, the classical baseline); **nf** = learned velocity estimate + learned acceleration estimate (A3d V_nf). Frozen pursuers seen by the evader get the same estimators with clean inputs. 3 campaign seeds per arm (0 / 100 / 200), final pursuer (stage 8). [F4_estimator_sp/summary.md](F4_estimator_sp/summary.md), per-campaign values in `results.json`. Bookkeeping: the driver's first summary (10-31 22:09) still used the v1 arm names, so the ema arm was missing; rebuilt from the eval files with the pre-registered contrast nf - ema (no data changed).

| final pursuer vs | ema | nf | nf - ema (seed-paired) |
|---|---|---|---|
| thesis train pool | 0.396 [0.302, 0.459] | 0.452 [0.364, 0.613] | +0.056 [-0.081, +0.186] |
| held-out RL (v10) | 0.272 [0.243, 0.311] | 0.394 [0.302, 0.562] | +0.122 [-0.009, +0.301] |
| held-out RL, noise-free eval | 0.280 [0.249, 0.321] | 0.414 [0.311, 0.572] | +0.134 [-0.010, +0.300] |
| held-out scripted | 0.913 [0.834, 0.974] | 0.878 [0.825, 0.949] | -0.035 [-0.106, +0.027] |
| X3 exploiters | 0.459 [0.262, 0.703] | **0.900** [0.791, 0.957] | **+0.441 [+0.254, +0.541]** |
| X3 exploiters, noise-free eval | 0.517 [0.321, 0.755] | 0.911 [0.804, 0.965] | **+0.394 [+0.210, +0.490]** |
| own campaign's RL evaders | 0.744 [0.719, 0.779] | 0.770 [0.699, 0.863] | +0.025 [-0.037, +0.084] |
| other F4 campaigns' RL evaders | 0.499 [0.415, 0.543] | **0.695** [0.581, 0.830] | **+0.196 [+0.132, +0.291]** |
| exploitability (fresh exploiter, 100M frames) | **0.675** [0.552, 0.786] | 0.872 [0.829, 0.911] | **+0.197 [+0.125, +0.277]** (nf worse) |

How the fresh exploiters win (fractions of episodes):

| arm (mean of 3 seeds) | J vs exploiter | capture | pursuer crash | timeout | evader crash / OOB |
|---|---|---|---|---|---|
| ema | 0.325 | 0.130 | 0.000 | 0.670 | 0.193 |
| nf | 0.128 | 0.090 | 0.603 | 0.273 | 0.037 |

**At 0.15 m** ([R15_rescore/F4_estimator_sp/summary.md](R15_rescore/F4_estimator_sp/summary.md); 0.15 m convention):

| final pursuer vs | ema | nf | nf - ema (seed-paired) |
|---|---|---|---|
| thesis train pool | 0.566 [0.430, 0.673] | 0.622 [0.497, 0.802] | +0.057 [-0.106, +0.208] |
| held-out RL (v10) | 0.437 [0.386, 0.486] | **0.607** [0.465, 0.843] | **+0.170 [+0.028, +0.404]** |
| held-out RL, noise-free eval | 0.456 [0.397, 0.516] | 0.621 [0.496, 0.848] | **+0.165 [+0.002, +0.394]** |
| held-out scripted | 0.960 [0.910, 0.997] | 0.962 [0.939, 0.992] | +0.002 [-0.018, +0.029] |
| X3 exploiters | 0.713 [0.515, 0.938] | **0.983** [0.958, 0.997] | **+0.269 [+0.059, +0.443]** |
| X3 exploiters, noise-free eval | 0.776 [0.620, 0.966] | 0.988 [0.968, 0.999] | **+0.212 [+0.033, +0.348]** |
| own campaign's RL evaders | 0.910 [0.838, 0.946] | 0.953 [0.925, 0.987] | +0.043 [-0.019, +0.107] |
| other F4 campaigns' RL evaders | 0.718 [0.611, 0.783] | **0.875** [0.732, 0.978] | **+0.156 [+0.121, +0.218]** |
| exploitability (fresh exploiter, 100M frames) | 0.430 [0.304, 0.494] | 0.470 [0.398, 0.516] | +0.040 [-0.095, +0.212] |

How the fresh exploiters win at 0.15 m (fractions of episodes; computed with `rescore.rescore` on the F4 exploiter eval files, which reproduces the 0.10 m table above):

| arm (mean of 3 seeds) | J vs exploiter | capture | pursuer crash | timeout | evader crash / OOB |
|---|---|---|---|---|---|
| ema | 0.570 | 0.420 | 0.000 | 0.427 | 0.147 |
| nf | 0.530 | 0.513 | 0.300 | 0.170 | 0.013 |

Post-hoc, stage-1 evaders excluded, at 0.15 m: other campaigns' evaders ema 0.628 [0.488, 0.712], nf 0.835 [0.645, 0.971], nf - ema **+0.207 [+0.156, +0.287]**; own campaign ema 0.880 [0.785, 0.928], nf 0.938 [0.903, 0.984], nf - ema +0.058 [-0.024, +0.143].

What changes at 0.15 m:
- The nf generalisation advantage holds and now also reaches held-out RL (CI excludes 0; at 0.10 m it just included 0). The X3-exploiter and other-campaigns gaps shrink; both CIs still exclude 0.
- **"nf is more exploitable" does not hold at 0.15 m** (CI includes 0; both arms at 0.43-0.47). nf-s1 / s2 exploiters still win mainly by making the pursuer crash, but the pursuer now captures 0.45-0.60 of the time against nf exploiters and 0.39-0.46 against ema exploiters. Lower bounds (0.15 m convention).
- For the prediction: held-out RL now **holds**; X3 exploiters still **holds**; exploitability lower for nf still does not hold (no difference).
- Both arms are still well below the full-state F1 pursuers on held-out RL (0.44-0.61 vs 0.80-0.90 in F1 at 0.15 m).

Findings (at 0.10 m):

- With learned estimators the self-play pursuer **generalises better** to the other campaigns' evaders and the X3 exploiters (CIs exclude 0); held-out RL +0.122 (CI just includes 0); train pool and held-out scripted: no difference. Noise-free evaluation gives the same picture, so this is not only noise robustness.
- But the nf pursuers are **more exploitable** (CI excludes 0). In 2 of 3 nf campaigns the exploiter makes the pursuer crash into the ground (88-92 %), the F2c failure mode. The ema exploiters win by survival to timeout and partly fail themselves (evader crash / OOB 9-32 %), which lowers the ema arm's exploitability. Captures against the exploiter are similarly low in both arms (0.05-0.14).
- Without the true evader velocity both arms remain far below the full-state pursuers (held-out RL 0.27-0.39 vs 0.63-0.84 in F1), consistent with A3b / A3d.
- On the fixed pool (A3d closed loop) nf and ema did not differ (+0.02 to +0.03, n.s.); under co-evolution nf is clearly better at generalisation. The co-evolving opponents differ between arms, so the arms are compared on the shared test sets and on each other's evaders, not on their own pool.
- Prediction "nf > ema on held-out RL and X3 exploiters by >= 0.05; exploitability lower for nf (low confidence)": X3 exploiters **held** (+0.441); held-out RL **held in direction and size, not significant** (+0.122, CI includes 0); exploitability **did not hold** (nf higher by +0.197).
- **Post-hoc (11-04, plan §9): stage-1 evaders excluded.** Stage-1 evaders are byte-identical across campaigns with the same seed (nf-sK and ema-sK share theirs), so "other campaigns' evaders" contained a copy of each pursuer's own stage-1 opponent. Without them: other campaigns' evaders ema 0.367 [0.274, 0.417], nf 0.618 [0.463, 0.788], nf - ema **+0.252 [+0.189, +0.371]**; own campaign ema 0.683 [0.633, 0.753], nf 0.712 [0.629, 0.839], nf - ema +0.029 [-0.035, +0.086]. Conclusions unchanged; the registered numbers above are unchanged (`*_no_s1` columns in `results.json` / `summary.md`).
- Limitation: 3 seeds, one exploiter per pursuer; the estimator is the clean-trained MLP chosen by the A3d rule, not the better noise-trained GRU found later (A3e).

<a id="f5"></a>

## F5_acc_sp Exp 1 / F5c (3 seed pairs; campaigns done 2026-11-07 06:45; F5c done 08:31; written up 2026-11-07 17:45; descriptive)

RQ2 under the reference papers' protocol: does the learned acceleration estimate (A2b machinery, velocity observed) help the pursuer in full self-play? New arm **uniform_rls**: F3 protocol (uniform sampler on both roles, plain observation + the learned estimate of the evader's mean acceleration over the next 0.2 s, online RLS on the last layer, 9 stages x 300M frames, pursuer first, warm start, clean training; frozen pursuers seen by the evader run the same estimator on clean inputs), campaign seeds 0 / 100 / 300. **uniform_plain** = F2-plain (seed 0) + F3-uniform-s1 (seed 100) + the new uniform_plain-s2 (seed 300); **uniform_fd** = F2-acc (finite-difference acceleration, 1 seed). Final pursuer (stage 8), evaluated clean and with the A3c sensor-noise model (eval only); RLS ablation = the same pursuer with RLS frozen at eval (B1). Amendment 2 reports a difference whose 3-seed CI excludes 0 as supported (coarse). [F5_acc_sp/summary_exp1.md](F5_acc_sp/summary_exp1.md); per-seed values in `results_exp1.json`; 2-seed analysis kept as [summary_exp1_2seeds.md](F5_acc_sp/summary_exp1_2seeds.md); every J at 0.15 m in [R15_rescore/F5_acc_sp/summary_exp1.md](R15_rescore/F5_acc_sp/summary_exp1.md).

Deviations: (a) Amendment 1: the estimator was retrained before the campaigns (H* = 10 by the A2a rule; NF + RLS (S1) error 0.110 m/s vs 0.143 for finite-difference persistence on val, -23 %; on test 0.143 vs 0.174; [estimator/summary.md](F5_acc_sp/estimator/summary.md)). (b) The user paused Exp 2 (`qd_dpp_rls`) on 11-05, so F5c was split (11-05 16:08) and Exp 1 is analysed alone; "campaign evaders" are the RL evaders of the 12 non-paused plain-evader campaigns (8 F3, 2 F5 uniform_rls seeds 0 / 100, and the 2 seed-300 campaigns), stage-1 evaders excluded. (c) **Amendment 2** (11-06 12:45, decided after the 2-seed results were seen; optional-stopping risk disclosed, no further seeds): a third seed pair (seed 300), and every Exp 1 pursuer re-evaluated against the new campaigns' evaders. The 2-seed numbers (11-06 12:40) are superseded. Per-seed values below are in seed order 0 / 100 / 300; 0.15 m values in parentheses (0.15 m convention; see the F5 post-hoc section).

| final pursuer, J at 0.10 m (0.15 m) | uniform_rls clean | uniform_plain clean | uniform_fd clean | uniform_rls noisy | uniform_plain noisy | uniform_fd noisy |
|---|---|---|---|---|---|---|
| held-out RL (v10) | **0.871** [0.812, 0.921] (0.986) | 0.780 [0.696, 0.866] (0.965) | 0.893 (0.996) | **0.731** [0.717, 0.745] (0.934) | 0.645 [0.548, 0.746] (0.883) | 0.541 (0.776) |
| held-out worst cluster | **0.789** [0.708, 0.839] (0.937) | 0.661 [0.540, 0.797] (0.889) | 0.827 (0.950) | **0.614** [0.597, 0.645] (0.893) | 0.487 [0.348, 0.655] (0.804) | 0.440 (0.717) |
| other campaigns' evaders | 0.835 [0.742, 0.895] (0.965) | 0.862 [0.837, 0.899] (0.958) | 0.657 (0.941) | 0.640 [0.575, 0.700] (0.894) | **0.780** [0.765, 0.807] (0.935) | 0.293 (0.519) |
| own campaign's evaders | 0.972 (0.995) | 0.946 (0.984) | - | 0.750 (0.967) | **0.865** (0.973) | - |
| thesis train pool | 0.619 (0.809) | 0.595 (0.738) | 0.495 (0.775) | 0.539 (0.725) | 0.541 (0.689) | 0.398 (0.555) |
| held-out scripted | 0.867 (0.947) | 0.808 (0.908) | 0.876 (0.956) | 0.827 (0.939) | 0.762 (0.898) | 0.805 (0.936) |
| X3 exploiters | 0.975 (0.993) | 0.955 (0.987) | 0.986 (0.996) | 0.923 (0.979) | 0.903 (0.976) | 0.892 (0.965) |
| exploitability (fresh exploiter) | 0.957 (0.645) | 0.974 (0.772) | 0.965 (0.327) | 0.944 (0.728) | 0.976 (0.824) | 0.751 (0.641) |

Per seed (0 / 100 / 300), clean:
- held-out RL: uniform_rls 0.879 / 0.812 / 0.921; uniform_plain 0.777 / 0.696 / 0.866.
- other campaigns' evaders: uniform_rls 0.895 / 0.868 / 0.742; uniform_plain 0.850 / 0.837 / 0.899.

Seed-paired differences (3 pairs [CI]; uniform_fd: 1 pair), at 0.10 m (0.15 m):

| pair | held-out RL | worst held-out cluster | other campaigns' evaders | own campaign | train pool | exploitability |
|---|---|---|---|---|---|---|
| rls - plain, clean | **+0.091** [+0.055, +0.116] (+0.021 [+0.005, +0.030]) | **+0.128** [+0.042, +0.174] (+0.049 [+0.011, +0.109]) | -0.027 [-0.157, +0.046] (+0.007 [-0.002, +0.015]) | +0.026 [+0.013, +0.035] (+0.011) | +0.024 [-0.085, +0.102] (+0.071 [+0.054, +0.093]) | -0.018 [-0.028, -0.005] (-0.127 [-0.258, +0.011]) |
| rls - plain, noisy | +0.086 [-0.014, +0.198] (+0.051 [+0.011, +0.116]) | +0.127 [-0.058, +0.296] (+0.089 [+0.021, +0.183]) | **-0.140** [-0.232, -0.065] (-0.041 [-0.079, -0.021]) | **-0.115** [-0.235, -0.017] (-0.007) | -0.002 [-0.085, +0.079] (+0.036) | -0.032 [-0.050, -0.022] (-0.095 [-0.136, -0.064]) |
| fd - plain, clean | +0.117 (+0.037) | +0.181 (+0.037) | -0.193 (-0.021) | - | -0.106 (+0.009) | -0.010 (-0.428) |
| fd - plain, noisy | -0.100 (-0.105) | -0.017 (-0.074) | **-0.472** (-0.420) | - | -0.161 (-0.161) | -0.226 (-0.173) |
| rls - rls frozen, clean | -0.001 [-0.005, +0.004] (+0.001) | -0.002 (-0.002) | +0.012 [+0.001, +0.022] (+0.003) | +0.007 (-0.000) | +0.001 (+0.000) | +0.015 [+0.003, +0.027] (+0.065 [+0.018, +0.104]) |
| rls - rls frozen, noisy | +0.031 [+0.009, +0.049] (+0.020) | +0.039 [+0.006, +0.063] (+0.031) | **-0.103** [-0.140, -0.069] (-0.018 [-0.042, -0.003]) | -0.073 [-0.173, +0.039] (+0.001) | -0.025 [-0.034, -0.012] (-0.009) | +0.027 [+0.018, +0.035] (+0.037 [+0.017, +0.070]) |

Capture-only (secondary) has the same signs. rls - plain on held-out RL: +0.127 clean, +0.099 noisy. On other campaigns' evaders: -0.029 clean, -0.167 noisy.

Findings:
- **Clean: the learned acceleration estimate helps on held-out evaders, on all 3 seed pairs**: held-out RL +0.091 and worst held-out cluster +0.128, both CIs exclude 0; smaller supported gains: own campaign +0.026, X3 exploiters +0.020, held-out scripted +0.059. It does **not** help against the other campaigns' evaders (-0.027; +0.046 / +0.031 / -0.157 per pair) or on the train pool (+0.024; seed 300: -0.085). Exploitability is ~unchanged (-0.018).
  - The third pair weakened the 2-seed result: other campaigns' evaders went from +0.034 to -0.027, train pool from +0.078 to +0.024, held-out RL from +0.110 to +0.091.
  - The seed-300 uniform_rls pursuer is the weakest against the other campaigns' evaders (0.742). It loses only by crashing: pursuer crash 0.265, timeout 0.000 (seeds 0 / 100: crash 0.119 / 0.149). Its worst opponents are the stage-7 evaders of other F5 campaigns (J 0.29-0.35).
- **Noisy: the learned estimate keeps a held-out gain on average but falls below plain against the self-play evaders.** Held-out RL +0.086, worst cluster +0.127 (both CIs include 0, because seed 300 is -0.014 / -0.058); other campaigns -0.140 and own -0.115, negative on all 3 pairs. Finite differencing collapses under noise (fd - plain -0.100 on held-out RL, -0.472 on other campaigns' evaders).
- **Running RLS under noise causes most of the noisy loss against self-play evaders** (rls - frozen, other campaigns' evaders -0.103, all 3 pairs). Under noise RLS helps a little on held-out RL (+0.031) and the worst cluster (+0.039) and is worse on the train pool (-0.025) and exploitability (+0.027). Clean, RLS changes nothing (all |difference| <= 0.015), as in A1b / A2b. The A3c result (RLS beats frozen under noise; pool-trained pursuers) is **not reproduced** in self-play.
- **Every pursuer stays ~fully exploitable at 0.10 m** (0.94-0.98): the fresh exploiters make the pursuer crash in 0.92-0.98 of the episodes (timeout 0). The one exception is uniform_fd under noise (0.751; pursuer crash 0.80).
- Plain self-play pursuers are noise-sensitive: from clean to noisy, held-out RL -0.135 and worst cluster -0.174 (other campaigns -0.082, train -0.054); M0 in A3c dropped -0.03.
- **At 0.15 m the clean advantage of the estimate shrinks to final-approach precision**: the gains are small though their CIs exclude 0; under noise the deficit against campaign evaders mostly disappears; exploitability falls to 0.65 (rls), 0.77 (plain) and 0.33 (fd), lower bounds: many exploiter wins are near misses inside 0.15 m.
- **Predictions (pre-registered 11-04 17:40), re-checked with 3 pairs:**
  - (1) Clean:
    - "rls - plain >= +0.05 on held-out RL": **held**. +0.091, CI excludes 0, every pair >= +0.055.
    - "no gain on other campaigns' evaders": **held** (-0.027).
    - "exploitability within +/- 0.05": **held** (-0.018).
  - (2) Noisy:
    - "plain pursuers lose <= 0.05": **did not hold**. Held-out RL -0.135, worst cluster -0.174, other campaigns -0.082, train -0.054. It held only for exploitability.
    - "fd falls below plain": **held**.
    - "rls >= plain on held-out RL": **held on the mean** (+0.086), not on every pair (seed 300: -0.014).
  - (4) RLS:
    - "clean, rls - frozen within +/- 0.03": **held**.
    - "noisy, rls > frozen by >= 0.03 on the train pool and lower exploitability": **did not hold** (-0.025; exploitability +0.027).
  - Prediction (3) belongs to Exp 2.
- Limitations:
  - 3 seed pairs (uniform_fd 1); the third pair was added after the first two were seen.
  - One exploiter per pursuer, trained against the RLS-on pursuer and reused for the frozen evaluation.
  - For self-play pursuers the held-out v10 evaders are easier than the train pool's late evaders (F2c caveat), so the worst-cluster and other-campaign columns matter more than the held-out mean.
  - The estimator is the MLP; A3e found a noise-trained GRU to be more accurate.
  - Noise is applied only at eval.

<a id="f5-posthoc"></a>

### F5 Exp 1, post-hoc: how evaders beat the self-play pursuers (added 2026-11-06 17:40; descriptive, not pre-registered)

Written before the seed-300 pair finished: pooled over seeds 0 / 100 only (the 2-seed F5c); the seed-300 pursuers also lose only by crashing (timeout 0). From existing eval files only ([F5_acc_sp/outcomes_posthoc.md](F5_acc_sp/outcomes_posthoc.md), `exps/f5_outcomes.py`; pooled over seeds, weighted by episodes, stage-1 evaders excluded from campaign evaders). An evader wins (episode not neutralised) only by a pursuer crash or a timeout.

- **Every evader win against the final F5 Exp 1 pursuers is a pursuer crash; timeout is 0.000 for every arm, evader group and noise condition.** Pursuer crash rate, clean, uniform_rls / uniform_plain: own campaign 0.039 / 0.064, other campaigns 0.130 / 0.162, held-out scripted 0.134 / 0.208, held-out RL 0.154 / 0.248, train pool RL (v9 / v11) 0.386 / 0.478, fresh exploiter 0.970 / 0.974 (uniform_fd: other campaigns 0.345, exploiter 0.968). The pursuer wins by capture (0.46-0.93 against non-exploiter groups), in ~1.1-1.7 s.
- **Crash episodes are near misses on low targets** (clean, crash vs capture episodes): same length (1.2-2.1 s vs 1.1-1.7 s), closest approach 0.13-0.18 m before the crash, evader lower (1.0-1.2 m vs 1.4-1.6 m), pursuer vertical speed about twice as high (1.3-1.7 vs 0.6-1.1 m/s): the pursuer dives at the evader, misses, and cannot pull up. **Scripted evaders, which cannot lure deliberately, also win only this way** (0.13-0.21), so the dive is a pursuer weakness, not only an evader tactic; learned evaders and exploiters trigger it more often.
- **Part of the non-exploiter pursuer crashes may be body contact, not a clean miss.** The Crazyflie collider (`cf2x_isaac.usd`) is one 0.10 x 0.10 x 0.03 m box per drone and the two drones are not collision-filtered, so the bodies can touch without a capture at centre distances 0.10-0.145 m (closest distance sampled at 50 Hz, physics at 100 Hz). Against campaign, test and train-pool evaders, 0.25-0.78 of the pursuer-crash episodes come within 0.145 m, and in the closest bin (0.10-0.12 m) the evader crashes in the same step in 0.03-0.21 of them (0.00-0.03 beyond 0.145 m). Against the fresh exploiters only 0.17-0.29 come within 0.145 m and both crash in <= 0.07: **the exploit is mainly a clean dive-and-miss.** Contact is not logged (consistent with, not proof of, collisions); a real Crazyflie would also crash on such contact.
- **Inside the campaigns, every evader stage learns to lure the current RL pursuers, and the next pursuer stage patches it** (F5 uniform_rls s0 / s1, F2-plain, F3-uniform-s1). Evader stages 3, 5 and 7 make the stage >= 2 pursuers crash in 0.79-0.99 of episodes (one exception: stage 3 of uniform_rls-s1 vs pursuer 2, 0.47) and beat the stage-0 pursuer by timeout instead (0.25-0.74); the next pursuer stage captures them in 0.68-0.98 of episodes (stage 8 vs evader stage 7: 0.68-0.90). The leapfrogging does not shrink from stage 3 to stage 7, and the final pursuer is still crashed by the last evader stage in 0.06-0.24 of episodes. No evader is trained against the final pursuer; the fresh exploiter plays that role and reaches 0.97.
- **Same reward, no crash weakness in pool-trained pursuers**: the X3 generalists (5 seeds) crash in 0.001-0.004 of episodes against scripted and 0.009-0.033 against RL evaders, and are beaten by timeout (exploiters: timeout 0.04-0.70, crash <= 0.002). The reward settings were not changed during the thesis, so the self-play opponent distribution is the leading explanation (not tested: training length, warm start and sampler also differ).
- **Capture radius 0.15 m instead of 0.10 m** (eval-only re-score, added 2026-11-06 18:25; section 5 of `outcomes_posthoc.md`, 2-seed values; the 3-seed values are in the F5c table above). Exact for the same policies: an episode is identical up to the first step with centre distance <= 0.15 m, where a 0.15 m radius would end it as a capture; J at 0.10 m from the episode files reproduces `results_exp1.json` exactly. On 2 seeds the rls - plain advantage shrinks (held-out RL +0.110 -> +0.030, worst cluster +0.171 -> +0.060) and the noisy deficit against campaign evaders mostly disappears (other -0.105 -> -0.020, own -0.164 -> -0.005). So much of the learned estimate's gain is converting passes at 0.10-0.15 m into captures (final-approach precision), and much of its noisy loss is near misses inside 0.15 m. Pool-trained X3 generalists gain too (X3 exploiters, seeds 0-3: 0.30-0.61 -> 0.68-0.92; held-out RL 0.37-0.96 -> 0.57-0.99): their exploiters' timeouts also contain close passes. The 0.10 m radius matches Roncero et al.
- Interpretation (hypothesis): each self-play pursuer stage only has to counter 2-4 specific RL evaders, starting from the previous aggressive pursuer, so patching each lure is cheaper than general caution near the ground. Limitations: episode means, not trajectories; the lower evader altitude in crash episodes may partly be spawn altitude; post-hoc.

<a id="f6"></a>

## F6_div_sp / F6c (campaigns done 2026-11-06 11:42 / 20:23; F6c done 2026-11-07 04:13; written up 17:45; 2 seeds, descriptive)

**Question:** can a diversity term for the evaders produce more diverse evaders while the pursuer stays as good as under Roncero's Hedge?

**Setup:** arm **hedge_div** = F3 `hedge` (plain obs, Hedge gamma 0.7 / eta 2 on both roles, 9 stages x 300M, seeds 0 / 100) + PSD-PSRO's policy-space diversity regulariser for the evaders only (amendment 1: Hedge instead of QD-DPP). Every RL evader after the first maximises beta * min(min_j d_j(s), cap), as a loss term and as a per-step intrinsic reward; d_j = mean-only KL to each earlier RL evader of its campaign; cap = 2. beta from the training-only pilot (F3 hedge-both-s0, evader stage 5, 100M frames per beta): J vs training pursuers 0.498 (beta 0), 0.101 (beta 0.1), 0.187 (beta 1.0); end distance 165 (beta 0.1) and 39 (beta 1.0); the rule chose **beta = 1.0** ([pilot/choice.json](F6_div_sp/pilot/choice.json)). F6c = F3c for each final pursuer plus the 8 F3 final pursuers vs the F6 evaders (probes, used for the evader Vendi score). Primary contrast: hedge_div - hedge (same seeds; 2 seeds, descriptive). [F6_div_sp/summary.md](F6_div_sp/summary.md); 0.15 m: [R15_rescore/F6_div_sp/summary.md](R15_rescore/F6_div_sp/summary.md).

| final pursuer, J at 0.10 m (0.15 m) | hedge_div | hedge | uniform | qd_dpp | pfsp |
|---|---|---|---|---|---|
| held-out RL (v10) | 0.575 [0.418, 0.731] (0.810) | 0.836 (0.974) | 0.736 (0.952) | 0.696 (0.936) | 0.775 (0.944) |
| held-out worst cluster | 0.467 [0.264, 0.669] (0.708) | 0.754 (0.897) | 0.593 (0.880) | 0.541 (0.859) | 0.665 (0.884) |
| other campaigns' evaders (F3, stage 1 excl.) | **0.417** [0.285, 0.549] (0.721) | 0.888 (0.965) | 0.852 (0.940) | 0.878 (0.949) | 0.626 (0.898) |
| own campaign's evaders | 0.956 (0.991) | 0.959 (0.994) | 0.936 (0.979) | 0.969 (0.996) | 0.776 (0.930) |
| thesis train pool | 0.426 (0.650) | 0.617 (0.784) | 0.570 (0.715) | 0.562 (0.729) | 0.542 (0.787) |
| held-out scripted | 0.827 (0.941) | 0.831 (0.920) | 0.795 (0.901) | 0.821 (0.911) | 0.826 (0.930) |
| X3 exploiters | 0.948 (0.991) | 0.964 (0.990) | 0.951 (0.986) | 0.958 (0.987) | 0.930 (0.986) |
| exploitability | 0.979 (0.686) | 0.979 (0.814) | 0.973 (0.752) | 0.977 (0.695) | 0.983 (0.497) |
| evader Vendi (max 4) | **3.253** [3.176, 3.330] | 2.499 | 2.456 | 2.350 | 2.985 |

hedge_div - hedge (2 pairs [range]), at 0.10 m (0.15 m):

| metric | difference |
|---|---|
| held-out RL | -0.262 [-0.372, -0.151] (-0.165 [-0.314, -0.015]) |
| worst held-out cluster | -0.287 [-0.428, -0.147] (-0.189) |
| other campaigns' evaders | -0.471 [-0.586, -0.356] (-0.244 [-0.388, -0.100]) |
| train pool | -0.191 (-0.134) |
| exploitability | -0.001 (-0.128) |
| evader Vendi | +0.754 [+0.633, +0.876] |

Against qd_dpp / uniform / pfsp, hedge_div is lower on other campaigns' evaders by -0.461 / -0.435 / -0.209 (both seeds) and has higher evader Vendi by +0.904 / +0.797 / +0.268.

Findings:
- **The diversity term produced more diverse evaders but a much weaker pursuer.** Evader Vendi is 3.33 / 3.18, above every F3 campaign (2.30-3.02) on both seeds. The hedge_div pursuer is below Hedge on held-out RL, the worst cluster, other campaigns' evaders and the train pool, on both seeds; held-out scripted, X3 exploiters (-0.016, mixed seeds), own campaign and exploitability are ~unchanged.
- **The regulariser was saturated, so it acted as a survival bonus, not as a diversity gradient.** Over the last 10 logged updates of evader stages 3 / 5 / 7 the mean min-KL distance was 52 / 15 / 28 (seed 0) and 31 / 13 / 18 (seed 1), always far above cap = 2 (lowest logged batch mean 4.4); the mean intrinsic reward per stage was 1.98-2.00 per step (maximum 2.0), so the loss term had almost no gradient. What remained is about +2 per step while the episode lasts, 20 x the evader's survival reward (`reward_step` 0.1); any episode end, including a pursuer crash (neutral in the game reward), ends this stream. The Vendi diversity is therefore a side effect of a different objective; a larger cap (or a normalised distance) would be needed to test the PSD-PSRO term itself.
- **The F6 evaders stopped luring, so the hedge_div pursuers never learned to resist it.** Inside the hedge_div campaigns evader stages 3 / 5 / 7 beat the stage >= 2 pursuers by a mix of timeout (0.31-0.66) and pursuer crash (0.22-0.45); in F3 hedge-both-s0 the same stages crash the pursuer in 0.96-0.99 of episodes, timeout 0.00. Against the F3 evaders, which do lure, the final hedge_div pursuers crash in 0.753 (seed 0) / 0.482 (seed 1) of episodes (F3 hedge pursuers 0.144 / 0.105; timeout 0 in all four). For the 8 F3 pursuers the F6 evaders are about as hard as the F3 evaders (mean J 0.801, pursuer crash 0.200; vs other F3 campaigns' evaders 0.811). Interpretation (post-hoc): with the term on, luring stops paying for the evader, and the anti-lure pressure that made Hedge's pursuer robust disappears.
- **At 0.15 m** much of hedge_div's deficit is near misses, but hedge_div - hedge is still negative on both seeds; its exploitability (a lower bound) falls below Hedge's.
- **Predictions (pre-registered 11-05 ~16:00, amendment 1 16:12):**
  - (1) Mechanism, mean distance >= cap/2 at the end of evader stages 3 / 5 / 7: **held**, trivially (13-52 >> 1); the term was saturated (see above).
  - (2) Diversity, Vendi above hedge (2.499) and qd_dpp (2.350) on both seeds and >= +0.3 vs hedge: **held** (+0.754; both seeds above every F3 value).
  - (3) Pursuer:
    - hedge_div - hedge >= -0.05 on held-out RL and the worst cluster: **did not hold** (-0.262 / -0.287, both seeds).
    - >= 0 on other campaigns' evaders: **did not hold** (-0.471).
  - (4) Exploitability unchanged (0.97-0.98): **held** (0.979).
  - The user's target (more diversity at no pursuer cost) was not met.
- **Consequence for the plan:** the regulariser at cap 2 / beta 1 is not a usable thesis method in its current form; F5 Exp 2 should not be rerun with Hedge + regulariser unless the term is redesigned (cap / normalisation) and re-piloted; since F7 may change the luring dynamics, that decision waited for F7c (user).
- Limitations: 2 seeds; Vendi is computed in F3's frozen descriptor space, which includes J vs the F3 pursuers, so a different way of winning (timeout vs lure) counts as diversity; in-campaign stage evals are vs each stage's own training opponents only; div_distance is a batch mean, not per state.

<a id="f7"></a>

## F7_floor_sp / F7c (campaigns done 2026-11-07 21:22; F7c done 22:30; written up 2026-11-08 14:45; 1 seed per arm, descriptive)

**Question:** evaders beat self-play pursuers by luring them into the floor (F5 post-hoc). Does (a) a pursuer floor penalty and (b) a 0.15 m capture radius in training remove that weakness?

**Setup** (pre-registered 11-06 19:30): two campaigns with the F3 uniform protocol (plain obs, uniform sampler on both roles, 9 stages x 300M, campaign seed 0) that differ from `thesis-F2-plain` (the baseline, trained at 0.10 m) only in **r15** (capture radius 0.15 m in training and in the in-campaign evals) and **floor_r15** (the same + pursuer floor penalty `reward_floor_weight` = 1.0: the evader's floor ramp, 0 at 0.6 m -> 1 per step at the 0.1 m floor; the pursuer's own crash already costs -100). F7c: the three final pursuers (stage 8), clean, evaluated at 0.10 m with per-episode files and re-scored exactly at 0.15 m, vs train pool, test set, the F5c campaign evaders, both F7 campaigns' RL evaders (stage 1 excluded) and **one fresh exploiter per pursuer trained under the 0.15 m rules** (100M frames, seeds 800 / 801 / 802). **0.15 m is the primary radius here**; 0.10 m numbers in parentheses (off the training radius for the F7 pursuers; for F2-plain the 0.15 m numbers are a re-score). [F7_floor_sp/summary.md](F7_floor_sp/summary.md), [results.json](F7_floor_sp/results.json).

| final pursuer, J at 0.15 m (0.10 m) | F2-plain | r15 | floor_r15 |
|---|---|---|---|
| exploitability vs its 0.15 m exploiter | 0.002 (0.022) **failed exploiter, see below** | **0.963** (0.989) | **0.968** (0.989) |
| pursuer crash vs that exploiter | 0.006 (0.036) | 0.965 (0.991) | 0.970 (0.991) |
| F2-plain vs its earlier 0.10 m exploiter (F5c), exact re-score | **0.755** (0.974) | | |
| held-out RL (v10) | 0.959 (0.777) | 0.934 (0.641) | 0.827 (0.490) |
| held-out worst cluster | 0.914 (0.646) | 0.886 (0.518) | 0.751 (0.303) |
| other campaigns' evaders (F5c sets) | 0.963 (0.850) | 0.942 (0.708) | 0.922 (0.650) |
| other F7 campaign's evaders | 0.901 (0.744) (both F7) | 0.844 (0.564) | 0.850 (0.496) |
| own campaign's evaders | 0.968 (0.918) | 0.944 (0.592) | 0.966 (0.620) |
| thesis train pool | 0.766 (0.601) | 0.731 (0.510) | 0.741 (0.520) |
| held-out scripted | 0.928 (0.834) | 0.900 (0.772) | 0.912 (0.791) |
| pursuer crash vs held-out scripted | 0.072 (0.171) | 0.100 (0.231) | 0.089 (0.213) |
| X3 exploiters | 0.988 (0.956) | 0.975 (0.902) | 0.983 (0.914) |

Contrasts at 0.15 m (0.10 m), 1 seed: floor_r15 - r15: held-out RL -0.107 (-0.150), worst cluster -0.135 (-0.215), other campaigns -0.020 (-0.059), exploitability +0.005 (+0.000); train / scripted / own / X3 within +/- 0.03. r15 - plain: held-out RL -0.025 (-0.136), worst cluster -0.028 (-0.128), other campaigns -0.021 (-0.141), other F7 evaders -0.056 (-0.180), train -0.035 (-0.091).

**F2-plain's 0.15 m exploiter failed to train (checked 11-08).** All three exploiters were set up identically (from scratch, 100M frames, 762 iterations). The F7 exploiters learned to lure within the first ~12 % of training (pursuer crash 0.87 at that point, 0.93-0.95 at the end); F2-plain's never did (pursuer crash <= 0.043 at every logged update, capture 0.89-0.99 from the 21st of 263 updates on). Under the 0.10 m rules all 12 earlier exploiters (F3c, F5c, including F2-plain's, seed 500) learned to lure (pursuer crash > 0.5 after 14-165 of 263-381 logged updates, 0.92-0.98 at the end). Luring F2-plain does not need the evader inside 0.15 m: in 77 % of the episodes in which its 0.10 m exploiter made it crash, the closest distance stayed > 0.15 m (median 0.178 m), so (exact re-score) that exploiter beats F2-plain under the 0.15 m rules in **0.755** of episodes, all by pursuer crash. F2-plain's exploitability in the 0.15 m game is therefore **>= 0.755**, not 0.002; the pre-registered "r15 - plain" exploitability contrast (+0.961) is an artefact of the failed exploiter (<= +0.208 against the best known evader).

Findings:
- **Neither change removes the luring weakness.** Both F7 pursuers are fully exploitable in the game they were trained for, and their exploiters win almost only by pursuer crash. Those exploiters lure from farther away (median closest distance in crash episodes 0.244 m (r15) / 0.233 m (floor_r15), only 2-3 % within 0.15 m; F5c's 0.10 m exploiters 0.142-0.198 m): post-hoc reading, a larger capture radius pushes the lure outwards and the pursuer still follows into the floor. Inside both campaigns evader stages 3 / 5 / 7 still crash the stage >= 2 pursuers in 0.91-0.99 (floor_r15) / 0.87-0.98 (r15) of episodes, as at 0.10 m (0.79-0.99), and the next pursuer stage again patches the latest evader (stage 8 vs stage 7: pursuer crash 0.08 / 0.14).
- **The floor penalty makes the pursuer worse on held-out RL evaders, and changes little else** (train pool, held-out scripted, own campaign and X3 exploiters within +/- 0.03). Post-hoc reading: the penalty adds at most 1 per step near the floor next to the -100 crash penalty the pursuer already has; it adds shaping, not a new incentive against crashing, and the evaders still find a lure.
- **Training at 0.15 m does not help the pursuer**: r15 is at or below F2-plain on every metric at 0.15 m, and lower at 0.10 m (-0.05 to -0.33), because it learned to close only to 0.15 m.
- **Cross-play:** the F7 evaders lure F2-plain less than they lure the F7 pursuers. At 0.15 m F2-plain crashes in 0.124 (floor_r15 evaders) / 0.079 (r15 evaders) of episodes; each F7 pursuer crashes in 0.161 / 0.157 of episodes against the other F7 campaign's evaders, 0.035 / 0.058 against its own.
- **Predictions (pre-registered 11-06 19:30; J at 0.15 m):**
  - (1) floor_r15 pursuer crash vs its exploiter < 0.50 and exploitability <= r15 - 0.10: **did not hold** (0.970; 0.968 vs 0.963).
  - (2) r15's exploiter wins mainly by pursuer crash: **held** (pursuer crash 0.965, exploitability 0.963). r15 exploitability within +/- 0.10 of F2-plain's: **did not hold as measured** (0.963 vs 0.002), but that measurement is invalid (failed exploiter); with the best known evader F2-plain is >= 0.755, so this part is **undecided** (it holds if F2-plain's true value is >= 0.863).
  - (3) floor_r15 pursuer crash vs held-out scripted < 0.05: **did not hold** (0.089; 0.213 at 0.10 m).
  - (4) floor_r15 held-out RL >= r15 - 0.05: **did not hold** (0.827 vs 0.934).
  - (5) In floor_r15, evader stages 3 / 5 / 7 make the stage >= 2 pursuers crash in < 0.50: **did not hold** (0.91-0.99).
- **Decision rule (pre-registered):** (1) did not hold, so the floor penalty + 0.15 m package is not recommended. r15 does not lower exploitability either (0.963 vs >= 0.755 for F2-plain), so neither is the radius alone. **The rules stay** (0.10 m capture radius in training, no floor penalty; J still reported at both radii). This does not depend on the failed F2-plain exploiter. Freeze and F5 Exp 2 / F6 redesign: the user decides.
- Limitations: 1 campaign per arm and 1 exploiter per pursuer, one of which failed (no second exploiter seed for F2-plain); one floor-penalty weight (1.0); F2-plain was trained at 0.10 m, so the r15 - plain contrast mixes the training radius with the evaluation radius; in-campaign evals are vs each stage's own training opponents only.

<a id="f6b"></a>

## F6b_div_sp / F6bc (redesigned diversity term; campaigns done 2026-11-09 15:14; F6bc done 16:09; written up 2026-11-10 14:50; 2 seeds, descriptive)

**Question:** with F6's diversity term redesigned so that it neither saturates nor pays a survival bonus, are the evaders more diverse while the pursuer stays as good as under Hedge?

**Setup** (pre-registered 11-08 15:40; amendment 1, 11-09 01:30): arm **hedge_divb** = F6 `hedge_div` (F3 `hedge` settings, Hedge on both roles, 9 stages x 300M, seeds 0 / 100) with only the term changed: d = RMS action-mean distance to the nearest earlier RL evader (action units, no division by sigma), bonus = 1 - exp(-d / tau), zero-mean (batch-centred) intrinsic reward, plus the bonus in the loss. The action-space distance and smooth bonus remove F6's hard cap plateau; batch-centering removes the positive mean intrinsic reward that acted as a survival bonus in F6.
- Pilot (training data only): tau = 0.0727 (median distance over the last quarter of the beta = 0 run; amendment 1, after v1's last-10 mean caught an end-of-run instability, 0.653). Guard reference = the stricter of the beta = 0 run and F3 hedge-both-s0's stage-5 evader (J 0.184, timeout 0.134). Only **beta = 0.03** passed the timeout guard (timeout 0.217; beta 0.1: 0.237, beta 0.3: 0.268, limit 0.234); none passed the "active" test, so the largest kept beta was chosen (pre-registered fallback). Beta 0.1 missed the cutoff narrowly (0.23750 vs the 0.23369 limit, 0.00381 over); the rule has no uncertainty margin, so the selected beta is sensitive to this single pilot estimate. [pilot/choice.json](F6b_div_sp/pilot/choice.json). The v1 campaigns (tau 0.653) were stopped at stage 5 and are not analysed.
- F6bc = F6c (train pool, test set, F3 + F6b campaign evaders, fresh exploiter seeds 650 / 651, F3 pursuers as probes for the evader Vendi in F3's frozen space). [F6b_div_sp/summary.md](F6b_div_sp/summary.md), `vs_f6.json`; 0.15 m (re-score done 2026-11-10): [R15_rescore/F6b_div_sp/summary.md](R15_rescore/F6b_div_sp/summary.md) (F3c, F6c and F6bc re-analysed together).

| final pursuer, J at 0.10 m (0.15 m) | hedge_divb | hedge | uniform | hedge_div (F6) |
|---|---|---|---|---|
| held-out RL (v10) | 0.708 [0.597, 0.820] (0.917) | 0.836 (0.974) | 0.736 (0.952) | 0.575 (0.810) |
| held-out worst cluster | 0.563 [0.406, 0.721] (0.831) | 0.754 (0.897) | 0.593 (0.880) | 0.467 (0.708) |
| other campaigns' evaders (F3, stage 1 excl.) | 0.886 [0.882, 0.891] (0.954) | 0.888 (0.965) | 0.852 (0.940) | 0.417 (0.721) |
| own campaign's evaders | 0.970 (0.996) | 0.959 (0.994) | 0.936 (0.979) | 0.956 (0.991) |
| thesis train pool | 0.574 (0.737) | 0.617 (0.784) | 0.570 (0.715) | 0.426 (0.650) |
| held-out scripted | 0.805 (0.904) | 0.831 (0.920) | 0.795 (0.901) | 0.827 (0.941) |
| X3 exploiters | 0.954 (0.985) | 0.964 (0.990) | 0.951 (0.986) | 0.948 (0.991) |
| exploitability | 0.983 (0.741) | 0.979 (0.814) | 0.973 (0.752) | 0.979 (0.686) |
| evader Vendi (max 4) | **2.365** [2.335, 2.395] (2.359) | 2.499 (2.475) | 2.456 (2.449) | 3.253 |

Seed-paired differences (2 pairs [range]), at 0.10 m (0.15 m):

| metric | hedge_divb - hedge | hedge_divb - uniform | hedge_divb - hedge_div (F6) |
|---|---|---|---|
| held-out RL | -0.128 [-0.285, +0.029] (-0.057) | -0.028 (-0.035) | +0.134 [-0.134, +0.402] (+0.107) |
| worst held-out cluster | -0.190 [-0.410, +0.029] (-0.067) | -0.030 (-0.049) | +0.097 (+0.123) |
| other campaigns' evaders | -0.002 [-0.015, +0.012] (-0.011) | +0.034 (+0.014) | **+0.469 [+0.341, +0.597]** (+0.232) |
| train pool | -0.044 (-0.048) | +0.003 (+0.021) | +0.148 (+0.087) |
| exploitability | +0.003 (-0.073) | +0.010 (-0.010) | +0.004 (+0.055) |
| evader Vendi | **-0.133** [-0.148, -0.119] | -0.091 | -0.888 |

In-campaign pursuer crash caused by evader stages 3 / 5 / 7 in the stage >= 2 pursuers (each stage's own training opponents, 0.10 m): hedge_divb 0.97 / 0.98 / 0.98 (seed 0), 0.95 / 0.97 / 0.97 (seed 1); hedge 0.97 / 0.98 / 0.98, 0.95 / 0.98 / 0.97; uniform 0.97 / 0.98 / 0.97, 0.95 / 0.89 / 0.96; F6 hedge_div 0.33 / 0.33 / 0.27, 0.22 / 0.33 / 0.37. Term at the end of evader stages 3 / 5 / 7 (last 10 updates): distance 0.191 / 0.076 / 0.078 (seed 0), 0.162 / 0.083 / 0.092 (seed 1) vs tau 0.073; bonus 0.57-0.82.

Registered mechanism check, unrounded (last-10-update mean distance / bonus at evader stages 3 / 5 / 7): seed 0 0.19131 / 0.81538, 0.07591 / 0.57875, 0.07810 / 0.56771; seed 100 0.16239 / 0.79501, 0.08335 / 0.57924, 0.09173 / 0.60546. All distances exceed tau = 0.07266 and all mean bonuses are below 0.9. The logged batch-mean intrinsic reward was effectively zero (mean across updates about 1e-11; maximum absolute update mean < 2.5e-9), confirming centering was applied. Nuance: the stage-3 `div_sat` diagnostic (fraction of samples with bonus > 0.9) was 0.463 / 0.426 at the endpoint and fell to 0.059-0.146 at stages 5 / 7; the smooth bonus has no zero-gradient cap, but many stage-3 samples were still near its asymptote.

Findings:
- **The redesign fixed F6's failure, but the evaders are not more diverse.** The term stayed active and unsaturated, and the evaders kept luring exactly like Hedge's (later pursuer stages crashed in 0.949-0.991 of episodes, vs 0.22-0.45 for F6's evaders). But evader Vendi is 2.335 / 2.395, below matched Hedge (2.454 / 2.543) on both seeds and close to QD-DPP (2.350). At the only weight that kept the evaders winning the same way (beta 0.03), the term moved the policy by little more than one ordinary stage does.
- **The pursuer is like Hedge's against self-play evaders, mixed on held-out evaders.** Other campaigns' evaders -0.002 (seed 0 +0.012, seed 1 -0.015), own +0.011, X3 exploiters -0.010; held-out RL / worst cluster +0.029 / +0.029 on seed 0 and -0.285 / -0.410 on seed 1 [seed labels corrected 2026-11-10; the 11-09 text had them swapped]. Against the F3 evaders it crashes in 0.131 / 0.111 of episodes (F3 hedge 0.144 / 0.105), and its exploiters win by pursuer crash (0.986 / 0.981).
- **Compared with F6, the lure-resistance is back** (other campaigns' evaders +0.469, both seeds), but Vendi fell by 0.888: removing the saturation did not deliver the intended quality-diversity trade-off.
- The F6b evaders are about as hard for the 8 F3 pursuers as the F3 evaders (J 0.860, pursuer crash 0.153; F3 vs other F3 campaigns 0.811).
- At 0.15 m the deficits vs Hedge shrink (table above); exploitability 0.741 vs 0.814 (lower bounds; exploiters trained for 0.10 m).
- **Predictions (pre-registered 11-08 15:40):**
  - (1) Mechanism (bonus <= 0.9 and distance >= tau at the end of stages 3 / 5 / 7): **held**.
  - (2) Win mode kept (stages 3 / 5 / 7 crash the stage >= 2 pursuers in >= 0.79): **held** (0.95-0.98).
  - (3) Diversity (Vendi > hedge on both seeds, >= +0.2): **did not hold** (-0.133).
  - (4) Pursuer: hedge_divb - hedge >= -0.05 on held-out RL and worst cluster: **did not hold** on the mean (-0.128 / -0.190; seed 0 +0.029, seed 1 -0.285); >= 0 on other campaigns' evaders: **did not hold**, narrowly (-0.002); hedge_divb - hedge_div > 0 on other campaigns' evaders on both seeds: **held** (+0.341 / +0.597).
  - (5) Exploitability unchanged: **held** (0.983).
  - **Success = (3) and (4): not met.** Pre-registered consequence: RQ1 is answered negatively (diversity in sampling, D1 / F3, and in training, F6 / F6b, does not beat Hedge); Hedge is the sampler of the final setup.
- Limitations:
  - 2 seeds; the pilot's weight choice depended on amendment 1's guard reference (with the original reference, the rule would have chosen beta 0.1); one weight tested in campaigns.
  - Vendi in F3's frozen descriptor space; one exploiter per pursuer.

<a id="f8"></a>

## F8_roncero_sp / F8c (Roncero et al. 2026's rules; re-run with the k_sm fix: campaigns done 2026-11-11 03:39, F8c done 05:36; written up 2026-11-11 11:30; 2 seeds, descriptive)

**Question:** do evaders still beat self-play pursuers by luring them into the floor when the game uses Roncero et al.'s reward and episode endings? (Is the weakness created by the thesis rules, or is it in the pursuer?)

**Superseded first run (11-10), withdrawn.** It had two bugs ([audit appendix](#audit-2026-11-10)): Roncero's k_sm smoothness term was 0 in the reward (computed once per physics substep), and F8c evaluated pursuer stage 8 instead of 24 (stage-capped policy loader). Its campaigns stay on disk as a "Roncero without smoothness" variant (in-campaign lure rates also 0.00); outputs in `F8_roncero_sp/archive_stage8_pursuer_20261110/` and `archive_ksm0_roncero_exploiters_20261110/`. Everything below is from the re-run (amendment 2, 11-10 19:25).

**Setup** (pre-registered 11-09 12:21; amendment 1, 12:28; amendment 2, 11-10 19:25):
- Campaigns `thesis-F8b-roncero-s{0,100}`: our Crazyflie, observations, 4 x 4 x 2.9 m arena and 0.10 m capture radius; Hedge on both roles (gamma 0.7, eta 2); **26 stages x 50M frames = Roncero's 13 generations** (650M frames per agent).
- `reward_mode=roncero` = Roncero v3 Eqs. (8)-(11) with his coefficients: shared regularisation (body rate k_br, action smoothness k_sm, -10 for the agent's own out-of-bounds: own crash or leaving the arena, both agents); pursuer capture bonus 10 x beta(closing speed > 2 m/s) + approach 0.25 x distance closed; evader +0.0025 per step and -10 if captured, **nothing when the pursuer fails**. **Capture is terminal; crashes, leaving the arena and the timeout are truncations** (the value target bootstraps; PPO `gae_cut_at_truncation`). Not copied: his drone, arena, domain randomisation.
- F8c: both final pursuers (stage 24) evaluated under the thesis rules vs train pool, test set, the F3 campaigns' evaders and all F8 campaigns' evaders (13 stages each), plus two fresh 100M-frame exploiters each: one under the **thesis rules** (a pursuer crash ends the game at 0 for the evader, so luring pays) and one under **Roncero's rules**. The F3 hedge-both s0 / s1 final pursuers get a Roncero-rules exploiter too (their thesis-rules exploiters are F3c's). [F8_roncero_sp/summary.md](F8_roncero_sp/summary.md), `results.json`.
- Comparison: roncero/k vs F3 hedge/k (same seed; thesis rules, 9 x 300M, no GAE truncation fix). Rules, capture-bonus scaling, schedule and the GAE fix all differ together; F9 (below) shows that the schedule and GAE fix alone already change the result a lot.

| final pursuer, J at 0.10 m (0.15 m) | roncero (mean, n=2) | hedge (mean, n=2) |
|---|---|---|
| held-out RL (v10) | 0.945 (0.996) | 0.837 (0.975) |
| held-out worst cluster | 0.905 (0.985) | 0.754 (0.898) |
| F3 campaigns' evaders (stage 1 excl.) | 0.882 (0.971) | 0.889 (0.965) |
| F8 campaigns' evaders (roncero: the other campaign's; stage 1 excl.) | 0.906 (0.969) | 0.850 (0.969) |
| own campaign's evaders (roncero: 12, hedge: 3) | 0.928 (0.955) | 0.959 (0.994) |
| thesis train pool | 0.890 (0.969) | 0.617 (0.785) |
| held-out scripted | 0.987 (0.998) | 0.831 (0.921) |
| pursuer crash vs held-out scripted | 0.015 (0.003) | 0.173 (0.081) |
| X3 exploiters | 0.999 (1.000) | 0.964 (0.990) |
| exploitability vs thesis-rules exploiter | 0.572 (0.013) | 0.980 (0.814) |
| exploitability vs Roncero-rules exploiter | 0.634 (0.198) | 0.878 (0.754) |

How the exploiters win (fractions of episodes at 0.10 m; the thesis-rules exploiter of hedge s0 / s1 is F3c's; leaving the arena is non-terminal under the thesis rules and ends the episode under Roncero's):

| pursuer | exploiter | capture | pursuer crash | pursuer leaves arena | timeout | evader crash / leaves |
|---|---|---:|---:|---:|---:|---:|
| roncero (mean, n=2) | thesis rules | 0.373 | **0.020** | 0.033 | 0.553 | 0.056 |
| roncero (mean, n=2) | Roncero rules | 0.055 | 0.004 | 0.192 | 0.450 | 0.313 |
| hedge (mean, n=2) | thesis rules (F3c) | - | **0.982** | - | - | - |
| hedge (mean, n=2) | Roncero rules | 0.034 | 0.065 | **0.817** | 0.003 | 0.088 |

In-campaign pursuer crash caused by each evader stage in the stage >= 2 pursuers (its own training opponents, under Roncero's rules, 0.10 m): evader stages 3 / 5 / 7: **0.00 / 0.00 / 0.00** on both seeds (F3 hedge under the thesis rules: 0.97 / 0.98 / 0.98 and 0.95 / 0.98 / 0.97). Later evader stages 9-25: per-stage means 0.00-0.05 on both seeds (at most 0.18 against one pursuer in s0, 0.26 in s1).

Findings:
- **Under Roncero's rules the floor-lure exploit disappears** (as in the first run): no evader stage learns to lure, and the final pursuers are not lured **even by an exploiter trained under the thesis rules, where luring pays** (pursuer crash 0.010 / 0.030; F3 hedge pursuers 0.975 / 0.988).
- **The final F8 pursuer is better than F3 Hedge's on every opponent group except its own campaign**: held-out RL +0.157 / +0.060, worst cluster +0.225 / +0.078, train pool +0.283 / +0.262, held-out scripted +0.175 / +0.136 with almost no crashes, X3 exploiters +0.044 / +0.026; F3 campaigns' evaders level (+0.017 / -0.029); own campaign -0.041 / -0.022, but against its 12 own evaders (including stage 25, trained against it) vs Hedge's 3. The first run's "weaker against agile learned evaders" came from the stage-8 pursuer and does not hold for the final one.
- **It is much less exploitable, and what remains is near misses.** Thesis-rules exploiter: -0.342 / -0.472 vs Hedge, winning by timeout (0.622 / 0.484); at 0.15 m exploitability is **0.000 / 0.026** (lower bounds). Against seed 0 the Roncero-rules exploiter wins as much by crashing or leaving itself (0.456) as by timeout.
- **Roncero's rules would not have shown our pursuers' weakness as crashes**: his-rules exploiters beat the F3 hedge pursuers mainly by making them leave the arena (0.718 / 0.915), which the thesis rules never penalised, and rarely by crashing them (0.106 / 0.023).
- At 0.15 m the F8 pursuers are near perfect against every learned and scripted set (table above).
- **Predictions (pre-registered 11-09 12:21; unchanged by amendment 2):**
  - (1) In-campaign lure rate < 0.50 on both seeds: **held** (0.00).
  - (2) H-rules (crash vs the thesis-rules exploiter < 0.50) vs H-pursuer (>= 0.50): **H-rules held** (0.010 / 0.030). The predicted H-pursuer **did not hold**.
  - (3) Under Roncero's rules the F3 hedge pursuers' exploiter wins mostly by timeout, crash share of its wins < 0.5: the crash share **held** (0.13 / 0.02), "mostly by timeout" **did not hold** (it wins by the pursuer leaving the arena).
- **Consequence:** with Roncero's rules (plus the GAE truncation fix and 50M-frame stages) self-play produces a pursuer that is not lurable, beats Hedge's on held-out learned evaders, and is exploitable at 0.10 m only by near-miss timeouts. F9 shows that part of this comes from the GAE fix / schedule rather than from Roncero's rules.
- Limitations: 2 seeds, one exploiter per pursuer and rule set; F8 and F3 differ in rules, closing-speed factor, schedule (26 x 50M vs 9 x 300M) and the GAE truncation fix at once; the F3 pursuers' Roncero-rules evaluation uses rules they were not trained with (leaving the arena ends the game); own- and other-campaign evader sets differ in size between arms; in-campaign evals at the training radius only; our domain randomisation (mass, T/W, inertia, motor time constants; train and eval) and drone (T/W 1.44), not Roncero's.

<a id="f8-posthoc"></a>

### F8 post-hoc: transitivity and evader diversity (added 2026-11-10 17:05, re-run 2026-11-11 11:30 on the F8 re-run; not pre-registered, no new runs)

Question (user): under Roncero's rules, is there room for diversity-aware training (QD-DPP / PSD-PSRO style), which targets non-transitive games with several distinct strategies to cover? Same measures as the F3 post-hoc transitivity; in-campaign evals under each campaign's own rules at 0.10 m. [F8_roncero_sp/transitivity.md](F8_roncero_sp/transitivity.md) (matrices included), `transitivity.json`, `exps/f8_transitivity.py`. (The 11-10 version used the k_sm = 0 campaigns and stage-8 probes; archived with the stage-8 outputs.)

| | F8 (mean, n=2) | F3 hedge (mean, n=2) |
|---|---|---|
| within campaign, P2-24 x E1-25: R² (J) / reversals | 0.702 / 0.006 | - |
| within campaign, P2-8 x E1-7: R² (J) / reversals | 0.638 / 0.000 | 0.671 / 0.000 |
| new pursuer stage beats every older evader (J >= 0.5) | 11 / 12 | 4 / 4 |
| newest pursuer, min J vs older evaders | 0.915 | 0.905 |
| new evader stage beats every older pursuer (J < 0.5) | 11.5 / 12 | 3 / 3 |
| evader Vendi, shared 4-probe space, E1-7 (max 4) | 1.613 | 2.114 |
| evader Vendi, shared 4-probe space, E19-25 (max 4) | 2.381 | - |
| evader Vendi, own-campaign space, E1-7 vs P2-8 (max 4) | 2.409 | 2.393 |
| evader Vendi, own-campaign space, all 13 evaders vs P2-24 | 3.514 | - |
| - in that space, first 4 (E1-7) / last 4 (E19-25) | 1.861 / 1.718 | - |

Shared space = F3's Vendi construction (J and censored time vs each probe, behaviour mean / std; one RBF kernel over all 32 F3 + 26 F8 RL evaders) with the 4 probes that played both F3 and F8 evaders (F3 hedge s0 / s1 and F8 s0 / s1 final pursuers); not F3's frozen 8-probe space. Vendi grows with the number of evaders, so F8 is reported for 4-evader subsets as F3. In this space the other F3 samplers give uniform 1.97-2.16, QD-DPP 2.00-2.02, PFSP 2.62-2.80. Across campaigns, same 4 probes (thesis rules): F8 evaders stages 3-25 R² 0.619, reversals 0.050; F3 evaders 0.560 / 0.048; all 48 RL evaders 0.362 / 0.064 (0.15 m: reversals 0.000-0.002).

Findings:
- **The F8 game is as transitive as F3 Hedge's**: over the full 26-stage campaigns only 0.3-0.8 % of comparisons reverse; every new pursuer stage beats every older evader except one per campaign (s0: pursuer 18 vs evader 17, J 0.15; s1: pursuer 16 vs evader 15, 0.13).
- **Early F8 evaders are no more diverse than F3's; one seed's late evaders are**: the last four reach 1.99 (s0, hedge-like) and 2.77 (s1, close to PFSP's 2.62-2.80) in the shared space, but not in the own-campaign space. The 13 evaders of a campaign behave like 3.5 distinct ones.
- Across campaigns the few reversals (0.05 at 0.10 m) vanish at 0.15 m: they are near misses.
- Cross-generation win-rate matrices (Roncero Fig. 3 style, added 11-11; `scripts/selfplay/plot_winrate_matrix.py` on each campaign's db, win_rate = pursuer wins / decisive episodes, in-campaign evals under Roncero's rules, 0.10 m): [s0](F8_roncero_sp/winrate_matrix_s0.png), [s1](F8_roncero_sp/winrate_matrix_s100.png). Generation g = pursuer stage 2(g-1), evader stage 2g-1. Every pursuer generation >= 2 beats every older evader generation (win rate 0.88-1.00) except one cell per seed, its newest opponent (s0: generation 10 vs 9, 0.11; s1: 9 vs 8, 0.10), which the next pursuer generation fixes (0.93 / 0.99); each evader generation beats the pursuer it trained against (pursuer win rate 0.03-0.32) and almost all older ones (exceptions: s0 pursuer generation 2 vs evader generation 6, 0.52; s1 pursuer generation 7 vs evader generation 13, 0.53).
- Interpretation (not tested): removing the lure did not make the game cyclic, so diversity-aware training probably has little room under Roncero's rules either, as under the thesis rules (QD-DPP in F3, F6, F6b did not beat Hedge); seed 1's late spread against the probes is the only hint of more variety.
- Limitations: 2 seeds; in-campaign evals only at the training radius and only between stages of one campaign; the shared space has 4 probes; the Vendi descriptors include J, so part of the spread is strength, not style.

<a id="f8d"></a>

### F8d: stronger held-out test and F8 learning curve (pre-registered 2026-11-11 12:21; eval only, done 13:21; written up 13:25; 2 seeds, descriptive)

**Question (user):** v10 no longer separates the strong pursuers (F8 0.94-0.95, everyone >= 0.96 at 0.15 m). Is F8's final pursuer still better than Hedge's against stronger held-out learned evaders, and how early does it overtake?

**Setup:** pursuers = F8 stages 8 / 16 / 24 (250M / 450M / 650M pursuer frames) and the F3 hedge-both final pursuers (stage 8, 1.5B pursuer frames; not matched by stage count, since F8's final pursuer already has fewer frames). Clean evals under the thesis rules vs the test set (F8c / F3c evals reused for F8 stage 24 / hedge) and vs the **final evader of 20 campaigns**: a common "strong" set of 16 none of these pursuers trained with (F2-plain, F3 uniform-s1, qd_dpp x2, pfsp x2, F6 x2, F6b x2, F7 r15 / floor_r15, F9 x4) plus the F3 hedge and F8 finals (own campaign excluded). [F8d_heldout/summary.md](F8d_heldout/summary.md) (per-evader tables), `results.json`, `exps/f8d_heldout.py`.

| J at 0.10 m (0.15 m) | F8 P8 (mean, n=2) | F8 P16 (mean, n=2) | F8 P24 (mean, n=2) | hedge (mean, n=2) |
|---|---|---|---|---|
| held-out RL (v10) | 0.907 (0.985) | 0.964 (0.997) | 0.945 (0.996) | 0.837 (0.975) |
| held-out worst cluster | 0.850 (0.966) | 0.950 (0.996) | 0.905 (0.993) | 0.754 (0.898) |
| **strong finals, mean (16)** | 0.801 (0.918) | 0.863 (0.961) | **0.867 (0.957)** | **0.709 (0.903)** |
| strong finals, worst | 0.331 (0.538) | 0.641 (0.874) | 0.628 (0.859) | 0.386 (0.733) |
| strong finals, pursuer crash | 0.089 (0.027) | 0.143 (0.042) | 0.147 (0.046) | 0.316 (0.100) |
| F3 hedge finals | 0.923 (0.985) | 0.856 (0.949) | 0.869 (0.944) | 0.793 (0.944) |
| F8 finals (other seed for F8) | 0.372 (0.526) | 0.501 (0.606) | 0.864 (0.965) | 0.800 (0.952) |

Findings:
- **The strong set separates the pursuers where v10 does not**: mean J on it is 0.07-0.13 below v10 for every final pursuer, and the worst final evader (F7 floor_r15's, on both seeds) holds Hedge to 0.326 / 0.446.
- **F8's final pursuer beats Hedge's on the strong set: +0.189 / +0.126** (at 0.15 m +0.080 / +0.028), with a much higher worst case and about half the crash rate. The gain is largest against evaders that lure or press hard: the PFSP finals (0.83-0.94 vs 0.38-0.60), F6's (0.93-0.97 vs 0.53-0.75) and F7's (0.80-0.90 vs 0.33-0.68). Against the F3 uniform / qd_dpp, F6b and F9 endings finals the two are level (0.84-0.99 both). The hardest final for F8 is F9 no_timeout's (0.65 / 0.60; Hedge 0.53 / 0.55).
- **F8 overtakes early**: already at stage 8 (250M pursuer frames, 1/6 of Hedge's) it is above Hedge's final pursuer on v10 and on the strong set, with one weak spot on s0 (F7 floor_r15's final 0.18). By stage 16 it is at its final level (v10 peaks at stage 16).
- **F8's own late evaders stay hard for earlier F8 pursuers** (stages 8 / 16 vs the other seed's final evader: 0.19-0.78) but not for its final pursuers, consistent with the staircase.
- **Predictions (pre-registered 12:21):**
  - (1) strong set harder than v10 for all four final pursuers: **held** (by 0.07-0.13).
  - (2) F8 final >= Hedge final + 0.05 on the strong set, both seeds: **held** (+0.189 / +0.126; at 0.15 m only s0 clears 0.05, +0.080 / +0.028).
  - (3) F8 rises from stage 8 to 24 on held-out RL and the strong set, both seeds: **held** (not monotone: held-out RL peaks at stage 16); F8 stage 8 below Hedge's final on held-out RL, both seeds: **did not hold** (0.889 / 0.925 vs 0.791 / 0.882).
- Limitations: 2 seeds; one final evader per campaign; the strong set is 16 evaders from our own campaigns (all with thesis or near-thesis rules), not an external lineage; F8 vs F3 still differ in rules, schedule and the GAE fix (F9, F10); eval at the training radius only for the 0.10 m column.

<a id="f9"></a>

## F9_ablation_sp / F9c (one Roncero component at a time on the thesis rules; campaigns done 2026-11-10 19:31 (control, no_timeout) and 2026-11-11 09:28 (beta, endings); F9c done 10:58; written up 2026-11-11 11:30; 1 seed, descriptive)

**Question:** which part of Roncero et al.'s rules removes the floor-lure exploit that F8 removed?

**Setup** (pre-registered 11-10 15:19, before any F9 run; user request after F8):
- Four campaigns `thesis-F9-{control,no_timeout,beta,endings}-s0`, seed 0, our drone / observations / arena, 0.10 m radius, Hedge on both roles, **13 stages x 50M**, all with the GAE truncation fix (`algo.gae_cut_at_truncation`).
- **control** = thesis rules. **no_timeout** = the timeout gives 0 to both roles (thesis: pursuer -100, evader +100). **beta** = the pursuer's +100 capture reward x Roncero's closing-speed factor exp(-3 max(0, v_close - 2 m/s)). **endings** = every terminal ending except capture (crash of either agent, evader leaving) becomes a truncation (value bootstrapped), rewards unchanged. Not tested: Roncero's weak distance shaping and reward magnitudes.
- F9c: each final pursuer (stage 12) evaluated clean under the thesis rules vs train pool, test set, the 8 F3 campaigns' and the F9 campaigns' evaders (stage 1 excluded), and **one fresh 100M-frame thesis-rules exploiter** (luring pays). Measures: (a) in-campaign lure rate (pursuer crash caused by evader stages 3-11 in the stage >= 2 pursuers; mean over stages of each stage's mean); (b) pursuer crash vs the exploiter. "Lure present" = >= 0.50.
- Deviations: F9c uses the stage-loader fix of 11-10 17:05 (made before F9c ran), so it tests stage 12 and all F9 evaders, as pre-registered; beta / endings ran after the F8 re-run (user), with unchanged code for these arms (the k_sm fix touches only Roncero mode). [F9_ablation_sp/summary.md](F9_ablation_sp/summary.md), `results.json`.

| final pursuer (stage 12), J at 0.10 m (0.15 m) | control | no_timeout | beta | endings | F8 roncero s0 | F3 hedge s0 |
|---|---|---|---|---|---|---|
| held-out RL (v10) | 0.893 (0.989) | 0.916 (0.995) | 0.941 (0.996) | 0.890 (0.992) | 0.948 (0.995) | 0.791 (0.960) |
| held-out worst cluster | 0.859 (0.973) | 0.884 (0.965) | 0.914 (0.992) | 0.849 (0.989) | 0.917 (0.993) | 0.692 (0.874) |
| F3 campaigns' evaders | 0.766 (0.948) | 0.845 (0.970) | 0.836 (0.965) | 0.702 (0.924) | 0.887 (0.975) | 0.871 (0.957) |
| other F9 campaigns' evaders | 0.866 (0.972) | 0.887 (0.980) | 0.879 (0.975) | 0.714 (0.901) | - | - |
| own campaign's evaders | 0.933 (0.995) | 0.872 (0.981) | 0.959 (0.997) | 0.993 (1.000) | 0.916 (0.939) | 0.957 (0.993) |
| thesis train pool | 0.688 (0.840) | 0.718 (0.847) | 0.859 (0.959) | 0.756 (0.928) | 0.877 (0.963) | 0.594 (0.759) |
| held-out scripted | 0.918 (0.978) | 0.917 (0.978) | 0.969 (0.995) | 0.976 (0.995) | 0.983 (0.997) | 0.808 (0.905) |
| pursuer crash vs held-out scripted | 0.085 (0.023) | 0.085 (0.022) | 0.033 (0.005) | 0.025 (0.005) | 0.018 (0.003) | 0.197 (0.096) |
| X3 exploiters | 0.983 (0.998) | 0.983 (0.999) | 0.996 (1.000) | 0.999 (1.000) | 0.999 (1.000) | 0.955 (0.987) |
| exploitability (thesis-rules exploiter) | 0.440 (0.095) | **0.950** (0.571) | 0.370 (0.085) | **0.823** (0.127) | 0.631 (0.000) | 0.974 (0.773) |

How the thesis-rules exploiter wins (fractions of episodes, 0.10 m; leaving the arena is non-terminal here):

| arm | capture | pursuer crash (b) | timeout | evader crash / leaves | pursuer leaves arena |
|---|---|---|---|---|---|
| control | 0.318 | 0.056 | 0.385 | 0.243 | 0.682 |
| no_timeout | 0.036 | **0.955** | 0.000 | 0.015 | 0.053 |
| beta | 0.401 | 0.395 | 0.000 | 0.237 | 0.051 |
| endings | 0.130 | **0.834** | 0.000 | 0.047 | 0.483 |

In-campaign lure rate (a) per evader stage (mean over the stage >= 2 pursuers):

| arm | E3 | E5 | E7 | E9 | E11 | (a) mean |
|---|---|---|---|---|---|---|
| control | 0.09 | 0.41 | 0.37 | 0.42 | 0.53 | 0.36 |
| no_timeout | 0.67 | 0.82 | 0.75 | 0.73 | 0.79 | **0.75** |
| beta | 0.03 | 0.04 | 0.20 | 0.28 | 0.33 | 0.18 |
| endings | 0.00 | 0.02 | 0.05 | 0.04 | 0.03 | 0.03 |
| F3 hedge s0 (9 x 300M, no GAE fix) | 0.97 | 0.98 | 0.98 | | | |

Findings:
- **The control arm is the main surprise: the thesis rules alone, with the GAE truncation fix and 13 x 50M stages, give a pursuer that is hardly lurable.** In-campaign lure 0.36 (rising from 0.09 to 0.53 over the stages; F3 hedge 0.97-0.98), and the thesis-rules exploiter makes the final pursuer crash in only 0.056 of episodes (F3 hedge 0.975). It wins by timeout, mostly near misses (exploitability 0.440 -> 0.095 at 0.15 m), and drags the pursuer out of the arena in 0.682 of episodes (allowed under the thesis rules). Control differs from F3 hedge in two ways at once, the GAE fix and the schedule (50M vs 300M frames per stage, 13 vs 9 stages), and F9 cannot say which matters.
- **no_timeout restores F3-level luring on both measures** (lure 0.67-0.82 at every evader stage, exploiter crash 0.955).
- **endings stops evaders from learning to lure but leaves the pursuer lurable**: lure 0.00-0.05 at every stage, yet the exploiter makes the pursuer crash in 0.834 of episodes (0.127 exploitability at 0.15 m, so the crashes are dives that pass within 0.15 m). It is also the weakest against other campaigns' evaders. As with F6's lure-free pursuers, a pursuer that never meets lurers in training does not learn to resist them.
- **beta lowers in-campaign luring (0.18) and is best on easy opponents** (train +0.171, held-out RL +0.049, fewer crashes vs scripted), but its exploiter crashes it more than control's does (0.395 vs 0.056); exploitability is similar because control's exploiter wins by timeout instead.
- At 0.15 m every arm except no_timeout is near perfect on held-out evaders (0.989-0.996), with exploitability 0.085-0.127.
- **Predictions (pre-registered 11-10 15:19):**
  - (1) control: (a) and (b) present: **did not hold** ((a) 0.36, (b) 0.056).
  - (2) endings: (a) absent, (b) present: **held** (0.03; 0.834).
  - (3) no_timeout: (a) present, (b) present (low confidence): **held** (0.75; 0.955).
  - (4) beta: (a) present, (b) absent: (a) **did not hold** (0.18), (b) **held** (0.395).
- **Use (as registered):** an arm with (b) absent was to identify a pursuer-side cause of F8's lure-resistance. Since the control already has (b) absent, F9 does not isolate one Roncero component: under the F8/F9 schedule with the GAE fix the thesis rules already give a lure-resistant pursuer; removing the timeout terms makes it lurable again; truncation endings remove the evader's incentive, so the pursuer never learns to resist; beta sits in between.
- **Consequence for F8:** the F8 - F3 contrast mixes Roncero's rules with the GAE fix and the shorter stages. F10 (the 13 x 50M arm without the fix, below) shows the schedule makes the pursuer lure-resistant and the fix mainly reduces evader luring.
- Limitations: 1 seed per arm; one exploiter each; 13 stages (F8: 26); in-campaign evals at the training radius only; the "other F9 campaigns' evaders" set excludes a different campaign for each arm.

<a id="f10"></a>

## F10_gae_sp / F10c (F9 control without the GAE truncation fix; campaign done 2026-11-11 14:36, F10c done 15:08; written up 2026-11-11 16:25; 1 seed, descriptive)

**Question:** F9's control pursuer (thesis rules, 13 x 50M, GAE fix) is hardly lurable while F3's hedge pursuer (thesis rules, 9 x 300M, no fix) is fully lurable. Is that the GAE truncation fix or the schedule?

**Setup** (pre-registered 11-11 11:45, before any F10 run; user chose this single cell): campaign `thesis-F10-nofix-s0` = F9 control with `algo.gae_cut_at_truncation` off (worker command line checked: `task_overrides=[]`); seed 0, Hedge both roles, 13 stages x 50M, thesis rules. F10c as F9c: final pursuer (stage 12) clean under the thesis rules vs train pool, test set, F3 campaigns' evaders, the F9 campaigns' + its own evaders, and a fresh 100M-frame thesis-rules exploiter (seed 850). [F10_gae_sp/summary.md](F10_gae_sp/summary.md), `results.json`, `exps/f10_gae_sp.py`. Decision on (b): H-fix = (b) >= 0.50, H-schedule = (b) < 0.50.

| final pursuer (stage 12), J at 0.10 m (0.15 m) | F10: no fix | F9 control: fix | no fix - fix | F3 hedge s0 (9 x 300M, no fix) |
|---|---|---|---|---|
| held-out RL (v10) | 0.933 (0.996) | 0.893 (0.989) | +0.040 (+0.007) | 0.791 (0.960) |
| held-out worst cluster | 0.890 (0.991) | 0.859 (0.973) | +0.031 (+0.018) | 0.692 (0.874) |
| F3 campaigns' evaders | 0.826 (0.957) | 0.766 (0.948) | +0.060 (+0.009) | 0.871 (0.957) |
| F9 campaigns' evaders (control: the other three) | 0.890 (0.982) | 0.866 (0.972) | +0.024 (+0.011) | - |
| own campaign's evaders | 0.813 (0.964) | 0.933 (0.995) | -0.120 (-0.031) | 0.957 (0.993) |
| thesis train pool | 0.838 (0.949) | 0.688 (0.840) | +0.150 (+0.109) | 0.594 (0.759) |
| held-out scripted | 0.968 (0.998) | 0.918 (0.978) | +0.049 (+0.020) | 0.808 (0.905) |
| pursuer crash vs held-out scripted | 0.033 (0.002) | 0.085 (0.023) | -0.052 | 0.197 (0.096) |
| X3 exploiters | 0.993 (1.000) | 0.983 (0.998) | +0.010 | 0.955 (0.987) |
| strong finals, mean (16; added 11-13) | **0.828** (0.947) | 0.656 (0.891) | +0.172 (+0.056) | 0.669 / 0.749 (F8d, s0 / s1) |
| strong finals, worst (16; added 11-13) | **0.658** (0.898) | 0.404 (0.710) | +0.254 (+0.188) | |
| F8 finals / F3 hedge finals (added 11-13) | 0.884 / 0.824 (0.982 / 0.925) | 0.792 / 0.521 (0.943 / 0.840) | | |
| exploitability (thesis-rules exploiter) | **0.172** (0.004) | 0.440 (0.095) | -0.268 | 0.974 (0.773) |
| (b) pursuer crash vs that exploiter | **0.031** (0.004) | 0.056 (0.008) | -0.025 | 0.975 (0.774) |
| exploiter wins by timeout | 0.143 (0.000) | 0.385 (0.086) | -0.243 | - |

(a) In-campaign lure rate per evader stage 3 / 5 / 7 / 9 / 11: no fix **0.75 / 0.85 / 0.88 / 0.80 / 0.75, mean 0.81**; F9 control 0.09 / 0.41 / 0.37 / 0.42 / 0.53, mean 0.36; F3 hedge s0 (stages 3 / 5 / 7) 0.97 / 0.98 / 0.98.

Findings:
- **The pursuer's lure-resistance comes from the schedule, not the GAE fix.** Without the fix the 13 x 50M pursuer is still not lurable by a fresh exploiter (F3 hedge 0.975) and is even less exploitable than with it; the exploiter mostly fails (capture 0.651).
- **The GAE fix changes the evaders instead**: without it, evaders learn to lure inside the campaign at F3-like rates (0.75-0.88 per stage). Under the thesis rules the only truncation is the timeout, the evader's win; the old GAE recursion leaked the next episode's advantages into the last steps of every timed-out episode, which plausibly blurs the credit for surviving and makes luring relatively more attractive (not tested).
- **So luring by in-campaign evaders does not make the pursuer lurable.** F10's pursuer met lurers at every stage and ended up lure-resistant; F3's, with the same rules and no fix but 300M-frame stages, stayed lurable. What differs is the schedule: 13 short stages (the pursuer re-trains every 50M frames against a pool that keeps adding lurers) versus 9 long ones (Hedge pursuer stages of 300M frames). Interpretation, not tested: with long stages each pursuer may over-fit to its training pool's current mix and each evader has 300M frames to find the dive-and-miss exploit; F7 and F6b showed that pool composition alone does not fix it.
- F10's pursuer is the least exploitable self-play pursuer under the thesis rules so far (next: F2c's acceleration-input pursuer, 0.327), but weaker against its own campaign's lurers.
- **Predictions (pre-registered 11:45):** (b) **H-schedule held** (0.031 < 0.50; predicted, low confidence). "(a) within +/- 0.15 of control's 0.36" **did not hold** (0.81).
- **Consequence:** F3-F7's ~0.97 exploitability is mainly a schedule effect (9 x 300M), not the GAE leak; the GAE leak raises in-campaign luring but not final-pursuer lurability. The thesis rules + a 13 x 50M schedule already give a pursuer about as robust as F8's (exploitability 0.172 vs F8 0.631 / 0.513 at 0.10 m; held-out RL 0.933 vs 0.948 / 0.941; 1 seed vs 2).
- Limitations: 1 seed; one exploiter; the schedule effect is inferred from F10 vs F3 hedge, which also differ in stage count (13 vs 9) and total frames (650M vs 1.5B pursuer frames), so "schedule" covers stage length, stage count and total budget together.

**Addendum 2026-11-13 (eval only): F10's final pursuer vs F8d's strong finals.** F10 was not in F8d's strong set. Its stage-12 pursuer was evaluated afterwards, clean under the thesis rules, against the same 20 final evaders as F11c / F13c (16 strong + F3 hedge + F8). The F13c metric definitions apply: strong = the 16 F8d `COMMON` campaigns, none of which is F10's own. Output: [F10_gae_sp/evals/thesis-F10-nofix-s0_final_finals.json](F10_gae_sp/evals/thesis-F10-nofix-s0_final_finals.json) (`evaluate(..., f8d._finals(), policy_ckpt=pursuer_stage12.pt)`). This eval is not part of `run_f10c`; F10's `results.json` / `summary.md` are unchanged.
- **Strong-finals mean 0.828 (0.947), worst 0.658 (0.898).** This is close to F8 (0.858 / 0.875) and F11 v2d s0 (0.845), and above v2d s100 (0.751), F3 hedge (0.669 / 0.749) and every F13 seed (0.656 / 0.583 / 0.563). F10's worst strong final is the highest worst case measured so far (F8 0.653 / 0.603, v2d 0.501 / 0.346, F13 0.404 / 0.376 / 0.275).
- Per evader at 0.10 m, the lowest J is against `thesis-F9-no_timeout-s0` s11 (0.658), `thesis-F2-plain` s7 (0.758) and `thesis-F3-uniform-s1` s7 (0.781). The highest is against `thesis-F9-endings-s0` s11 (0.944).
- Against its same-seed GAE-fix twin (F9 control = F13 s0), F10 is higher by +0.172 (mean) and +0.254 (worst). This is consistent with F10's lower exploitability (0.172 vs 0.440), but it is one seed per arm. F13 showed that seed 0 of the GAE-fix arm was its most robust seed (exploitability 0.440 vs 0.915 / 0.741), so F10's seed 0 may also be favourable. **More seeds are needed to show whether "no GAE fix + 13 x 50M" is robust in general.**

**Addendum 2026-11-13 11:37 (eval only): F10's final pursuer vs the F8 campaigns' evaders under the thesis and Roncero rules.** The stage-12 pursuer played all 26 F8 evaders (both seeds, every stage) twice:
- clean under the thesis rules, as F8c's `f8_evaders`;
- under Roncero's rules (`task.reward_mode=roncero`; leaving the arena ends the episode, applied by `rates_at(..., pursuer_oob_terminal=True)` as in F8c's Roncero exploiter).

The F8 pursuers' thesis-rules values are F8c's. Their Roncero-rules values are new eval-only references, one per pursuer, against the other campaign's evaders: [F8_roncero_sp/evals/](F8_roncero_sp/evals/)`thesis-F8b-roncero-s{0,100}_final_f8_evaders_roncero.json`. F10 files: [F10_gae_sp/evals/](F10_gae_sp/evals/)`thesis-F10-nofix-s0_final_f8_evaders{,_roncero}.json`. Stage-1 evaders are excluded, as in F8c.

| J at 0.10 m (0.15 m) | vs F8 s0's evaders (12) | vs F8 s100's evaders (12) | all 24, mean / worst |
|---|---|---|---|
| F10, thesis rules | 0.933 (0.992) | 0.920 (0.983) | 0.926 / 0.849 (0.987 / 0.941) |
| F8 (the other seed's pursuer), thesis rules (F8c) | 0.935 (0.987) | 0.877 (0.950) | |
| F3 hedge s0 / s1, thesis rules (F8c) | | | 0.826 / 0.874 (0.959 / 0.979) |
| **F10, Roncero's rules** | **0.724** (0.901) | **0.690** (0.857) | **0.707 / 0.389** (0.879 / 0.634) |
| F8 (the other seed's pursuer), Roncero's rules | 0.843 (0.958) | 0.824 (0.923) | |

- **Under the thesis rules, F10's pursuer is at least as good as F8's on F8's own evaders**: level with F8 s100 (0.933 vs 0.935) and above F8 s0 (0.920 vs 0.877). It is clearly above the F3 hedge pursuers (0.826 / 0.874).
- **Under Roncero's rules it is clearly worse than F8 (-0.12 / -0.13), because it leaves the arena.** F10's pursuer leaves the arena in 0.27 of episodes at 0.10 m (F8 pursuers 0.07 / 0.12; F3 hedge 0.25 / 0.21). The thesis rules never penalise leaving, and Roncero's end the episode, so these episodes become losses. Its crash rate stays low (0.03 under Roncero's rules; 0.08 under the thesis rules).
- Leaving grows against later F8 evaders: pursuer-oob is <= 0.18 against evader stages 3-11 and 0.24-0.61 against stages 13-25. Under Roncero's rules F10's J against the two stage-25 finals is 0.616 / 0.389 (thesis rules 0.875 / 0.872). Late F8 evaders seem to have learned to draw the pursuer out of the arena, which Roncero's rules reward and the thesis rules ignore (interpretation, not tested).
- At 0.15 m the Roncero-rules gap shrinks (F10 0.901 / 0.857 vs F8 0.958 / 0.923; oob 0.12), because captures come before the pursuer leaves.
- Limitations: F10 was not trained under Roncero's rules, so this is an out-of-rules test for it, and in-rules for F8 (F8d / F8c's F3-hedge Roncero exploiter has the same caveat). The F8 references are matched only per evader set (F8 cannot be scored on its own campaign's evaders here). Single F10 seed.

<a id="f10-seeds"></a>

### F10s / F10sc (three-seed expansion; completed 2026-11-13 16:53; descriptive)

The F10 seeds 100 and 200 amendment was paired with F13's seeds, using original thesis rules, GAE truncation fix off, Hedge on both roles, and 13 stages x 50M frames. F10 seed 0 reuses the original F10 campaign. The final pursuer is stage 12. Full per-seed measures, both radii, and registered predictions are in [F10_gae_sp/seeds_summary.md](F10_gae_sp/seeds_summary.md); machine-readable values are in `seeds_results.json`.

| J at 0.10 m | F10 s0 | F10 s100 | F10 s200 | F10 mean | F13 s0 | F13 s100 | F13 s200 | F13 mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Held-out RL | 0.933 | 0.916 | 0.925 | **0.924** | 0.893 | 0.894 | 0.826 | 0.871 |
| Strong-finals mean (16) | 0.828 | 0.605 | 0.699 | **0.711** | 0.656 | 0.583 | 0.563 | 0.601 |
| Strong-finals worst | 0.658 | 0.402 | 0.486 | **0.515** | 0.404 | 0.376 | 0.275 | 0.352 |
| Thesis-exploiter J | 0.828 | 0.192 | 0.403 | **0.475** | 0.560 | 0.085 | 0.259 | 0.301 |
| Thesis-exploiter exploitability (1-J) | 0.172 | 0.808 | 0.597 | **0.525** | 0.440 | 0.915 | 0.741 | 0.699 |
| Pursuer crash vs thesis exploiter | 0.031 | 0.825 | 0.572 | **0.476** | 0.056 | 0.925 | 0.751 | 0.577 |
| Cross-play | 0.860 | 0.777 | 0.881 | **0.839** | 0.817 | 0.703 | 0.650 | 0.723 |
| F8 evaders under Roncero rules J | 0.707 | 0.803 | 0.745 | **0.752** | - | - | - | - |
| Pursuer OOB vs F8 evaders, Roncero rules | 0.270 | 0.149 | 0.222 | **0.213** | - | - | - | - |

At 0.15 m (exact eval-only rescore), F10 mean held-out RL J is 0.995, strong-finals mean 0.922, thesis-exploiter exploitability 0.276, and cross-play 0.987. These are not policies trained for the larger capture radius. The registered held-out-RL threshold (>=0.90) and the prediction that F8 evaders score below F8 under Roncero rules held; the exploiter-crash (<0.50) and strong-finals (>=0.80) predictions did not. F10-F13 mean differences at 0.10 m were +0.054 held-out RL, +0.110 strong-finals, -0.173 exploitability (F10 lower), and +0.116 cross-play. The favorable seed-0 exploitability is not representative: seeds 100/200 had exploitability 0.808/0.597. Three seeds are descriptive; no seed-level confidence claim is made.

<a id="f11"></a>

## F11_v2_sp / F11c (thesis v2d rules; campaigns done 2026-11-12 20:06, F11c done 21:33; written up 2026-11-13 00:10; 2 seeds, descriptive)

**Question:** do revised thesis rules ('thesis v2') give self-play pursuers that are not lurable, generalise at least as well as F8 / F10 and are hard to exploit?

**Setup** (pre-registered 2026-11-11 17:06; amendments 1-4 in the plan; v2a, v2b and v2c stopped or failed their gates before any campaign result):
- **v2d rules** = the thesis rules with: every ending except capture (pursuer crash, evader crash, evader leaving) a truncation, rewards unchanged; **no evader timeout bonus** (the pursuer keeps -100 at timeout); plain-difference shaping approach 7 / precision 10; smoothness 0.5, command rate 0.2; no closing-speed factor; the pursuer may leave the arena freely; GAE truncation fix.
- Campaigns `thesis-F11v2d-s{0,100}`: Hedge both roles, 26 stages x 50M, our drone / arena / 0.10 m radius. Gate (stage-0 pursuer capture vs the 4 scripted training evaders >= 0.80): 0.876. Pilot `thesis-F11v2d-pilot` (13 x 50M): J vs scripted 0.989, settings kept ([F11_v2_sp/pilot_decision_v2d.json](F11_v2_sp/pilot_decision_v2d.json)).
- F11c: final pursuers (stage 24) evaluated clean under the thesis rules vs train pool, test set, F3 campaigns' evaders, F8d's 16 strong finals, the F3 hedge / F8 finals, both F11 campaigns' evaders, and two fresh 100M-frame exploiters each: one under the **v2d rules** (seeds 860 / 861) and one under the **thesis rules** without the GAE fix (870 / 871; same recipe as F3c / F9c / F10c, luring pays). [F11_v2_sp/summary.md](F11_v2_sp/summary.md), `results.json`, `exps/f11_v2_sp.py`.
- References (not paired): F8 (Roncero's rules, 26 x 50M, 2 seeds) and F10 (thesis rules, 13 x 50M, no GAE fix, 1 seed); their exploiters use the same thesis-rules recipe.

| final pursuer, J at 0.10 m (0.15 m) | v2d (mean, n=2) | F8 (mean, n=2) | F10 |
|---|---|---|---|
| held-out RL (v10) | 0.872 (0.984) | 0.945 | 0.933 |
| held-out worst cluster | 0.835 (0.979) | 0.905 | 0.890 |
| **strong finals, mean (16)** | 0.798 (0.935) | 0.867 | 0.828 (0.947; added 11-13) |
| strong finals, worst | 0.424 (0.781) | 0.628 | 0.658 (0.898; added 11-13) |
| F8 finals | 0.912 (0.985) | - | 0.884 (0.982) |
| F3 hedge finals | 0.812 (0.919) | 0.869 | 0.824 (0.925) |
| F3 campaigns' evaders | 0.869 (0.968) | 0.882 | 0.826 |
| other F11 campaign's evaders | 0.924 (0.993) | - | - |
| own campaign's evaders | 0.955 (0.992) | 0.928 | 0.813 |
| thesis train pool | 0.756 (0.871) | 0.890 | 0.838 |
| held-out scripted | 0.974 (0.996) | 0.987 | 0.968 |
| pursuer crash vs held-out scripted | 0.028 (0.005) | 0.015 | 0.033 |
| X3 exploiters | 0.999 (1.000) | 0.999 | 0.993 |
| exploitability, v2d-rules exploiter | 0.321 (0.135) | - | - |
| ... pursuer crash / timeout | 0.022 / 0.300 | - | - |
| **exploitability, thesis-rules exploiter** | 0.459 (0.120) | 0.572 | 0.172 |
| ... **pursuer crash** / timeout | **0.473** / 0.016 | 0.020 (crash) | 0.031 (crash) |

(Outcome fractions come from separate per-episode flags and can overlap, so a crash fraction can exceed 1 - J.)

(a) In-campaign lure rate (pursuer crash caused by each evader stage in the stage >= 2 pursuers), evader stages 3 / 5 / 7 / 9 / 11: s0 0.00 / 0.00 / 0.01 / 0.10 / 0.04, **mean 0.03**; s100 0.00 / 0.00 / 0.01 / 0.32 / 0.41, **mean 0.15**. Later stages 13-25: s0 0.04-0.10; s100 0.20-0.50, mostly against pursuer stages 6 and 8 (crash 0.57-0.97), less against the latest pursuer (stage 24 vs evader stage 25: 0.21). References: F8 0.00, F9 control 0.36, F10 0.81.

Findings:
- **Under its own rules the v2d pursuer is not lured**: the v2d-rules exploiter crashes it in 0.016 / 0.028 of episodes and wins by timeout (0.486 / 0.113).
- **But it stays lurable when luring pays**: the thesis-rules exploiter crashes it in 0.309 / 0.636 of episodes (F8 0.010 / 0.030, F10 0.031). On this measure v2d is worse than both references, on both seeds.
- **It generalises less well than F8 and F10**: held-out RL 0.875 / 0.869 (F8 0.948 / 0.941, F10 0.933); strong finals level with F8 on s0 (0.845 vs 0.858) and 0.124 below on s100 (0.751 vs 0.875); train pool 0.833 / 0.678. At 0.15 m every learned evader set is >= 0.90 except the train pool of s100 (0.814).
- **The seeds differ**: s100's evaders learn to lure from stage 9 on, and its pursuer is weaker on the train pool and the strong finals and more lurable by the thesis-rules exploiter (0.636 vs 0.309), yet less exploitable under v2d rules (0.140 vs 0.501).
- Why v2d pursuers stay lurable while F10's (thesis rules with timeout terms, 13 x 50M) are not is not tested; F10 also differs in stage count (13 vs 26), the GAE fix and the evader's timeout bonus.
- **Predictions (pre-registered 11-11 17:06):**
  - (1) lure rate (a) < 0.10 on both seeds: **did not hold** (0.03 / 0.15).
  - (2) pursuer crash vs the thesis-rules exploiter < 0.10: **did not hold** (0.309 / 0.636).
  - (3) exploitability vs the thesis-rules exploiter <= 0.172: **did not hold** (0.293 / 0.624).
  - (4) held-out RL >= 0.93: **did not hold** (0.875 / 0.869).
  - (5) strong-finals mean >= F8's - 0.05 (0.808 / 0.825): **held on s0** (0.845), **not on s100** (0.751).
- **Consequence:** v2d does not improve on F10's thesis rules + 13 x 50M schedule or on F8's Roncero rules on any pre-registered measure. F12 (learned acceleration input) runs on v2d as pre-registered, so its comparison is with F11, not with F8 / F10.
- Limitations: 2 seeds; one exploiter per rule set and pursuer; F8 and F10 differ from F11 in more than the rules (F10 1 seed).

<a id="f13"></a>

## F13_thesis_short_sp / F13c (original thesis rules, GAE fix; campaigns done 2026-11-13 05:24, F13c done 07:43; 3 seeds, descriptive)

**Question:** does the original thesis rule set with the 13 x 50M schedule remain a reasonable control on additional seeds, and does F11 v2d beat it under the registered rule?

**Setup:** F13 used the original thesis rules, GAE truncation fix, Hedge on both roles, and 13 stages x 50M frames. Seed 0 reuses `thesis-F9-control-s0`; new campaigns were seeds 100 and 200. F13c evaluated the final pursuers under the thesis rules at 0.10 m (primary) and exact-rescored at 0.15 m. Full per-seed and stage results: [F13_thesis_short_sp/summary.md](F13_thesis_short_sp/summary.md), `results.json`; experiment: `exps/f13_thesis_short_sp.py`.

**Registered decision** (means; F13 3 seeds vs F11 v2d 2 seeds):

| measure | F13 mean (n=3) | F11 v2d mean (n=2) | v2d better? |
|---|---|---|---|
| held-out RL (v10) | 0.871 | 0.872 | yes, narrowly |
| strong finals mean (16) | 0.601 | 0.798 | yes |
| exploitability vs thesis-rules exploiter (lower is better) | 0.699 | 0.459 | yes |
| cross-play vs the other rule set's campaign evaders | 0.723 | 0.913 | yes |

**Decision-rule outcome: v2d wins 4/4, so resume F12** on its pre-registered v2d setup. The held-out-RL means are effectively tied at the reported precision; the other three margins favor v2d. This is a decision under the pre-registered threshold, not inferential evidence: the comparison is descriptive, with three F13 seeds (one reused) and two F11 seeds.

F13's new seeds were variable: held-out RL was 0.894 / 0.826, and exploitability vs the thesis-rules exploiter was 0.915 / 0.741. Registered predictions: exploiter pursuer crash < 0.10 **did not hold** (0.925 / 0.751); held-out RL >= 0.90 **did not hold** (0.894 / 0.826); prediction that v2d would not beat F13 **did not hold** (4/4); in-campaign lure rate (a) within 0.10-0.60 **held** (0.14 / 0.15). F12 was still paused at the historical 11-13 09:23 check; it subsequently resumed through stage 12 for F14, and its separate 26-stage continuation clones are complete ([F14](#f14)).

- Reference outside the registered decision: F10 (same schedule, no GAE fix, 1 seed) reaches strong-finals mean 0.828, worst 0.658, and exploitability 0.172 ([F10 addendum](#f10)).
- Limitations: descriptive 3-vs-2-seed comparison; seed 0 is reused rather than rerun; the first decision measure is nearly tied and the equal-weight count rule does not account for uncertainty. The F11 stage-12 control is reported in the linked summary but excluded from the registered decision.

<a id="f14"></a>

## F14_generalization_sp (complete 2026-11-16; exploratory, 3 seeds per family)

### Stage A: rule-selection baseline (completed 2026-11-14 02:58)

F14 is an exploratory follow-up registered after inspecting F8/F10/F11/F13. Stage A compared the stage-12 pursuers of F10 and F11 v2d (13 stages) with the stage-24 F8 pursuers (26 stages). Evaluations use common thesis episode endings: pursuer out-of-bounds is not terminal and is not an evader win; pursuer-OOB rates are reported separately. G1 is the equal-weight mean of strong-set J and campaign-balanced cross-campaign J. G2 is same-rules exploiter J minus mean F8 same-rules exploiter J; positive is better than F8. Full per-seed results at both radii are in [F14_generalization_sp/baseline_summary.md](F14_generalization_sp/baseline_summary.md) and [baseline_results.json](F14_generalization_sp/baseline_results.json).

| Family (seed) | Strong J | Cross J | G1 | Own-rules J | Own exploitability | Pursuer OOB vs own exploiter |
|---|---:|---:|---:|---:|---:|---:|
| F8 s0 | 0.858 | 0.882 | 0.870 | 0.662 | 0.338 | 0.283 |
| F8 s100 | 0.876 | 0.936 | 0.906 | 0.294 | 0.706 | 0.092 |
| F8 s200 | 0.786 | 0.956 | 0.871 | 0.925 | 0.075 | 0.914 |
| F8 mean | 0.840 | 0.925 | 0.882 | 0.627 | 0.373 | 0.430 |
| F10 s0 | 0.831 | 0.888 | 0.860 | 0.828 | 0.172 | 0.087 |
| F10 s100 | 0.608 | 0.806 | 0.707 | 0.192 | 0.808 | 0.144 |
| F10 s200 | 0.701 | 0.870 | 0.785 | 0.403 | 0.597 | 0.645 |
| F10 mean | 0.713 | 0.855 | 0.784 | 0.475 | 0.525 | 0.292 |
| F11 v2d s0 | 0.873 | 0.934 | 0.903 | 0.725 | 0.275 | 0.445 |
| F11 v2d s100 | 0.679 | 0.815 | 0.747 | 0.984 | 0.016 | 0.023 |
| F11 v2d s200 | 0.904 | 0.884 | 0.894 | 0.918 | 0.082 | 0.066 |
| F11 v2d mean | 0.819 | 0.877 | 0.848 | 0.876 | 0.124 | 0.178 |

| Candidate vs F8 (0.10 m) | G1 strong-component gap | G1 cross-campaign gap | G1 gap | G2 own-rules J gap | G1 + G2 |
|---|---:|---:|---:|---:|---:|
| F10 | -0.126 | -0.070 | -0.098 | -0.152 | -0.250 |
| F11 v2d | -0.021 | -0.048 | -0.034 | +0.249 | +0.215 |

The registered sum selects **v2d** for Stage C. It has a positive same-rules-exploiter gap but a slightly negative generalization gap; neither F10 nor F11 v2d exceeds F8 on G1. Seed variability is substantial: F8's same-rules exploiter J ranges 0.294-0.925, and the F8 s200 pursuer-OOB rate is 0.914. This high OOB rate is reported as an outcome, not scored as an evader win. At 0.15 m, mean G1 is 0.965 (F8), 0.947 (F10), and 0.955 (F11); mean own-rules J is 0.879, 0.724, and 0.990. Rule selection remains based on the registered 0.10 m primary metric.

### Stage C: 13-stage estimator comparison

Stage A's F8 seed 200 and F11 seed 200 campaigns and baseline evaluations are complete. **Stage C is complete**; the per-seed analysis is in [stageC_summary.md](F14_generalization_sp/stageC_summary.md), with structured results in [stageC_results.json](F14_generalization_sp/stageC_results.json). At 0.10 m, the RLS arm's G1 and G2 gaps versus F8 are:

| Seed | Strong-set gap | Cross-campaign gap | G1 gap | G2 gap |
|---:|---:|---:|---:|---:|
| 0 | -0.193 | +0.034 | -0.080 | +0.371 |
| 100 | -0.233 | +0.040 | -0.096 | +0.371 |
| 200 | +0.033 | +0.021 | +0.027 | +0.350 |
| Mean | -0.131 | +0.032 | -0.050 | +0.364 |

The three Stage C arms have the following means, recomputed from the unrounded structured results:

| Arm (13 stages, 3 seeds) | Strong J | Cross J | G1 | Own-rules J | Own exploitability |
|---|---:|---:|---:|---:|---:|
| Plain v2d | 0.819 | 0.942 | 0.880 | 0.876 | 0.124 |
| Learned estimator + RLS | 0.709 | 0.957 | 0.833 | 0.991 | 0.009 |
| Learned estimator, no-RLS training | 0.646 | 0.846 | 0.746 | 0.535 | 0.465 |

RLS improves G1 over no-RLS training (+0.087), but not over plain v2d (-0.047); it improves own-rules exploiter J over plain by +0.115. Stage C's cross-campaign bank includes the estimator campaigns, so its plain cross J/G1 (0.942/0.880) must not be substituted into Stage A's earlier rule-selection table (0.877/0.848), which used the baseline campaign bank. The strong-set J and own-rules exploiter results are unchanged for the plain policies.

The mean RLS G1 advantage over the no-RLS arm is +0.087. At 0.15 m, mean RLS G1/G2 gaps are -0.023/+0.120. Because the primary mean G1 gap is non-positive, Stage E is triggered; both mean gaps are reported without combining them. Six stage-12 database clones were verified to resume at stage 13 as evader, with the original campaigns preserved. **All six Stage E RLS/no-RLS 26-stage continuations, Stage D adaptation evaluations, and Stage E adaptation evaluations have completed.** The Stage D switch smoke passed its output checks; Stage D and E adaptation results are in [adaptation_summary.md](F14_generalization_sp/adaptation_summary.md) and [stageE_adaptation_summary.md](F14_generalization_sp/stageE_adaptation_summary.md), respectively.

### Stage E: 26-stage continuation

| Arm | Seed | G1 gap vs F8 | G2 gap vs F8 | Own exploitability |
|---|---:|---:|---:|---:|
| RLS | 0 | -0.060 | +0.339 | 0.034 |
| RLS | 100 | -0.095 | +0.274 | 0.100 |
| RLS | 200 | +0.051 | +0.357 | 0.016 |
| No RLS | 0 | -0.226 | -0.440 | 0.813 |
| No RLS | 100 | -0.249 | +0.371 | 0.002 |
| No RLS | 200 | -0.047 | +0.369 | 0.004 |

At 0.10 m, the RLS mean G1/G2 gaps are **-0.035 / +0.323**; the mean strong-set and cross-campaign component gaps are **-0.103 / +0.034**. The RLS G1 advantage over no-RLS is +0.140. At 0.15 m, mean RLS G1/G2 gaps are -0.019/+0.107 (strong/cross components -0.053/+0.015). Compared with Stage C, the 26-stage RLS G1 gap improves slightly (-0.050 to -0.035) but remains negative; its G2 gap remains positive (+0.323). Seed differences are material: only seed 200 has a positive G1 gap, while all three RLS seeds have positive G2 gaps. Per-seed scores and frozen-at-evaluation results are in [stageE_summary.md](F14_generalization_sp/stageE_summary.md) and [stageE_results.json](F14_generalization_sp/stageE_results.json).

The stage-24 RLS mean strong J/cross J/G1 is 0.737/0.959/0.848, versus 0.567/0.849/0.708 for no-RLS training. Their mean own-rules exploiter J is 0.950/0.727, corresponding to exploitability 0.050/0.273 (F8 mean 0.373). The RLS arm's own-rules exploitability rises from 0.009 at 13 stages to 0.050 at 26, so the small G1 improvement is not accompanied by better G2. The two schedules use their respective cross-campaign banks and freshly trained exploiters; their differences describe the registered protocol, not a fixed-opponent learning curve.

### Within-episode adaptation: Stages D and E

The following are equal-seed-weighted means across seeds 0/100/200 and the six randomized switch conditions (both directions at 0.5, 1.0, and 1.5 s). Post-switch metrics are conditional on episodes still active at the switch; pursuer OOB is not an evader win. Individual switch-condition results and counts are in the linked summaries.

| Evaluation | Model | Post-switch J | Post-switch capture |
|---|---|---:|---:|
| Stage D (13-stage) | RLS | 0.844 | 0.669 |
| Stage D (13-stage) | RLS frozen at evaluation | 0.840 | 0.666 |
| Stage D (13-stage) | No-RLS training | 0.712 | 0.539 |
| Stage E (26-stage) | RLS | 0.874 | 0.710 |
| Stage E (26-stage) | RLS frozen at evaluation | 0.864 | 0.700 |
| Stage E (26-stage) | No-RLS training | 0.717 | 0.569 |

Means use the unrounded JSON records, not the three-decimal summary rows; the stage-24 no-RLS capture mean is 0.568509, rounded to 0.569. Mean post-switch time to capture (among captured survivors) is 1.935/1.983/2.006 s at 13 stages and 2.204/2.195/1.721 s at 26 stages for RLS/frozen-at-evaluation/no-RLS training, respectively. These means condition on different survivor and capture sets, so lower time alone is not evidence of better adaptation.

At stage 24, RLS exceeds the frozen-at-evaluation control by +0.009 on both J and capture, while exceeding the no-RLS-trained arm by +0.156 J and +0.141 capture. The live-update advantage over frozen RLS is small; the larger difference is between training with and without RLS. The direction of the registered RLS prediction is positive, but these are descriptive results from three training seeds, not evidence of a precise population effect.

**F14 outcome:** all registered execution stages and their analyses are complete. The 26-stage fallback improved the negative G1 gap only slightly and did not make it positive; G2 remained positive. Within-episode policy switching was evaluated for both schedules. Results do not support claiming that 26 stages solve held-out generalization, or that online RLS updates account for most of the adaptation gain. See [stageE_adaptation_results.json](F14_generalization_sp/stageE_adaptation_results.json) for structured stage-24 outcomes.

**Registered predictions:** (1) 13-stage RLS G1 > F8: **did not hold** (-0.050). (2) Same-rules G2 > 0: **held** (+0.364). (3) Live RLS improves post-switch J/capture over frozen-at-evaluation and no-RLS training: **directionally held in the means**, with a small live-update margin and no training-seed significance claim. (4) The triggered continuation improves the failed G1 gap: **held slightly** (+0.015), but did not make the joint G1/G2 goal hold.

<a id="f15-switch-baseline"></a>

## F15_switch_baseline (complete 2026-11-16; evaluation only, exploratory, 3 seeds)

F15 adds the missing stage-24 F8 pursuer to F14's learned F8/F10 evader switches. It compares F8, stage-24 RLS, that same RLS checkpoint frozen at evaluation, and the no-RLS-trained estimator arm. No policies were retrained or selected using these switch results. F8 uses its native observation and no estimator/RLS overrides. F8 and the v2d estimator arms differ in training reward/observation, so their contrast is between complete systems, not a causal estimate of RLS alone.

The evaluation used seeds 0/100/200, both switch directions, and randomized switch times 0.5/1.0/1.5 s. Of 48 unique arm/seed/condition cells, 36 Stage E estimator/control cells were reused after validating switch metadata and raw episode files; 12 new F8 cells were run. Each cell exceeded 2,048 episodes: F8 jobs had 17,289-36,061 episodes and reused F14 jobs 24,647-67,266. The F8 smoke produced 526 episodes and recorded the expected step-5 switch. The structured [results](F15_switch_baseline/results.json), [summary](F15_switch_baseline/summary.md), and [manifest](F15_switch_baseline/manifest.json) preserve per-cell counts and provenance.

### Switch and fixed-control results

Equal-seed-weighted means across six randomized-switch conditions per seed (two directions x three switch times). Post-switch metrics condition on episodes active at the scheduled switch. Full-episode J is the logical OR of capture, evader crash and evader OOB. Capture, crashes, OOB and timeout are reported separately; ending flags may overlap. Pursuer OOB is not an evader win.

| Arm | Post-switch J | Post-switch capture | Full J (0.10 m) | Full J (0.15 m) | Alive at switch | Capture time among captured (s) | Failure-penalized time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F8 | 0.822 | 0.592 | 0.822 | 0.953 | 0.330 | 4.434 | 14.612 |
| RLS | 0.874 | 0.710 | 0.876 | 0.980 | 0.309 | 2.210 | 10.031 |
| RLS frozen at evaluation | 0.864 | 0.700 | 0.867 | 0.979 | 0.309 | 2.206 | 10.270 |
| No-RLS training | 0.717 | 0.569 | 0.715 | 0.915 | 0.297 | 1.723 | 13.465 |

The 0.15 m result is an exact full-episode re-score only. A larger capture radius can change which episodes would have remained alive at a switch, so post-switch survivor-conditioned metrics are not reinterpreted at 0.15 m.

| Fixed-policy controls (mean, seed-balanced) | J (0.10 m) | J (0.15 m) | Capture (0.10 m) |
|---|---:|---:|---:|
| F8 | 0.809 | 0.950 | 0.573 |
| RLS | 0.875 | 0.979 | 0.726 |
| RLS frozen at evaluation | 0.863 | 0.976 | 0.714 |
| No-RLS training | 0.700 | 0.909 | 0.569 |

The fixed controls show that the RLS arm's advantage is not specific to a within-episode switch: against the same fixed-policy bank its mean J is +0.065 and capture +0.153 above F8. That remains a complete-system comparison, not an isolated adaptation effect.

### Seed contrasts and interpretation

RLS minus F8 on post-switch J is **+0.001 / -0.067 / +0.220** for seeds 0/100/200 (mean +0.052). On full-episode J the paired gaps are +0.001 / -0.063 / +0.223 (mean +0.054). Thus the mean J margin clears +0.05, but has mixed signs and fails the registered requirement of a positive contrast in all three pairs. RLS-minus-F8 capture is +0.087 / +0.035 / +0.231 (mean +0.118), positive for all three seeds. The large F8/RLS separation at seed 200 and reversal at seed 100 make the descriptive mean seed-sensitive.

Live RLS exceeds frozen-at-evaluation RLS by +0.009 post-switch J and +0.009 capture; each contrast is positive but below +0.05 in all three seeds. Relative to no-RLS training, RLS gains +0.156 post-switch J and +0.141 capture, with positive contrasts in all three seeds. The much larger RLS/no-RLS difference is a training-arm contrast; it does not show that live updates caused that gain.

Mean randomized-switch full-episode ending rates (capture / pursuer crash / evader crash / evader OOB / timeout / pursuer OOB) are: F8 0.591/0.164/0.067/0.165/0.022/0.166; RLS 0.724/0.131/0.047/0.107/0.001/0.161; frozen RLS 0.714/0.139/0.048/0.106/0.001/0.164; no-RLS training 0.582/0.296/0.047/0.086/<0.001/0.241. Pursuer OOB is kept separate and not counted as an evader win.

Capture time among successful survivors is selection-conditioned. The failure-penalized time assigns each surviving non-capture the remaining 30 s episode horizon; it is 14.612 s for F8 and 10.031 s for RLS. Neither post-switch nor time contrasts are matched-state counterfactuals: the pursuers encounter different states and different survivor sets. With three training seeds, these are descriptive outcomes; episode counts do not supply training-seed uncertainty or support population-level significance.

**F15 outcome:** the registered mean RLS-over-F8 post-switch J direction held, but the practical all-seed criterion did not; the RLS capture direction held on all three seeds. The live-versus-frozen direction held with a small margin. The experiment is complete; see the per-seed, per-direction and per-switch-time records in [F15 results](F15_switch_baseline/results.json).

<a id="f17-roncero-acc"></a>

## F17_roncero_acc (complete 2026-11-17; exploratory, 3 paired seeds)

F17 tests the learned acceleration estimator + RLS in the F8 Roncero-rule/Hedge training setup, changing the pursuer's estimator/RLS inputs while retaining F8's reward, schedule and sampler. Each new stage-24 pursuer is paired with the existing F8 checkpoint at the same seed. The estimator was reused from F5 thesis-rule data, so its training-data distribution differs from the Roncero-rule evaluation/training distribution.

All three 26-stage campaigns and the 2-stage smoke completed. The smoke trained both roles and the estimator-on pursuer produced 586 episodes. The final analysis used 21 generalization/exploiter evaluation files (261 opponent matchups; 687,125 matchup-episodes in aggregate, 368-57,865 per matchup) and 24 switch/fixed-control files (986,893 episodes total, 17,519-52,256 per file). Results are paired seed means with no inferential confidence intervals; three training seeds do not establish population-level significance.

### Generalization and own-rules exploitability

The primary 0.10 m contrasts are F17 minus same-seed F8. G1 averages the shared strong-16 set with the arm-specific, other-seed cross-campaign bank. G2 is neutralization J against a new Roncero-rule exploiter; lower J means worse exploiter resistance.

| Metric | Seed 0 | Seed 100 | Seed 200 | Mean | Registered descriptive decision |
|---|---:|---:|---:|---:|---|
| G1 (0.10 m) | -0.013 | -0.013 | +0.055 | +0.010 | Inconclusive |
| Own-Roncero-exploiter J (0.10 m) | -0.428 | -0.132 | -0.528 | -0.363 | Notable degradation |
| Strong-16 J (0.10 m) | -0.015 | +0.016 | +0.117 | +0.039 | Inconclusive |
| Cross-campaign J (0.10 m) | -0.011 | -0.041 | -0.007 | -0.020 | Inconclusive |
| Thesis-lure-exploiter J (0.10 m) | -0.319 | -0.105 | +0.568 | +0.048 | Inconclusive |
| G1 (0.15 m exact re-score) | +0.002 | -0.019 | +0.018 | +0.000 | Inconclusive |
| Own-Roncero-exploiter J (0.15 m exact re-score) | -0.475 | -0.539 | -0.452 | -0.489 | Notable degradation |

The all-seed negative own-exploiter-J contrasts mean F17 is more exploitable by this measured Roncero-rule exploiter than F8, by the registered descriptive threshold; they do not prove a population effect. The mean G1 is essentially unchanged: strong-set J is slightly higher on average, while cross-bank J is lower. The strong set is common, but the cross-campaign comparison is not bank-matched: F17 and F8 each face their own other-seed evaders, so that component cannot isolate a pursuer-only effect.

### Switch evaluation

F15's switch schedule, opponent identities and episode semantics were reused. Values are paired F17-minus-F8 contrasts at 0.10 m; post-switch J/capture condition on episodes alive at the scheduled switch.

| Metric | Seed 0 | Seed 100 | Seed 200 | Mean | Decision |
|---|---:|---:|---:|---:|---|
| Post-switch J | -0.056 | +0.037 | +0.173 | +0.051 | Inconclusive (mixed signs) |
| Post-switch capture | +0.051 | +0.016 | +0.227 | +0.098 | Notable improvement by the registered rule |
| Full-episode J | -0.053 | +0.036 | +0.178 | +0.053 | Inconclusive (mixed signs) |
| Fixed-control J | -0.015 | +0.032 | +0.180 | +0.066 | Inconclusive (mixed signs) |
| Live-minus-frozen post-switch J | -0.009 | +0.016 | +0.004 | +0.004 | Inconclusive |

Thus, switched capture improved on all three observed seed pairs, but post-switch and full-episode J remain seed-variable. The same checkpoint's live-versus-frozen margin is negligible. These are not matched-state counterfactuals; policies may reach different switch states and survivor sets.

**F17 outcome:** the low-confidence G1 prediction held (mean change +0.010); the predicted positive G2 did not hold and instead met the registered notable-degradation rule (-0.363). F17 provides no evidence that adding this estimator/RLS configuration to F8 improves generalization or own-rules exploitability; it descriptively worsened own-exploiter resistance, while switch capture improved. See the complete paired metrics in [F17 results](F17_roncero_acc/results.json) and [F17 summary](F17_roncero_acc/summary.md).


<a id="f18"></a>

## F18_trajectories (complete 2026-11-18; eval only + offline replay; exploratory, descriptive)

Recorded trajectories (512 of 4096 envs per job, F14 evaluation endings, 0.10 m, noise-free) of the stage-24 F14 Stage E RLS pursuers (live RLS) and the seed-0 F8 pursuer; existing checkpoints and exploiters only. Re-recording the two seed-0 lure jobs with per-episode outcomes reproduced the first recording exactly (episodes 75,487 / 8,813; J 0.0706 / 0.3687), and both equal F14's lure-exploiter J (0.071 / 0.369). The superseded first recordings were kept in `F18_superseded/` until 2026-12-01, when they were deleted in a repository clean-up. The estimator was replayed offline on the recorded z (live replay reproduces the pursuer's own estimate; frozen = theta held at theta_bar on the same trajectories).

| Seed | Opponent set | Error live (m/s) | Error frozen | Live vs frozen | Drift at 2 s (median) |
|---|---|---:|---:|---:|---:|
| 0 | Cross pool (v2d) | 0.223 | 0.239 | -6.7 % | 0.077 |
| 0 | Strong-16 | 0.260 | 0.272 | -4.2 % | 0.087 |
| 0 | F8 switch evader alone | 0.342 | 0.368 | -7.1 % | 0.133 |
| 0 | Earlier-rules switch evader alone | 0.254 | 0.267 | -4.7 % | 0.082 |
| 100 | Cross pool (v2d) | 0.216 | 0.231 | -6.8 % | 0.071 |
| 100 | Strong-16 | 0.246 | 0.258 | -4.5 % | 0.083 |
| 100 | F8 switch evader alone | 0.304 | 0.323 | -6.1 % | 0.099 |
| 100 | Earlier-rules switch evader alone | 0.254 | 0.260 | -2.2 % | 0.079 |
| 200 | Cross pool (v2d) | 0.188 | 0.206 | -8.7 % | 0.060 |
| 200 | Strong-16 | 0.194 | 0.205 | -5.3 % | 0.061 |
| 200 | F8 switch evader alone | 0.209 | 0.222 | -6.2 % | 0.073 |
| 200 | Earlier-rules switch evader alone | 0.177 | 0.189 | -6.4 % | 0.056 |

Drift = ||theta_t - theta_bar||_F / ||theta_bar||_F. Lure exploiters (seed 0): RLS episodes end in pursuer crash 0.943, capture 0.047, timeout 0.000; F8 episodes end in timeout 0.622, capture 0.304, pursuer crash 0.010.

**Predictions.** P1 (strong-16 error >= 1.2 x cross error on >= 2 of 3 seeds): **did not hold**; strong-16 is higher on every seed but by +16.6 / +13.9 / +3.2 %. The F8 (Roncero-rule) switch evader is the hardest to predict (+53 / +41 / +11 % vs cross). P2 (every error > offline test error 0.143): **held** (0.177-0.342). P3 (median drift at 2 s < 0.10 and live-vs-frozen error reduction < 10 % on every set): **held for the error** (2.2-8.7 %), **drift held in 11 of 12** (exception: seed 0 vs the F8 evader, 0.133). P4 (seed-0 RLS lured mostly into floor crashes, F8 mostly timeouts/near-misses): **held**. Thesis figures (trajectories) are drawn from `traj/` in the thesis repo. Descriptive; three seeds.


<a id="f19"></a>

## F19_plain26 (complete 2026-11-18; exploratory, 3 seeds; 0.10 m)

Plain (no-estimator) pursuers trained under the v2d rules for 26 stages: `thesis-F11v2d-s{0,100}` (existing) and `thesis-F19-v2d-plain-26-s200` (verified clone of `thesis-F14-v2d-short-s200`, continued from stage 13; clone check passed). Seeds 0 / 100 reuse F11c's stage-24 exploiters; seed 200's own / lure exploiters were trained here (seeds 862 / 872, 100M frames). F14 / F15 evaluation protocol; the cross pool is the F14 Stage E pool minus the evaluated campaign (133 evaders, as for RLS-26).

| Metric (stage 24) | Seed 0 | Seed 100 | Seed 200 | Mean |
|---|---:|---:|---:|---:|
| Strong-16 J | 0.843 | 0.748 | 0.895 | 0.829 |
| Cross J | 0.931 | 0.968 | 0.957 | 0.952 |
| G1 | 0.887 | 0.858 | 0.926 | 0.890 |
| Own-rules exploitability | 0.501 | 0.140 | 0.473 | 0.371 |
| Lure exploiter J / pursuer crash | 0.707 / 0.309 | 0.376 / 0.636 | 0.819 / 0.075 | 0.634 / 0.340 |
| Post-switch capture / J | 0.444 / 0.868 | 0.600 / 0.813 | 0.594 / 0.783 | 0.546 / 0.821 |
| Failure-penalized post-switch capture time (s) | 18.06 | 12.97 | 13.07 | 14.70 |
| Fixed-control capture | 0.425 | 0.614 | 0.567 | 0.535 |

| Paired contrast | Seed 0 | Seed 100 | Seed 200 | Mean | Decision |
|---|---:|---:|---:|---:|---|
| Own exploitability, plain-26 minus RLS-26 | +0.467 | +0.040 | +0.457 | +0.321 | Notable (RLS less exploitable) |
| Own exploitability, F8 minus plain-26 | -0.163 | +0.567 | -0.398 | +0.002 | Inconclusive |
| Post-switch capture, plain-26 minus RLS-26 | -0.247 | -0.071 | -0.173 | -0.163 | Notable (RLS better) |
| Post-switch J, plain-26 minus RLS-26 | -0.017 | -0.018 | -0.122 | -0.052 | Notable (RLS better) |
| Failure-penalized time (s), plain-26 minus RLS-26 | +8.26 | +2.45 | +3.30 | +4.67 | RLS faster on every seed |
| Fixed-control capture, plain-26 minus RLS-26 | -0.297 | -0.073 | -0.201 | -0.191 | Notable (RLS better) |
| Post-switch capture, plain-26 minus F8 | -0.160 | -0.035 | +0.059 | -0.046 | Inconclusive |
| Strong-16 J, plain-26 minus RLS-26 | +0.164 | +0.149 | -0.037 | +0.092 | Inconclusive |
| G1, plain-26 minus RLS-26 | +0.065 | +0.071 | -0.008 | +0.043 | Inconclusive |
| Lure J, plain-26 minus RLS-26 | +0.636 | +0.329 | +0.145 | +0.370 | Notable (plain less lurable) |
| Lure pursuer crash, plain-26 minus RLS-26 | -0.634 | -0.329 | -0.019 | -0.327 | Notable |
| G1, plain-26 minus F8 | +0.017 | -0.048 | +0.055 | +0.008 | Inconclusive |

**Predictions.** P1 (plain-26 strong-16 J above RLS-26 by >= 0.05 on all seeds): **did not hold** (seed 200 reverses; mean +0.092). P2 (plain-26 lured less than RLS-26 on every seed): **held**. P3 (estimator adds no clear exploit resistance at matched budget): **did not hold**; plain-26 is notably more exploitable than RLS-26 (+0.321) and no less exploitable than F8 (+0.002). P4 (plain-26 post-switch capture between F8 and RLS-26): **did not hold**; plain-26 (0.546) is below F8 (0.592) on average and notably below RLS-26 (0.710).

**Reading.** At matched 26-stage budgets, the v2d rules alone do not reduce own-rules exploitability relative to F8, and they do not improve capture against switching evaders; the RLS-trained estimator pursuer is notably better than the plain pursuer on both. The 13-stage plain pursuer's low exploitability (0.124) does not persist to stage 24 (0.371). The plain pursuer is notably less lurable than RLS-26. Generalization differences are inconclusive. Descriptive; three seeds.


<a id="f20"></a>

## F20_cross_attack (complete 2026-11-19; eval only; 3 seeds; 0.10 m)

The F14 single-rules (thesis-rule) exploiters swapped between F8 and RLS-26 within each seed (exact F14 checkpoints). Diagonal rows are the existing F14 evaluations.

| Seed | Pursuer vs attacker | J | Capture | Pursuer crash | Timeout |
|---|---|---:|---:|---:|---:|
| 0 | F8 vs own | 0.369 | 0.304 | 0.010 | 0.622 |
| 0 | F8 vs RLS's | 0.904 | 0.717 | 0.103 | 0.000 |
| 0 | RLS vs own | 0.071 | 0.047 | 0.943 | 0.000 |
| 0 | RLS vs F8's | 0.998 | 0.975 | 0.002 | 0.000 |
| 100 | F8 vs own | 0.487 | 0.441 | 0.030 | 0.484 |
| 100 | F8 vs RLS's | 0.847 | 0.370 | 0.209 | 0.000 |
| 100 | RLS vs own | 0.048 | 0.022 | 0.965 | 0.000 |
| 100 | RLS vs F8's | 0.961 | 0.934 | 0.040 | 0.000 |
| 200 | F8 vs own | 0.424 | 0.396 | 0.001 | 0.574 |
| 200 | F8 vs RLS's | 0.988 | 0.954 | 0.012 | 0.000 |
| 200 | RLS vs own | 0.674 | 0.545 | 0.094 | 0.235 |
| 200 | RLS vs F8's | 0.998 | 0.957 | 0.002 | 0.000 |

(F8 vs RLS's attacker, seed 100: evader crash 0.449, i.e. the diving attacker often crashes itself.)

**Predictions.** P1 (F8 crash < 0.10 vs RLS's attackers on every seed): **did not hold** (0.103 / 0.209 / 0.012), although F8 is lured far less than RLS by the same attackers (RLS 0.943 / 0.965 on seeds 0 / 100) and neutralizes them in 85-99 % of episodes. P2 (RLS J vs F8's attackers above F8's own J on every seed): **held** (0.998 / 0.961 / 0.998 vs 0.369 / 0.487 / 0.424). P3 (RLS crash < 0.10 vs F8's attackers): **held** (0.002 / 0.040 / 0.002).

**Reading.** Each single-rules attacker exploits a weakness specific to the pursuer it was trained against and fails against the other pursuer: F8's attackers (hovering just outside the capture radius until the timeout) are captured by RLS-26 in 93-98 % of episodes; RLS's attackers (diving lures) neutralize F8 rarely and crash F8 in only 1-21 % of episodes. F8 is therefore much harder to lure than RLS-26 even by an attacker that learned to lure, but not immune. Consistent with (not a test of) the closing-speed-discount hypothesis from the F18 seed-0 recordings.


<a id="f21"></a>

## F21_rls_ablation (complete 2026-11-22; exploratory, three training seeds)

**Question.** Does faster RLS updating improve response to 0.5-1.5 s switching evaders when the RLS setting is used in both sides of a complete, evolving self-play campaign? All four new arms trained both pursuer and evader populations; this was not pursuer training against a frozen evader bank.

**Design and reuse.** F11 v2d rules, Hedge on both roles, 26 stages x 50M frames, seeds 0/100/200, F5 learned `nf_dvel_H10` basis. Adapter settings were mirrored to frozen pursuer opponents during evader training. The five measured settings below include the F14 RLS baseline (reused) plus four new full campaigns; the F14 no-RLS-trained control was also reused. The F14 campaigns supply their matched baseline/control evaluations. The same 39-policy plain-26 cross bank, drawn from F19, was evaluated for every arm; each new RLS checkpoint was also evaluated against fresh own-rule and lure exploiters. Switching evaluations reused F15's protocol and were paired by seed, direction and randomized 0.5/1.0/1.5 s switch time. The primary switch endpoints below are at 0.10 m; generalization/exploiter endpoints are also re-scored at 0.15 m.

At 50 Hz, the nominal exponential memory scale `-dt/log(lambda)` is 20.0 s at lambda=0.999 and 0.99 s at lambda=0.98. This is not a measured settling time: delayed labels, initial covariance and its trace cap also govern updates. Delta=0.1 with cap ratio 10 raises both initial covariance and its absolute trace cap tenfold versus fast+cap.

| Arm | lambda / delta / cap ratio | G1 | Own-rule J | Lure J | Post-switch neutralization (J) | Post-switch capture | Live - frozen capture |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (F14 RLS) | 0.999 / 0.01 / 1 | 0.827 | 0.950 | 0.264 | 0.874 | 0.710 | +0.009 |
| Fast | 0.98 / 0.01 / 1 | 0.855 | 0.812 | 0.250 | 0.865 | 0.708 | -0.001 |
| Cap | 0.999 / 0.01 / 10 | 0.747 | 0.791 | 0.050 | 0.754 | 0.612 | +0.002 |
| Fast + cap | 0.98 / 0.01 / 10 | 0.808 | 0.997 | 0.075 | 0.822 | 0.671 | +0.002 |
| Fast + cap + gain | 0.98 / 0.1 / 10 | 0.817 | 0.732 | 0.045 | 0.775 | 0.594 | +0.010 |
| No-RLS-trained control (F14) | no estimator trained or updated | 0.644 | 0.727 | 0.076 | 0.717 | 0.569 | — |

Arm values are means over three seeds; switch neutralization/capture averages the six direction-by-switch-time cells. “No-RLS-trained” is a training control, distinct from freezing a trained RLS adapter at evaluation (the live-minus-frozen column). For exact per-seed G1, exploitability, failure modes, 0.15 m rescoring and diagnostics, see [`F21_rls_ablation/results.json`](./F21_rls_ablation/results.json) and [`summary.md`](./F21_rls_ablation/summary.md).

**0.15 m convention (eval-only re-score of the same episodes; switch endpoints are not re-scored).** Means over three seeds, from `results.json` (`r0.15`):

| Arm | G1 | Own-rule J | Lure J |
|---|---:|---:|---:|
| Baseline (F14 RLS) | 0.940 | 0.986 | 0.822 |
| Fast | 0.958 | 0.975 | 0.651 |
| Cap | 0.913 | 0.828 | 0.655 |
| Fast + cap | 0.934 | 1.000 | 0.700 |
| Fast + cap + gain | 0.934 | 0.908 | 0.651 |
| No-RLS-trained control (F14) | 0.882 | 0.995 | 0.675 |

At 0.15 m every arm's lure J rises sharply (baseline 0.264 -> 0.822): most lure-exploiter episodes end within 0.15 m but outside 0.10 m. All policies and exploiters were trained for 0.10 m, so these J values are upper bounds for a 0.15 m game.

**Registered paired switch-capture contrasts (F21 variant minus comparator).**

| Contrast | Seed 0 | Seed 100 | Seed 200 | Mean | Decision |
|---|---:|---:|---:|---:|---|
| Fast - baseline | +0.009 | +0.022 | -0.037 | -0.002 | Inconclusive |
| Cap - baseline | -0.194 | +0.026 | -0.125 | -0.098 | Inconclusive |
| Fast + cap - fast | -0.010 | -0.020 | -0.080 | -0.037 | Inconclusive |
| Fast + cap - cap | +0.193 | -0.023 | +0.007 | +0.059 | Inconclusive |
| Fast + cap + gain - fast + cap | -0.147 | -0.050 | -0.034 | -0.077 | Notable decrease |

The registered rule labels a difference notable only if the absolute mean is at least 0.05 and all three seed differences agree in sign; this is descriptive, not a significance test. The negative gain-arm contrast is consistent across seeds. In contrast, cap alone's -0.098 capture change has mixed signs and is inconclusive. The fast+cap arm versus baseline is -0.039 (-0.001 / +0.002 / -0.118), so it does not meet the predicted +0.05 improvement threshold.

**Readout diagnostics and predictions.** On F21's own recorded switching trajectories, median relative drift from the readout-at-switch after 0.5 s was 0.043 for baseline versus 0.077 for fast+cap; at 1.5 s it was 0.089 versus 0.189. Fast+cap drift exceeded baseline on each seed (P2 held). But this extra readout movement did not improve capture (P3 not held). Live-minus-frozen capture was +0.009 for baseline and +0.002 for fast+cap, with per-seed differences in the contrast +0.004 / -0.011 / -0.014; P4 did not hold. Fast alone did not improve capture by the registered threshold (P1 held as a null prediction). The cap-only arm's lure J contrast versus baseline was -0.214 (-0.046 / -0.020 / -0.578), meeting the descriptive rule for lower J, driven largely by seed 200; interpret cautiously.

**Reading / limitations.** Shortening lambda from 0.999 to 0.98 alone changed mean post-switch capture by only -0.002 and did not increase the live-update benefit. A looser cap and faster forgetting substantially increased readout drift, but not switch capture; increasing delta and its absolute cap further reduced capture versus fast+cap on all three seeds. More RLS movement is therefore not evidence of more useful adaptation. The own/lure attacker and G1 results vary materially by seed, all estimates use three training seeds, and the F14 baseline/frozen-trained arms are reused rather than rerun. No population-level significance or optimal-parameter claim is supported.

**Execution.** Four new arms x three seeds = 12 campaigns (15.6B frames), plus 24 fresh 100M-frame attackers (2.4B frames); F14 baseline and frozen-trained campaigns/evaluations were reused. All four two-role smoke campaigns and live/frozen smoke evaluations passed; all 18 arm-seed evaluation entries and the combined analysis completed on 2026-11-22. No runs were excluded. F16 is next; no automatic commit/push was performed.


<a id="f16"></a>

## F16_roncero_population (complete 2026-11-25; exploratory, three paired training seeds; after amendment 1)

**Question.** Under Roncero's reward and episode endings, does a different opponent-population method beat Roncero's Hedge sampler? Arms: **Hedge** (F8b's three campaigns, reused training, fresh common evaluation), **QD-DPP** (quality-diversity DPP sampler on both roles) and **PSRO** (general-sum Nash meta-strategy over both roles' discounted Roncero returns, best-response oracles). The two new arms start from clones of the same F8b stage-0 pursuer and stage-1 evader. All use 26 stages x 50M, seeds 0/100/200. PSD was dropped after its smoke, so its hypotheses are not tested ([plan](RESEARCH_PLAN.md#f16), amendment 1). The registered primary contrast is QD-DPP - Hedge on final-policy G1; PSRO - Hedge is reported descriptively.

**Execution.** Six new campaigns (7.2B new self-play frames) and 18 attackers (100M each, 1.8B): 9.0B new learning frames (registered ceiling 13.5B), plus payoff-evaluation and evaluation rollouts. The smoke gates passed 2026-11-23 11:43. The main campaigns ran 11:43 to 11-24 11:12 on two lanes (QD-DPP about 7.3 h and PSRO about 8.2 h per campaign). F16c (mixtures, attackers, common evaluations, analysis) ran 11-24 10:32 to 11-25 08:43. No run was excluded or restarted after results were seen.

**Evaluation.** Stage-24 pursuers, stochastic actor. G1 = 0.5 strong-16 J + 0.5 cross-campaign J; the cross bank holds the other two seeds' evaders from all three arms (stages 3-25, weighted arms -> campaigns -> stages), the same bank for every arm in a seed block. Attack bank per seed: six fresh Roncero-rule attackers, one trained against each arm's final pursuer and one against its frozen population mixture. "Own att." = J vs the attacker trained against that pursuer; "bank worst" = lowest J over the six. Coverage exploitability = 1 - max over mixtures of stored pursuers of the min J over the attack bank (restricted-bank proxy; lower is better). Primary convention: thesis endings (pursuer OOB nonterminal, not an evader win) at 0.10 m. Roncero endings and 0.15 m re-scores below. Per-seed tables for every convention: [summary.md](F16_roncero_population/summary.md); values: [results.json](F16_roncero_population/results.json).

**Primary convention (thesis endings, 0.10 m), per seed (0 / 100 / 200) and mean:**

| Arm | Final G1 | Strong-16 J | Cross J | v10 J | Own att. J | Bank-worst J | Mixture G1 | Mixture bank-worst J | Coverage exploitability |
|---|---|---|---|---|---|---|---|---|---|
| Hedge | 0.814 / 0.898 / 0.832 (**0.848**) | 0.799 / 0.852 / 0.747 (0.800) | 0.829 / 0.943 / 0.917 (0.896) | 0.907 | 0.581 | 0.507 | 0.697 | 0.461 | 0.290 / 0.471 / 0.173 |
| QD-DPP | 0.869 / 0.773 / 0.861 (**0.835**) | 0.857 / 0.691 / 0.819 (0.789) | 0.881 / 0.856 / 0.904 (0.880) | 0.885 | 0.323 | 0.257 | 0.680 | 0.226 | 0.758 / 0.561 / 0.473 |
| PSRO | 0.544 / 0.729 / 0.579 (**0.617**) | 0.332 / 0.576 / 0.331 (0.413) | 0.756 / 0.882 / 0.826 (0.822) | 0.527 | 0.384 | 0.287 | 0.531 | 0.092 | 0.333 / 0.349 / 0.569 |

(v10 to coverage columns except the last: three-seed means.)

**Paired contrasts (thesis endings, 0.10 m; notable = |mean| >= 0.05 with all three seeds the same sign):**

| Contrast | Metric | Seed 0 | Seed 100 | Seed 200 | Mean | Decision |
|---|---|---:|---:|---:|---:|---|
| QD-DPP - Hedge (**primary**) | Final G1 | +0.055 | -0.124 | +0.030 | -0.013 | Inconclusive |
| QD-DPP - Hedge | Strong-16 J | +0.058 | -0.161 | +0.072 | -0.011 | Inconclusive |
| QD-DPP - Hedge | Cross J | +0.052 | -0.087 | -0.013 | -0.016 | Inconclusive |
| QD-DPP - Hedge | Mixture G1 | +0.027 | -0.050 | -0.029 | -0.017 | Inconclusive |
| QD-DPP - Hedge | Final bank-worst J | -0.095 | -0.197 | -0.458 | -0.250 | Notable decrease |
| QD-DPP - Hedge | Mixture bank-worst J | -0.435 | -0.141 | -0.130 | -0.235 | Notable decrease |
| PSRO - Hedge | Final G1 | -0.271 | -0.168 | -0.253 | -0.231 | Notable decrease |
| PSRO - Hedge | Strong-16 J | -0.467 | -0.276 | -0.416 | -0.386 | Notable decrease |
| PSRO - Hedge | Cross J | -0.074 | -0.060 | -0.090 | -0.075 | Notable decrease |
| PSRO - Hedge | Mixture G1 | -0.454 | -0.006 | -0.041 | -0.167 | Notable decrease (mostly seed 0) |
| PSRO - Hedge | Final bank-worst J | +0.227 | -0.360 | -0.525 | -0.219 | Inconclusive |
| PSRO - Hedge | Mixture bank-worst J | -0.522 | -0.303 | -0.282 | -0.369 | Notable decrease |

Coverage exploitability minus Hedge (computed from the table above, not a registered contrast): QD-DPP +0.468 / +0.089 / +0.300 (mean +0.286, higher = worse on every seed); PSRO +0.043 / -0.122 / +0.396 (mixed).

**Other conventions (three-seed means; Hedge / QD-DPP / PSRO):**

| Convention | Final G1 | Strong-16 J | Cross J | Own att. J | Bank-worst J | Mixture bank-worst J |
|---|---|---|---|---|---|---|
| Thesis endings, 0.10 m (primary) | 0.848 / 0.835 / 0.617 | 0.800 / 0.789 / 0.413 | 0.896 / 0.880 / 0.822 | 0.581 / 0.323 / 0.384 | 0.507 / 0.257 / 0.287 | 0.461 / 0.226 / 0.092 |
| Roncero endings, 0.10 m | 0.795 / 0.801 / 0.522 | 0.752 / 0.772 / 0.363 | 0.838 / 0.831 / 0.680 | 0.243 / 0.272 / 0.205 | 0.208 / 0.210 / 0.180 | 0.295 / 0.157 / 0.078 |
| Thesis endings, 0.15 m | 0.947 / 0.937 / 0.814 | 0.926 / 0.913 / 0.685 | 0.968 / 0.960 / 0.943 | 0.837 / 0.400 / 0.643 | 0.649 / 0.314 / 0.420 | 0.555 / 0.321 / 0.167 |
| Roncero endings, 0.15 m | 0.925 / 0.916 / 0.753 | 0.903 / 0.895 / 0.652 | 0.946 / 0.936 / 0.854 | 0.492 / 0.355 / 0.509 | 0.300 / 0.275 / 0.288 | 0.416 / 0.251 / 0.143 |

What changes across conventions:
- **QD-DPP - Hedge final G1 stays inconclusive** everywhere: Roncero endings at 0.10 m +0.006, 0.15 m -0.010 (thesis) / -0.009 (Roncero).
- **QD-DPP's lower attack resistance is convention-dependent.** The mixture bank-worst decrease holds in all four conventions (-0.235 / -0.138 / -0.234 / -0.165, all seeds negative). The final-pursuer bank-worst decrease holds only under thesis endings (-0.250 at 0.10 m, -0.335 at 0.15 m) and is inconclusive under Roncero endings (+0.003 at 0.10 m, -0.024 at 0.15 m).
- **PSRO's deficit holds in all conventions:** final G1 -0.274 (Roncero endings, 0.10 m), -0.133 (thesis, 0.15 m) and -0.171 (Roncero, 0.15 m), all seeds negative. The cross component is inconclusive only at 0.15 m with thesis endings (-0.025).
- At 0.15 m J values are upper bounds (all policies and attackers were trained for 0.10 m).

**Deterministic-actor final pursuer vs strong-16 (secondary), 0.10 m (0.15 m):** Hedge 0.856 / 0.875 / 0.782 (0.956 / 0.957 / 0.934); QD-DPP 0.905 / 0.705 / 0.877 (0.968 / 0.893 / 0.952); PSRO 0.358 / 0.616 / 0.391 (0.647 / 0.874 / 0.659). The ranking matches the stochastic evaluation.

**Why PSRO is weak: its meta-game equilibrium is almost always pure.** On 34 of 36 generation solves (12 generations x 3 seeds) plus all three final solves, the verified maximum-entropy Nash of the two-role payoff bimatrix has support 1 x 1. The exceptions are seed 100, generations 5 and 10 (2 x 2). The pair also stops moving:
- Seed 0: from generation 5 on, the stage-2 pursuer vs the stage-9 evader.
- Seed 200: from generation 4 on, the stage-6 pursuer vs the stage-5 evader.
- Seed 100: the pair keeps changing; the final pair is stage 24 vs stage 23.

Each oracle therefore trains against a single frozen opponent, the same one for 8-9 generations on seeds 0 and 200. The final PSRO pursuer has seen essentially one evader for the second half of training. Against strong-16 it crashes in 0.66 / 0.43 / 0.65 of episodes and leaves the arena in 0.15 / 0.12 / 0.22 (Hedge 0.21 / 0.17 / 0.29 and 0.04 / 0.06 / 0.06). Its deployment "mixture" is the single equilibrium pursuer: stage 2 / 24 / 6. Hence seed 0's mixture G1 is 0.213, and seed 100's equals its final G1. This is a property of the general-sum game under shaped discounted returns plus the registered max-entropy selection, not a solver failure: every equilibrium was verified (regret <= 1e-6).

**Why QD-DPP stays close to Hedge: the intervention is small.** Its sampling distribution differs from Hedge's by a mean total-variation distance of 0.016 / 0.020 / 0.021 (pursuer) and 0.042 / 0.047 / 0.040 (evader). The registered weak-intervention flag (both roles < 0.02) is false only because the evader side exceeds 0.02. With a 2-4 % change in sampling mass, seed differences of -0.124 to +0.055 in G1 mostly reflect training variability rather than the sampler.

**Hypotheses (registered, low confidence; after amendment 1):**
- "QD-DPP stays close to Hedge because its floor limits distribution change": **held in direction**. Final G1 -0.013 (inconclusive), sampling TV 0.02-0.05. But its attack-bank worst case is notably lower: final -0.250 and mixture -0.235, thesis endings, 0.10 m, all seeds.
- "Neither candidate reliably exceeds Hedge by +0.05 final G1 across all three seeds": **held**. QD-DPP -0.013, mixed signs; PSRO -0.231, notably lower.
- PSD hypotheses and the PSD - PSRO attribution contrast: **not tested** (PSD dropped, amendment 1).

**Reading / limitations.**
- Under Roncero's rules, neither population method improves on Roncero's Hedge.
- QD-DPP matches Hedge on generalization (G1) but its pursuers and population mixtures are more exploitable by the common attack bank under thesis endings. This is consistent with F3's thesis-rule finding that QD-DPP is not better than Hedge.
- Full general-sum PSRO with max-entropy Nash selection is notably worse on every generalization measure. It degenerates into repeated best responses against one early opponent because the empirical game's equilibrium is pure.
- These are three training seeds and descriptive. The attack bank is a finite, 100M-frame, budget-limited probe, not an exact best response. Coverage exploitability is a restricted-bank proxy.
- PSRO's outcome is specific to this payoff definition (discounted shaped Roncero returns, 2048 episodes per cell) and selection rule. A zero-sum or win-rate payoff, or a different equilibrium selection, was not tested.

<a id="f23"></a>

## F23_v3_rls (evaluation jobs complete 2026-11-28 08:54 KST; preliminary selected metrics)

Three stage-24 F23 pursuers against the other two F23 campaigns' 13 evaders each. Cross-campaign metrics average policies within each campaign and then average the two campaigns equally. Fresh same-rule and thesis-rule lure evaders each trained for 100M frames against their target pursuer; all results below use v3 endings and a 0.10 m capture radius. J is the union of capture, evader crash and evader OOB, so overlapping outcome flags must not be summed. Exploitability here is the budget-limited proxy 1 - J.

| Metric | Seed 0 | Seed 100 | Seed 200 | Mean |
|---|---:|---:|---:|---:|
| Cross-campaign J | 0.8134 | 0.8404 | 0.7837 | 0.8125 |
| Cross-campaign capture | 0.7363 | 0.8040 | 0.7396 | 0.7600 |
| Own-rule attacker J | 0.9006 | 0.6461 | 0.9724 | 0.8397 |
| Own-rule attacker capture | 0.8551 | 0.5835 | 0.9683 | 0.8023 |
| Own-rule exploitability (1 - J) | 0.0994 | 0.3539 | 0.0276 | 0.1603 |
| Lure attacker J | 0.0401 | 0.6771 | 0.0654 | 0.2609 |
| Lure attacker capture | 0.0252 | 0.5644 | 0.0439 | 0.2112 |
| Lure exploitability (1 - J) | 0.9599 | 0.3229 | 0.9346 | 0.7391 |
| Lure: pursuer crash rate | 0.9616 | 0.0167 | 0.9418 | 0.6400 |

Own-rule attacker episodes: 70,874 / 18,619 / 73,764; lure episodes: 85,362 / 18,620 / 81,650. Cross-cell counts range from 6,233 to 23,709. Episode rates are descriptive, not independent training seeds; no seed-level CI is claimed. Historical F14 pursuers under common v3 evaluation have cross-campaign J 0.5234 / 0.7679 / 0.6021 (mean 0.6311), but training rules, arena, horizon and sampling differ; this contrast is non-causal.

**Deviation and remaining analysis.** F23 actually used uniform opponent sampling rather than the preregistered Hedge. The separate 0.15 m runs are new rollouts, not exact re-scores of the 0.10 m episodes, and are not included above. Switch-aligned analysis, reward/ending diagnostics and remaining registered statistical summaries have not yet been assessed; do not treat these selected metrics as a completed interpretation of all F23 predictions. Source: [results.json](F23_v3_rls/results.json).

**Added 2026-11-28 17:20 (with F24, same script [f24_summary.py](F24_v3_hedge/analysis/f24_summary.py)).** F23 prediction 3 (live - frozen post-switch capture positive, < +0.05): **held**, +0.010 / +0.001 / +0.001 (mean +0.004); post-switch capture with live RLS 0.450 / 0.368 / 0.646 (mean 0.488). F23 prediction 2 (timeouts outnumber pursuer-OOB endings among non-capture v3 evader episodes): **did not hold** against the cross-campaign bank, where it is reversed on all three seeds (timeout 0.022 / 0.014 / 0.016 vs pursuer OOB 0.132 / 0.075 / 0.179, campaign-balanced rates); own-rule attackers: timeout 0.000 / 0.317 / 0.000 vs pursuer OOB 0.099 / 0.034 / 0.018. Prediction 1 (vs historical F14) is not assessed here. Side-by-side numbers are in [F24](#f24).

<a id="f24"></a>

## F24_v3_hedge (campaigns done 2026-11-27 15:12 / 22:38 / 11-28 06:03; F24c done 11-28 15:23; written up 17:20 KST; exploratory, 3 seeds)

F23 restarted with two changes ([plan](RESEARCH_PLAN.md#f24)): Hedge opponent sampling on both roles, and a boundary-penalty margin of 0.3 m instead of 0.5 m (task `PursuitEvasionV3b`). Everything else is F23's: v3 endings, F5 learned acceleration estimator + live RLS, 26 x 50M frames, and the stage-24 pursuer evaluated. **Sampler check:** the stored per-stage training probabilities are non-uniform in 23 of 25 stages on every F24 seed (median max/min probability ratio 2.1-2.9). F23's are uniform in all 25 stages, which confirms F23's sampler deviation.

**Method.**
- Same as the [F23](#f23) preliminary section: J is the union of capture, evader crash and evader OOB.
- Strong-16 is the mean over F8d's 16 strong final evaders. Cross-campaign is the average within each of the other two F24 campaigns (13 evaders each), then the two campaigns weighted equally.
- Own-rule (V3b) and thesis-lure attackers are fresh 100M-frame evaders trained against each target pursuer.
- Switch: the F15 protocol (F8 <-> F10 evaders, both directions, switch at 0.5 / 1.0 / 1.5 s). Post-switch rates are averaged over the 6 cells, among episodes alive at the switch (108k-119k per seed). Fixed controls use the same two evaders without a switch.
- F24 and F23 share seed numbers only; there is no other pairing. The registered contrast rule for an F24-F23 statement: |mean| >= 0.05 and all three seeds share the sign. F24 differs from F23 in two factors, so no difference can be attributed to Hedge or to the margin alone.
- Script and output: [analysis/f24_summary.py](F24_v3_hedge/analysis/f24_summary.py), [f24_summary.json](F24_v3_hedge/analysis/f24_summary.json). Source data: [results.json](F24_v3_hedge/results.json) and `F24_v3_hedge/evals/`.

**Main results (0.10 m)**

| Metric | F24 s0 | F24 s100 | F24 s200 | F24 mean | F23 mean | F24 - F23 per seed (mean) |
|---|---:|---:|---:|---:|---:|---|
| Strong-16 J | 0.771 | 0.649 | 0.803 | 0.741 | 0.747 | +0.071 / -0.160 / +0.070 (-0.006) |
| Cross-campaign J | 0.899 | 0.560 | 0.912 | 0.790 | 0.813 | +0.085 / -0.280 / +0.128 (-0.022) |
| Cross-campaign capture | 0.849 | 0.519 | 0.861 | 0.743 | 0.760 | +0.113 / -0.285 / +0.121 (-0.017) |
| Own-rule attacker J | 0.976 | 0.996 | 0.394 | 0.789 | 0.840 | +0.076 / +0.350 / -0.579 (-0.051) |
| Thesis-lure attacker J | 0.871 | 0.044 | 0.434 | 0.450 | 0.261 | +0.831 / -0.633 / +0.369 (+0.189) |
| Switch: post-switch capture, live RLS | 0.412 | 0.301 | 0.561 | 0.425 | 0.488 | **-0.039 / -0.067 / -0.085 (-0.064)** |
| Switch: post-switch J, live RLS | 0.901 | 0.791 | 0.873 | 0.855 | 0.846 | +0.011 / -0.061 / +0.078 (+0.009) |
| Fixed-control J (F8, F10 evaders) | 0.911 | 0.814 | 0.892 | 0.872 | 0.864 | +0.009 / -0.060 / +0.075 (+0.008) |

**Endings (0.10 m; rates; attacker episode counts in brackets)**

| Rate | Own-rule attacker s0 / s100 / s200 | Lure attacker s0 / s100 / s200 | Cross-campaign s0 / s100 / s200 |
|---|---|---|---|
| episodes | 37,867 / 80,980 / 14,236 | 27,012 / 78,308 / 15,457 | 4,409-25,999 per evader |
| pursuer crash | 0.004 / 0.003 / 0.001 | 0.022 / **0.803** / 0.001 | 0.031 / 0.036 / 0.018 |
| pursuer OOB | 0.014 / 0.004 / 0.004 | 0.023 / 0.196 / 0.004 | 0.038 / **0.331** / 0.025 |
| timeout | 0.006 / 0.000 / **0.602** | 0.086 / 0.000 / **0.561** | 0.035 / 0.077 / 0.047 |
| evader crash | 0.005 / 0.034 / 0.000 | 0.056 / 0.016 / 0.001 | 0.018 / 0.009 / 0.012 |
| evader OOB | 0.031 / 0.038 / 0.068 | 0.236 / 0.001 / 0.063 | 0.033 / 0.033 / 0.040 |

Against strong-16 there are no timeouts, and the pursuer crash rate is 0.233 / 0.330 / 0.220 (F23 0.320 / 0.203 / 0.292). The outcome flags can overlap, so the rows must not be summed.

**0.15 m (secondary; separate rollouts at a 0.15 m evaluation radius, not re-scores of the 0.10 m episodes, as in F23)**

| Metric | F24 s0 / s100 / s200 | F24 mean | F23 mean |
|---|---|---:|---:|
| Strong-16 J | 0.922 / 0.879 / 0.945 | 0.915 | 0.929 |
| Cross-campaign J | 0.981 / 0.730 / 0.970 | 0.893 | 0.957 |
| Own-rule attacker J | 0.999 / 0.999 / 0.984 | 0.994 | 0.962 |
| Thesis-lure attacker J | 0.997 / 0.923 / 0.940 | 0.953 | 0.856 |
| Switch: post-switch capture, live RLS | 0.572 / 0.503 / 0.764 | 0.613 | 0.664 |
| Switch: live - frozen post-switch capture | +0.009 / +0.003 / +0.010 | +0.007 | +0.007 |

All pursuers and attackers were trained at 0.10 m, so the 0.15 m J is an upper bound for a 0.15 m game.

**Predictions** ([plan](RESEARCH_PLAN.md#f24)):
1. *Among non-capture F24 evader episodes, timeouts outnumber pursuer-OOB endings.* **Did not hold.**
   - It holds on only one seed in each test set. Cross-campaign timeout vs pursuer OOB: 0.035 vs 0.038, 0.077 vs 0.331, 0.047 vs 0.025. Own-rule attacker: 0.006 vs 0.014, 0.000 vs 0.004, 0.602 vs 0.004.
   - Under v3 a pursuer OOB gives the evader 0 and ends its survival reward. So these endings may be pursuer errors and not a learned evader strategy; the data cannot separate the two.
   - For context, F23's cross-campaign comparison is reversed on all three seeds: timeout 0.022 / 0.014 / 0.016 vs pursuer OOB 0.132 / 0.075 / 0.179.
2. *Live minus frozen-at-evaluation post-switch capture is positive but < +0.05.* **Held:** +0.008 / +0.003 / +0.004 (mean +0.005); +0.009 / +0.003 / +0.010 at 0.15 m. Updating RLS at test time still contributes almost nothing, as in F14, F15 and F21.

**F24 vs F23 (descriptive).** Only one contrast meets the registered rule: **post-switch capture is lower in F24** on all three seeds (live -0.064, frozen -0.065). Post-switch J is unchanged (+0.009), so F24 ends as many switch episodes but more of them by evader crash or OOB than by capture. At 0.15 m this capture contrast does not meet the rule (-0.054 / +0.002 / -0.101). Every other contrast changes sign across seeds.

**Interpretation.**
- Hedge plus the 0.3 m margin did not produce a uniformly better pursuer than F23. Within F24 the spread between seeds is larger than any F24-F23 difference: cross J 0.560-0.912, own-rule J 0.394-0.996, lure J 0.044-0.871.
- Each F24 seed has a different weakness:
  - **Seed 100** leaves the arena against other campaigns' evaders (pursuer OOB 0.331), and the lure attacker crashes it (0.803).
  - **Seed 200** is out-survived: its own-rule attacker reaches timeout in 0.602 of episodes, the lure attacker in 0.561.
  - **Seed 0** has J >= 0.771 on all four tests (strong, cross, own-rule, lure). No other F23 or F24 pursuer does this. The next best worst case is F23 s100 at 0.646, and the rest are 0.040-0.394.
- On the reference papers: this is not a test of Roncero's Hedge-over-uniform claim ([refs](#refs) row 1), because the margin changed too. That row is unchanged.

**Caveats.** Three training seeds; episode rates are descriptive and no CI is claimed. Attacker episode counts differ by seed because surviving attackers produce longer episodes. The thesis-lure attacker trains in the base `PursuitEvasion` task, whose ceiling has been 2.2 m since 2026-11-26 (disclosed at registration). The 0.15 m runs are separate rollouts, which departs from the standing re-score convention (inherited from F23's driver).

<a id="f26"></a>

## F26: measured V3 reward scales (completed 2026-11-30; short diagnostic, one seed)

**Setup.** Four alternating stages x 2M requested frames, 1,024 environments, seed 0, unchanged V3 weights and rules, plain observations, warm start and Hedge on both roles. Actual training transitions: 7,995,392 (1,998,848 per stage after rollout-batch rounding). Stages 0/1 bootstrap against scripted opponents; stages 2/3 train against frozen learned opponents. No V4 changes.

**Measurement.** Every training transition is recorded directly at reward computation, before reset. All component sums reconstruct the reward received by PPO within the checked floating-point tolerance. Raw/weighted extrema, percentiles, signs, means, mean absolute values, early/late windows and completed-episode component sums are in [components.csv](F26_reward_scales/components.csv) and [summary.json](F26_reward_scales/summary.json). The summary also includes all four deterministic in-campaign evaluations. Disabled components retain raw measurements. Thirty-four focused tests passed, including reward equality with instrumentation off/on for both roles.

**Last training stage per role (pursuer stage 2, evader stage 3).** Signed raw ranges below are observed extrema, not theoretical bounds. Mean absolute weighted reward includes zero-contribution steps.

| Component | Pursuer raw min / max | Evader raw min / max | Mean absolute weighted reward: pursuer / evader |
|---|---|---|---|
| Approach | -0.122293 / +0.082386 | 0 / 0 | 0.059638 / 0 |
| Precision | -0.054225 / +0.087636 | 0 / 0 | 0.001629 / 0 |
| Distance (disabled) | 0.085208 / 4.403680 | 0 / 0 | 0 / 0 |
| Survival | 0 / 0 | 1 / 1 | 0 / 0.100000 |
| Boundary proximity | -1 / 0 | -1 / 0 | 0.020632 / 0.037603 |
| Actual body rate (weight 0) | -31.037300 / -0.018764 | -101.695000 / -0.008051 | 0 / 0 |
| Action smoothness | -1.950910 / -0.045919 | -1.961870 / -0.040446 | 0.637976 / 0.615521 |
| Commanded rate | -1.696440 / -0.006665 | -1.700880 / -0.006019 | 0.185407 / 0.176039 |
| Outcome | -1 / +1 | -1 / 0 | 0.024564 / 0.050629 |

**Balance flags, not causal conclusions.**
- Smoothness plus commanded-rate cost contributes 88.55 % (pursuer) / 80.79 % (evader) of absolute weighted magnitudes; smoothness alone contributes 68.61 % / 62.82 %. Training rollouts include PPO exploration, so these are not measurements of deterministic policy-command jitter alone.
- Pursuer precision contributes 0.175 % of absolute magnitudes. Its raw p05/p95 is -0.000182 / +0.000296; pursuer separation p05/p95 is 0.871 / 2.714 m. The near-capture term is sparsely engaged, so small average magnitude does not by itself prove its weight is too small.
- Evader mean dense cost is 0.829163 versus +0.100000 survival (8.29x); mean dense reward is -0.729163 per step. Completed timeout episodes average -535.914 return (636 episodes), versus -214.765 for own-OOB episodes (832 episodes). Different durations/states and bootstrapped failure/timeout targets prevent interpreting this as a controlled policy-preference comparison.
- Actual body rate has zero direct reward contribution despite nonzero raw rates. The extreme -101.695 rad/s evader sample is an outlier: raw p05/p95 is -3.263 / -0.615 rad/s.

**Task performance context.** Pursuer-stage-2 training ended 26,414 of 26,913 completed episodes by opponent OOB, with only 12 captures. The final-pair deterministic evaluation (stage-3 evader versus stage-2 pursuer, 2,365 episodes) has capture 0.027484, pursuer OOB 0.642706, evader OOB 0.044397 and timeout 0.284989. Thus the pilot does not establish effective capture behavior or converged optimal strategies; weak opponents and early learning affect the sampled distributions. Full reward-weight ablations or matched longer runs are needed to establish over/underoptimization causally.

<a id="f28-f30-results"></a>

## F28_v5_survival and F30_v6_pilots (F28 done 2026-12-01 19:16, F30 done 2026-12-02 00:22; written up 2026-12-02 KST; one seed per arm, exploratory)

**Setup.** All arms use F27's setup: Hedge on both roles, F5 `nf_dvel_H10` estimator and live RLS on the pursuer, 50M frames per stage, seed 0, the first 12 stages (6 generations per role), 2.2 m ceiling, 15 s, 0.10 m capture. Each arm differs from its control in one rule:

- **F28 V5:** F27's V4 with evader survival 0.1 → 0.5. Control: F27 s0, stages 0-11.
- **F30 V6a:** V5 with no penalty (0 instead of −100) for a drone's own arena exit, both roles.
- **F30 V6b:** V5 with survival 1.0.

All measures come from the in-campaign deterministic evaluations: `F28_v5_survival/pilot.json`, `F30_v6_pilots/pilot.json` and `F30_v6_pilots/compare_f17.{json,png}`. Win rates use Roncero's definition: a pursuer win is a capture, an evader exit or an evader crash, counted over all episodes. Rows are pursuer generations, columns evader generations. The diagonal pairs evader generation k with the pursuer generation it trained against; generation 1's diagonal cell is empty.

**Registered measures (generations 4-6).**

| | F27 s0 (V4) | F28 V5 | F30 V6a | F30 V6b |
|---|---|---|---|---|
| Diagonal mean | 0.940 | 0.847 | 0.688 | **0.396** |
| Upper cells in evader generations 4-6 | 0.324 | 0.225 | 0.771 | 0.188 |
| Evader survival / cost / net per step | 0.100 / 0.397 / −0.297 | 0.500 / 0.404 / +0.096 | 0.500 / 0.370 / +0.130 | 1.000 / 0.416 / +0.584 |
| Diagonal timeout, gen 4 / 5 / 6 | 0 / 0 / 0 | 0.058 / 0.001 / 0.000 | 0 / 0 / 0 | 0.090 / 0.235 / 0.317 |
| Diagonal pursuer exit, gen 4 / 5 / 6 | 0.006 / 0.023 / 0.095 | 0.167 / 0.091 / 0.070 | 0.288 / 0.311 / 0.340 | 0.445 / 0.324 / 0.261 |

Diagonal win rate for generations 2-6:

| Arm | Gen 2-6 |
|---|---|
| F27 s0 | 0.22 / 0.23 / 0.98 / 0.96 / 0.87 |
| V5 | 0.22 / 0.24 / 0.76 / 0.87 / 0.91 |
| V6a | 0.83 / 0.65 / 0.68 / 0.70 / 0.68 |
| V6b | 0.17 / 0.11 / 0.42 / 0.38 / 0.39 |

**Predictions.**

F28:
1. Diagonal ≤ 0.50: **not held** (0.847).
2. Evader net reward per step positive: **held** (+0.096).
3. Diagonal timeouts above F27 s0 in each of generations 4-6: **held, marginally** (0.058 / 0.001 / 0.000 vs 0 / 0 / 0).

F30:
1. Diagonal ≤ 0.50: V6a **not held** (0.688); V6b **held** (0.396).
2. Diagonal below V5's 0.847: **held** for both arms.

**What the arms show.**

- **V5.** Making survival net-positive did not restore the triangle. Evaders of generations 2-3 survive (diagonal timeouts about 0.75), but from generation 4 on the pursuer catches its own evader 68-86 % of the time. Positive net reward per step is not sufficient.

- **V6a is degenerate. The game turns into "who leaves the arena first."**
  - In every cell of the 6 × 6 matrix, episodes end by an arena exit: evader exits 0.63-0.97, pursuer exits 0.03-0.36.
  - Captures are 0.002-0.003 on the diagonal (gen 2-6), and no diagonal episode times out.
  - Because Roncero's definition counts an evader exit as a pursuer win, the matrix is high and flat: diagonal 0.65-0.83, upper 0.80, lower 0.71. These "wins" contain no interception.
  - The pursuer's exit rate rises with its generation (0.03 → about 0.33), consistent with later pursuers learning to leave first.
  - Conclusion: removing the −100 exit penalty while keeping exits as truncations makes leaving a free way to end the episode. Under V5's other terms, both roles prefer it to playing.

- **V6b gives the most balanced self-play of the V-rules so far.**
  - The diagonal falls to about 0.4 from generation 4 on, and timeouts rise with generation (0.09 → 0.32).
  - Captures are 0.24-0.30 on the diagonal.
  - Every pursuer generation still beats all earlier evaders (lower triangle 0.985), so progress between generations is kept.
  - Cost: the pursuer exits the arena often on the diagonal (0.26-0.45, the largest single ending at generation 4). Part of the evader's diagonal success comes from the pursuer leaving, not from it being out-flown.

**Post-hoc comparison with Roncero's rules + estimator + RLS (F17), first 6 generations (user request 2026-12-02; not pre-registered).** Same win definition and 6 × 6 window, from `F30_v6_pilots/compare_f17.py`. F17 also differs in arena and horizon (3.0 m ceiling, 30 s), so the comparison is descriptive only. "Upper" and "lower" here are means over all cells above or below the diagonal, unlike the registered measure above.

| 6 × 6, gen 1-6 | Diag. gen 2-6 | Diag. gen 4-6 | Upper | Lower | Diag. 4-6 timeout | Diag. 4-6 capture | Diag. 4-6 pursuer exit | Diag. 4-6 evader exit |
|---|---|---|---|---|---|---|---|---|
| F17, 3 seeds | 0.19 | 0.23 | 0.10 | 0.98 | 0.60 | 0.09 | 0.12 | 0.13 |
| F17 s0 | 0.18 | 0.22 | 0.06 | 0.97 | 0.73 | 0.08 | 0.05 | 0.13 |
| F30 V6b s0 | 0.29 | 0.40 | 0.16 | 0.99 | 0.21 | 0.26 | 0.34 | 0.11 |
| F28 V5 s0 | 0.60 | 0.85 | 0.19 | 0.99 | 0.02 | 0.79 | 0.11 | 0.04 |

- V6b has the same triangle shape as F17: the lower triangle is about 0.98 and the upper about 0.1-0.2. Its diagonal is higher (0.40 vs 0.22-0.23 for generations 4-6) but much closer to F17 than V5 is (0.85).
- The way episodes end differs:
  - F17's evaders win mainly by surviving to the timeout (0.60-0.73, over a 30 s horizon), and captures are rare (0.08-0.09).
  - V6b episodes end more often in a capture (0.26) or a pursuer exit (0.34), and less often in a timeout (0.21, over 15 s).
- The two effects cannot be separated with these runs. V6b's higher capture rate may reflect a more capable pursuer under V-rule shaping, the shorter arena, or both. Its pursuer exits partly replace F17's timeouts as the evader's way to win.

**Limits.** One seed per arm. F27's diagonal 4-6 spread over seeds was 0.94 / 0.86 / 0.40, so single-seed differences of this size are indicative only. Measures are from in-campaign evaluations, not from the strong bank, exploiters or the switch protocol. No external evaluation is registered for F28 or F30.

<a id="f31"></a><a id="f32"></a>
## F31_v7_pilot and F32_v8_pilots: survival sweep and rule selection (F31 done 2026-12-02 05:20, F32 done 14:20; written up 2026-12-02 KST; one seed per arm, exploratory)

**Setup.** Same pilot setup as F28/F30: Hedge on both roles, F5 `nf_dvel_H10` estimator and live RLS on the pursuer, 50M frames per stage, seed 0, the first 12 stages (6 generations per role), 2.2 m ceiling, 15 s, 0.10 m capture. Every arm is V5 with a different evader survival reward (`reward_step`): V7 1.25 (F31), V8a 1.5 and V8b 2.0 (F32). V5 (0.5) and V6b (1.0) are from F28/F30. No predictions were registered for F31 or F32.

All numbers are from the in-campaign deterministic evaluations: `F32_v8_pilots/pilot.json` (registered F28 measures, all five arms) and `F32_v8_pilots/targets.{py,json}` (scoring against F32 amendment 1, using F30's `compare_f17.matrices`). Win rates use Roncero's definition. Generations 4-6; "upper" and "lower" are means over all cells above or below the diagonal. F17 (Roncero's rules + estimator + RLS, 3 seeds, 3.0 m / 30 s) is a descriptive reference only.

**Scoring against F32 amendment 1** (T1 diagonal ≤ 0.35; T2 upper ≤ 0.15; T3 lower ≥ 0.90; T4 diagonal pursuer exit ≤ 0.15 in each of gen 4-6; T5 diagonal capture ≥ 70 % of diagonal wins; failure sign = lower < 0.85 or any gen 4-6 diagonal pursuer exit > 0.30).

| Arm (survival) | Diagonal gen 4 / 5 / 6 (mean) | Upper | Lower | Diagonal pursuer exit gen 4 / 5 / 6 | Capture share | Met | Failure sign |
|---|---|---|---|---|---|---|---|
| V5 (0.5) | 0.76 / 0.87 / 0.91 (0.847) | 0.193 | 0.988 | 0.17 / 0.09 / 0.07 | 0.94 | T3 T5 (2) | no |
| V6b (1.0) | 0.42 / 0.38 / 0.39 (0.396) | 0.163 | 0.985 | 0.45 / 0.32 / 0.26 | 0.67 | T3 (1) | **yes** |
| **V7 (1.25)** | 0.27 / 0.84 / 0.56 (0.557) | 0.121 | 0.981 | 0.03 / 0.12 / 0.16 | 0.78 | **T2 T3 T5 (3)** | no |
| V8a (1.5) | 0.20 / 0.63 / 0.40 (0.408) | 0.205 | 0.978 | 0.24 / 0.33 / 0.35 | 0.78 | T3 T5 (2) | **yes** |
| V8b (2.0) | 0.08 / 0.39 / 0.74 (0.403) | 0.101 | 0.978 | 0.25 / 0.15 / 0.05 | 0.64 | T2 T3 (2) | no |
| F17, 3 seeds (ref.) | 0.25 / 0.24 / 0.20 (0.232) | 0.101 | 0.976 | 0.11 / 0.13 / 0.11 | 0.41 | T1-T4 (4) | no |

The registered "upper cells in evader generations 4-6" measure gives the same pass/fail for T2 (V5 0.225, V6b 0.188, V7 0.118, V8a 0.171, V8b 0.115). Evader survival / cost / net reward per step, gen 4-6: V7 1.25 / 0.368 / +0.882; V8a 1.5 / 0.434 / +1.066; V8b 2.0 / 0.384 / +1.616.

**Diagonal endings, gen 4 / 5 / 6.**

| Arm | Timeout | Capture | Pursuer crash | Evader exit | Evader crash |
|---|---|---|---|---|---|
| V7 | 0.70 / 0.02 / 0.25 | 0.18 / 0.71 / 0.42 | 0.00 / 0.03 / 0.04 | 0.07 / 0.09 / 0.09 | 0.02 / 0.05 / 0.04 |
| V8a | 0.54 / 0.00 / 0.21 | 0.14 / 0.54 / 0.28 | 0.02 / 0.05 / 0.05 | 0.05 / 0.08 / 0.08 | 0.01 / 0.01 / 0.03 |
| V8b | 0.05 / 0.44 / 0.16 | 0.06 / 0.21 / 0.51 | **0.62** / 0.02 / 0.06 | 0.01 / 0.07 / 0.09 | 0.01 / 0.11 / 0.14 |

**Outcome of the stopping rule (amendment 1).** No arm meets T1-T5. Branch (a) does not apply (neither V8a nor V8b meets T1-T5), so branch (b) applies: of V6b and V7, V7 meets more targets (3 vs 1; V6b also shows the failure sign). **V7 (survival 1.25) is taken forward.** As registered, survival reward alone did not reach the target on one seed: V7 misses T1 (0.557) and T4 by a small margin (gen 6 exit 0.156).

**What the sweep shows.**

- **No monotone trend above survival 1.0.** The gen 4-6 diagonal mean is 0.396 / 0.557 / 0.408 / 0.403 for survival 1.0 / 1.25 / 1.5 / 2.0. The generation-to-generation range inside one arm (V7 0.27-0.84, V8b 0.08-0.74) is larger than the differences between arms, so on one seed the ordering between survival ≥ 1.0 arms is not distinguishable from noise.
- **Pursuer exits rise again at 1.5.** V8a's diagonal pursuer exits (0.24-0.35) are close to V6b's. Only V7 and V8b keep gen 5-6 exits at or below 0.16.
- **V8b's gen 4 diagonal cell reflects a failing pursuer, not a strong evader.** The pursuer crashes in 0.62 of those episodes, which by itself sets the cell to 0.08.
- **The remaining gap to F17 is on the diagonal only.** V7 and V8b match F17's upper (0.10-0.12) and lower (0.98) triangles.
- **F17 fails T5.** Its diagonal wins are mostly not captures (capture share 0.41); its evaders win mainly by timeout (0.56-0.63 over 30 s). T5 is a thesis-specific target, not a property of Roncero's campaigns. V7 is more capture-driven (0.78).

**Limits.** One seed per arm; F31's and F32's arms ran on the same seed, so they share initial conditions but not training noise. Amendment 1's confirmation step (V7 on seeds 100 and 200, decision on three-seed means) has not been run. Measures are in-campaign only. Per amendment 1, if the three-seed diagonal misses T1, the next lever is the pursuer's own exit cost, not a larger survival reward.

<a id="f34"></a>
<a id="f38"></a>

## F34_estimator_v7 and F38_gru_estimator: estimator retraining and GRU basis (F34 done 2026-12-03 03:29, F38 done 14:00, F38b 14:34; offline)

**Setup.** Recordings from F34: 16 training recordings (B2 = F33 and AMSPBH = F25 pursuers, seeds 0/100, stages 6/12/18/24) against 24 evaders (both families, seeds 0/100, stages 1-21 every fourth), and 4 test recordings (seed-200 pursuers, stages 12/24) against 29 evaders (all seed-200 evaders of both families plus the three F27 final evaders). val = 20 % of the training envs, held out from basis training. Error = mean |y - y_hat| (m/s) of the evader's velocity change over H = 10 steps, replayed through `OpponentAdapter`. Sources: `F34_estimator_v7/summary.md`, `F38_gru_estimator/{summary.md,pred_err.json,gate.json}`.

| model | val | test | test, F27 evaders |
|---|---|---|---|
| zero (constant velocity) | 0.566 | 0.551 | |
| finite-difference persistence | 0.212 | 0.198 | |
| old F5 estimator, fixed / RLS | 0.219 / 0.197 | 0.205 / 0.187 | 0.231 (RLS) |
| NF (F34, 1.5M-sample cap), fixed / RLS | 0.164 / 0.154 | 0.160 / 0.150 | 0.194 / 0.193 |
| NF_full (no cap, 6.9M samples), fixed / RLS | 0.132 / 0.130 | 0.129 / 0.126 | 0.166 / 0.168 |
| GRU, fixed / RLS | 0.117 / 0.116 | 0.116 / 0.114 | 0.153 / 0.155 |
| GRU_cap (F38b: 1.5M-sample cap, 707 whole envs), fixed / RLS | 0.152 / 0.149 | 0.150 / 0.146 | 0.194 / 0.196 |

- **F34's estimator beats the old F5 estimator** by 20-22 % on test, with or without RLS. Tuned RLS is delta 0.01 / forgetting 0.999 for every model.
- **Data amount matters more than expected.** F34's scaling check (25 / 50 / 100 % of the 1.5M cap: 0.197 / 0.184 / 0.164 on val, readout fixed) had not levelled off; removing the cap (NF_full) lowers test error by another 16 % (NF+RLS 0.150 -> NF_full+RLS 0.126). F35 and F36 train with the capped F34 model.
- **The GRU is better again, but by less than the F39 gate requires.** Chosen on val: GRU+RLS. Against the gate's reference NF_full+RLS: test 0.114 vs 0.126 (ratio 0.906; gate 0.90), F27 0.155 vs 0.168 (ratio 0.921; gate 0.90). **Gate: FAIL.** The user overrode the gate at 14:25: F39 runs with the GRU (readout fixed) and a V1-vs-V3 head-to-head picks F36's estimator ([plan F39 amendment 1](RESEARCH_PLAN.md#f39)). Step cost at 4096 envs is about equal (NF 2.6-3.0 ms, GRU 2.4-3.1 ms; estimated slowdown 0.9 %).
- **At equal data the GRU's edge is small (F38b, added 14:34 at the user's request so F39 compares the network type at equal data).** Under F34's 1.5M cap: GRU_cap 0.150 vs NF 0.160 with the readout fixed (6 % lower; this is the V3 vs V1 setting), 0.146 vs 0.150 with RLS (3 %), and no difference on F27 (0.194 vs 0.194 fixed). The cap is applied to whole envs for the GRU and to windows for the MLP. F39 uses GRU_cap.
- **The GRU's advantage is largest early in the episode** (test, RLS; steps 0-25 / 25-50 / 50-100 / 100+): NF_full 0.201 / 0.101 / 0.109 / 0.128, GRU 0.176 / 0.082 / 0.095 / 0.120. Its gain does not grow with episode length.
- **RLS adds little once the basis is good**: 0.010 for NF, 0.003 for NF_full, 0.002 for the GRU on test. On the F27 evaders RLS gives nothing for any model (NF_full and GRU are slightly worse with it).

**Limits.** Offline, open-loop errors on recorded trajectories; closed-loop value is only measured in F35-F37. One training seed per model. The GRU's validation loss was still falling at its last epoch (12; final epoch kept as registered), so its error is not at convergence. NF_full has the same network and epochs as NF; only the sample cap differs.

<a id="f39"></a>

## F39_v7_est_gru head-to-head: GRU (V3) vs MLP (V1), readout fixed (F39 done 2026-12-04 03:12, head-to-head 04:43)

> **2026-12-08: the rerun is identical to the first run; the numbers below are final.** The rerun ([plan F39 amendment 3](RESEARCH_PLAN.md#f39); campaigns 12-07 11:33 to 12-08 03:55, F37 jobs to 20:09) reproduced the first run bit for bit:
> - all 78 stage checkpoints (3 seeds x 26 stages), including those trained after the 12-07 crash and restart at stage 11;
> - F37's six V3 exploiters and all 198 F37 evaluation files present in both runs;
> - every number in F37's `results.json` and `posthoc.json` (the only additions are amendment 2's V1_live entries).
>
> Amendment 3 assumed Isaac is not bit-deterministic. It is, for these campaigns on this machine, so the rerun is a reproduction of the first run, not a new realisation. The first run stays in `F39_v7_est_gru/archive_run1_20261207/`. A new sample needs a new seed.

**Setup.** F35's campaign setup with F38b's capped GRU in place of F34's MLP; RLS off in training and testing for both arms (`freeze=true`). Head-to-head = F37's switch test (F27 <-> B2 final evaders of the next seed, switch at 0.5-2.0 s, both directions) and F37's final-evader set (stage-23/25 evaders of F23, F24, F27, F25), stage-24 pursuers, 0.10 m. Score = mean over seeds of (post-switch J + final-set J) / 2 (registered 2026-12-03 14:25). Source: `F39_v7_est_gru/decision.json`; the evaluations are F37's files.

| arm | seed 0 | seed 100 | seed 200 | mean score |
|---|---|---|---|---|
| V1 (MLP): post-switch J / final-set J | 0.732 / 0.632 | 0.571 / 0.623 | 0.621 / 0.631 | **0.635** |
| V3 (GRU): post-switch J / final-set J | 0.242 / 0.398 | 0.615 / 0.581 | 0.464 / 0.490 | 0.465 |

- **The MLP wins; F36 runs with the MLP + RLS, as originally registered.** V3 is lower on both measures in seeds 0 and 200; seed 100 is a tie (0.598 vs 0.597).
- **The GRU's offline advantage did not carry over.** At equal data the GRU had 6 % lower open-loop error than the MLP (F38b), yet its self-play pursuers neutralise less. Seed 0 is the outlier (post-switch J 0.24). With three seeds the spread between seeds (0.32-0.60) is larger than the GRU-MLP difference in seed 100, so this is a decision rule result, not a tested effect. F37 evaluates V3 fully (exploiters, cross-campaign bank) for the record.
- **Post-hoc diagnosis of the F39 win matrices (2026-12-04, user question; descriptive).** From the in-campaign evaluations (stage-k pursuer vs the newest evader, after training against it), J / timeout share per pursuer stage 14-24: F39 0.42 -> 0.05-0.23 with timeouts 0.42-0.91 in all three seeds; F35 enters the same regime in s0 (0.38 at stage 14, recovers to 0.95 at 18-20, ends 0.30) and s100 (ends 0.15, timeouts 0.82), not in s200 (ends 0.70). The failure mode is the evader surviving to the 15 s limit: in s100/s200 the final evaders fly at 1.95-1.98 m (ceiling 2.2 m) with the pursuer 0.2-0.3 m below (1.65-1.80 m); in F39 s0 the evader hovers slowly (0.68 m/s) 0.7 m from a pursuer that does not close. Pursuers keep beating early evaders (e1-e6 >= 0.88), so this is not forgetting. The GRU's prediction error does not explain it: in training it stays at 0.19-0.22 (F35 0.22-0.28), and offline it does not grow late in long episodes (GRU_cap test 0.153 at 500-800 steps vs 0.148 at 0-50; MLP 0.157 / 0.164). With 3 seeds per arm, F39 failing in 3/3 vs F35 in 2/3 does not establish a GRU effect. F37's cross-campaign bank (V1 vs F39 evaders, V3 vs F35 evaders) separates "harder evaders" from "weaker pursuers".

<a id="f40"></a>

## F40_readout_rules: readout adaptation rules on the learned basis (part A 2026-12-03 17:44, switch test 2026-12-04 05:03; offline, open-loop)

**Setup.** See [plan](RESEARCH_PLAN.md#f40). Rules: fixed readout, RLS, Kalman filter (Neural-Fly without the tracking term), Bayesian readout + online changepoint detection (ALPaCA/MOCA), multiple-model bank over the per-evader heads (MMAE / fixed-share). Bases: F34's MLP recipe and F38b's capped GRU (retrained identically, heads saved; the MLP reproduces F34's errors exactly). Parameters chosen on F34's val envs. Switch test: two Isaac recordings made at F36's start (F35 s0's stage-24 pursuer, readout fixed, vs F27 s100 <-> F33 s100 final evaders, 1024 envs). Sources: `F40_readout_rules/summary.md` (registered grids), `summary_ext.md` (post-hoc extended grids, exploratory).

Test error (m/s), registered grids:

| basis | fixed | RLS | KF | changepoint | bank | bank on F27 (RLS) |
|---|---|---|---|---|---|---|
| MLP | 0.160 | 0.150 | 0.149 | 0.149 | 0.152 | 0.188 (0.193) |
| GRU_cap | 0.150 | 0.146 | 0.146 | 0.146 | 0.147 | 0.191 (0.196) |

Switch test, MLP, mean error by steps since the switch (registered grids):

| direction, window | fixed | RLS | KF | changepoint | bank |
|---|---|---|---|---|---|
| F27 -> plain, 50 steps before | 0.183 | 0.180 | 0.178 | 0.177 | 0.171 |
| F27 -> plain, 0-25 after | 0.266 | 0.266 | 0.265 | 0.263 | 0.260 |
| F27 -> plain, 25-50 after | 0.246 | 0.238 | 0.238 | 0.234 | 0.242 |
| F27 -> plain, 50-100 after | 0.196 | 0.199 | 0.199 | 0.195 | 0.191 |
| plain -> F27, 50 steps before | 0.172 | 0.161 | 0.160 | 0.160 | 0.164 |
| plain -> F27, 0-25 after | 0.235 | 0.241 | 0.242 | 0.240 | 0.233 |
| plain -> F27, 25-50 after | 0.230 | 0.225 | 0.226 | 0.226 | 0.221 |
| plain -> F27, 50-100 after | 0.270 | 0.274 | 0.276 | 0.272 | 0.265 |

- **A switch raises the error by about 40-50 % for every rule (0.17-0.18 -> 0.23-0.27 in the first 0.5 s), and no rule removes the jump.** Differences between rules after a switch are 0.003-0.010, much smaller than the jump itself.
- **RLS, the Kalman filter and changepoint detection are worse than the fixed readout in the first 0.5 s after a switch** in the plain -> F27 direction (0.240-0.242 vs 0.235): having adapted to the first evader, they start from the wrong readout. Changepoint detection (tuned hazard 1/25) does not detect the switch fast enough to undo this.
- **The bank is best or near-best in 6 of 8 switch windows** and on the F27 evaders in part A. It is the only rule whose advantage is consistent, but it is small (0.002-0.012).
- **Post-hoc extended grids (exploratory, `summary_ext.md`)** move each rule by at most 0.002 on test; bank still best on F27 (MLP 0.187, GRU 0.188 vs RLS 0.193 / 0.196).
- **Interpretation.** On this data the readout rule is not where prediction quality is decided: the basis is (F38: data amount and architecture move test error by 0.02-0.04; rules by <= 0.003 on steady evaders). After a switch, the 0.2 s history needs about 0.5-1 s to reflect the new evader regardless of the readout.

**Limits.** Open-loop; one recorded pursuer and one switch pair; one training seed per basis; some tuned values on a grid edge (see summary_ext.md).

<a id="f41"></a>

## F41_open_epn: OPEN's evader prediction network vs our estimators (done 2026-12-04 12:44; offline, open-loop)

**Setup.** See [plan](RESEARCH_PLAN.md#f41). Replica of OPEN's `TP_net` (repo commit c1041e8: 1-layer LSTM 64, history 10 frames of [step, evader position, evader velocity, pursuer position], tanh output = next K evader positions, normalised), trained on F34's recordings with the same 1.5M-sample cap as our MLP, Adam 1e-4, 40 epochs (registered), final epoch kept. Errors at the prediction time on a common mask. Source: `F41_open_epn/summary.md`, `results.json`.

Test set (position error in m at 1 / 5 / 10 steps ahead; velocity-change error over 10 steps in m/s):

| predictor | pos 1 | pos 5 | pos 10 | dvel | dvel, F27 |
|---|---|---|---|---|---|
| constant velocity | 0.0008 | 0.0153 | 0.0579 | 0.550 | 0.615 |
| OPEN EPN, K = 5 (as published) | 0.0215 | 0.0254 | — | — | — |
| OPEN EPN, K = 11 | 0.0274 | 0.0206 | 0.0395 | 0.509 | 0.567 |
| OPEN EPN, K = 11, normalised inputs | 0.0156 | 0.0126 | 0.0277 | 0.342 | 0.379 |
| our MLP, fixed / RLS | 0.0004 / 0.0004 | 0.0045 / 0.0040 | 0.0160 / 0.0143 | 0.160 / 0.149 | 0.194 / 0.193 |
| our GRU (capped), fixed / RLS | 0.0004 / 0.0004 | 0.0042 / 0.0040 | 0.0146 / 0.0139 | 0.150 / 0.146 | 0.194 / 0.196 |
| our MLP bank | 0.0004 | 0.0043 | 0.0151 | 0.151 | 0.188 |

- **Our estimators predict the evader 3-4x better than the EPN replica at every horizon** (5 steps: 0.004 vs 0.013-0.025 m; 10 steps: 0.014-0.016 vs 0.028-0.040 m; velocity change: 0.15 vs 0.34-0.51 m/s). The same holds on F27 and in every switch window (`summary.md`).
- **The EPN as published is worse than constant velocity 1 and 5 steps ahead** (pos 1: 0.016-0.027 vs 0.0008 m). It regresses the evader's absolute position (normalised to the arena), so its error has a floor of about 1-2 cm even at one step, where extrapolating the known velocity is almost exact. Our estimator predicts the change from the current state and inherits constant velocity's accuracy at short horizons.
- **Raw inputs hurt the EPN**: normalising the inputs (variant 3) lowers its errors by 30-40 %. Their input includes the raw step counter (0-750 here) and raw positions.
- **Caveat: the EPN replica is not at convergence.** Validation MSE fell by another 20-30 % over the last 10 of 40 epochs (lr 1e-4, as theirs). OPEN co-trains it online over the whole RL run (their paper: over 2 billion samples), so this offline replica is likely undertrained relative to theirs; more training would narrow the gap at long horizons, but not the 1-step floor, which comes from predicting absolute positions.

**Limits.** Offline and open-loop; OPEN's predictor is co-trained with the policy and used against a heuristic evader in their paper, which this comparison does not reproduce; 50 Hz instead of their 100 Hz (their step counts kept); one training seed.

<a id="f37"></a>

## F35/F36 campaigns and F37 final evaluation (F35 done 2026-12-03 15:17, F36 2026-12-04 16:35, F37 2026-12-05 09:28, F37 rerun + V1_live 2026-12-08 20:09; written up 2026-12-05, final 2026-12-08 KST; 3 seeds, 0.10 m, no registered predictions)

> **2026-12-08: final.** F37's reruns after F39 amendment 3 (V3's full protocol and the 42 cross-bank batches with F39 evaders) reproduced the first run exactly ([F39](#f39)), so no number below changed. The rerun added amendment 2's V1_live condition (57 evaluations).

**Setup.** See [plan F35-F37](RESEARCH_PLAN.md#f37). Stage-24 pursuers, seeds 0 / 100 / 200, V7 rules, Hedge on both roles, 26 x 50M:
- B1 = F25 (AMSPBH, Roncero's rules); B2 = F33 (plain V7);
- V1 = F35 (F34's MLP estimator, readout fixed); V3 = F39 (F38b's capped GRU, readout fixed);
- V2 = F36 (F34's MLP + RLS live in training and testing; δ 0.01, λ 0.999), also evaluated with RLS frozen at evaluation (V2_frozen);
- V1_full / V2_full = F35 / F36 pursuers with F38's uncapped MLP swapped in at evaluation only (amendment 2026-12-04; no retraining);
- V1_live = F35 pursuers with F34's MLP and RLS live at evaluation only (δ 0.01, λ 0.999, as V2; amendment 2, 2026-12-07).

All evaluations run in the V7 environment. 543 evaluation jobs (486 + 57 for V1_live) and 30 exploiters (one V7-rule and one Roncero-rule exploiter per B1 / B2 / V1 / V3 / V2 pursuer, 100M frames each; V2_frozen, V1_live and the _full swaps face their owner's exploiters). Sources: `F37_final_eval/{summary.md,results.json}` (registered analysis); `F37_final_eval/posthoc.{py,md,json}` (post-hoc and descriptive, not registered: in-campaign curves, in-training estimator error, outcome shares, switch by direction, bank by evader source, common-bank contrasts).

**Legacy-pool note.** The cross-bank and common-bank values in this original F37 analysis predate amendment 5 and use the legacy pools defined in the stage-23 re-analysis below. They are not results for the new cross-variant or cross-seed banks.

Registered measures, mean over seeds:

| condition | post-switch J | post-switch capture | exploitability (V7 exploiter) | exploitability (Roncero exploiter) | cross-bank J | final-set J |
|---|---|---|---|---|---|---|
| B1 | 0.566 | 0.358 | 0.827 | 0.792 | 0.378 | 0.503 |
| B2 | 0.475 | 0.278 | 0.794 | 0.733 | 0.425 | 0.580 |
| V1 | 0.641 | 0.519 | 0.780 | 0.727 | 0.539 | 0.629 |
| V3 | 0.440 | 0.326 | 0.765 | 0.735 | 0.431 | 0.490 |
| V2 | 0.652 | 0.509 | 0.692 | 0.715 | 0.580 | 0.629 |
| V2_frozen | 0.654 | 0.510 | 0.698 | 0.728 | 0.581 | 0.627 |
| V1_full | 0.680 | 0.557 | 0.738 | 0.729 | 0.568 | 0.677 |
| V2_full | 0.719 | 0.575 | 0.677 | 0.690 | 0.624 | 0.678 |
| V1_live | 0.640 | 0.515 | 0.777 | 0.708 | 0.540 | 0.635 |

Paired contrasts, mean [seed 0 / 100 / 200]; the first four are primary. "Legacy common bank" (post-hoc) is the cross-bank J difference over the evader families of neither compared arm (see the bank bullet below).

| contrast | post-switch J | post-switch capture | exploitability V7 | exploitability Roncero | cross-bank J | common-bank J | final-set J |
|---|---|---|---|---|---|---|---|
| V2 - B2 | +0.177 [+0.01 / +0.38 / +0.14] | +0.231 [+0.03 / +0.45 / +0.22] | -0.103 [+0.18 / -0.26 / -0.23] | -0.018 [+0.11 / -0.30 / +0.13] | +0.154 [+0.17 / +0.19 / +0.11] | +0.105 [+0.13 / +0.14 / +0.05] | +0.049 [-0.04 / +0.11 / +0.07] |
| V2 - V1 | +0.011 [-0.18 / +0.15 / +0.06] | -0.010 [-0.25 / +0.20 / +0.02] | -0.088 [-0.06 / -0.02 / -0.18] | -0.012 [-0.13 / +0.20 / -0.10] | +0.041 [+0.10 / +0.07 / -0.05] | -0.014 [+0.02 / -0.00 / -0.06] | -0.000 [-0.06 / +0.00 / +0.06] |
| V2 - V2_frozen | -0.001 [+0.00 / +0.01 / -0.02] | -0.002 [-0.00 / +0.01 / -0.02] | -0.006 [-0.01 / +0.01 / -0.02] | -0.013 [-0.02 / +0.00 / -0.02] | -0.001 [-0.00 / -0.00 / +0.00] | +0.000 [-0.00 / -0.00 / +0.00] | +0.002 [+0.00 / +0.00 / +0.00] |
| B2 - B1 | -0.090 [-0.03 / -0.19 / -0.05] | -0.080 [+0.02 / -0.15 / -0.11] | -0.032 [-0.18 / +0.06 / +0.02] | -0.059 [-0.05 / +0.14 / -0.26] | +0.047 [+0.14 / -0.05 / +0.05] | +0.029 [+0.10 / -0.05 / +0.04] | +0.077 [+0.15 / -0.08 / +0.16] |
| V3 - V1 | -0.201 [-0.49 / +0.04 / -0.16] | -0.193 [-0.48 / +0.06 / -0.16] | -0.015 [-0.01 / +0.09 / -0.13] | +0.007 [-0.26 / +0.35 / -0.07] | -0.108 [-0.17 / +0.01 / -0.16] | -0.109 [-0.13 / -0.05 / -0.14] | -0.139 [-0.23 / -0.04 / -0.14] |
| V1 - B2 | +0.166 [+0.19 / +0.23 / +0.07] | +0.242 [+0.27 / +0.25 / +0.20] | -0.015 [+0.24 / -0.24 / -0.04] | -0.006 [+0.25 / -0.50 / +0.23] | +0.114 [+0.07 / +0.11 / +0.16] | +0.048 [-0.02 / +0.05 / +0.11] | +0.049 [+0.03 / +0.11 / +0.01] |
| V1_full - V1 | +0.039 [+0.05 / +0.00 / +0.06] | +0.038 [+0.06 / -0.01 / +0.06] | -0.042 [+0.01 / +0.00 / -0.13] | +0.001 [-0.01 / +0.03 / -0.02] | +0.030 [+0.03 / +0.02 / +0.04] | +0.030 [+0.03 / +0.02 / +0.04] | +0.048 [+0.06 / +0.04 / +0.05] |
| V2_full - V2 | +0.066 [+0.09 / +0.06 / +0.05] | +0.067 [+0.09 / +0.06 / +0.06] | -0.015 [-0.02 / -0.03 / +0.01] | -0.025 [-0.02 / -0.02 / -0.04] | +0.044 [+0.04 / +0.04 / +0.05] | +0.049 [+0.05 / +0.04 / +0.06] | +0.049 [+0.05 / +0.04 / +0.04] |
| V1_live - V1 | -0.001 [-0.01 / -0.01 / +0.02] | -0.004 [-0.02 / -0.01 / +0.01] | -0.003 [+0.01 / -0.01 / -0.01] | -0.019 [-0.01 / +0.03 / -0.08] | +0.001 [+0.00 / -0.00 / +0.00] | +0.001 [+0.00 / -0.00 / +0.00] | +0.006 [+0.01 / -0.00 / +0.01] |
| V2 - V1_live | +0.012 [-0.17 / +0.16 / +0.05] | -0.006 [-0.23 / +0.21 / +0.00] | -0.085 [-0.07 / -0.01 / -0.17] | +0.007 [-0.12 / +0.17 / -0.03] | +0.040 [+0.10 / +0.08 / -0.05] | -0.014 [+0.02 / +0.00 / -0.07] | -0.006 [-0.07 / +0.00 / +0.05] |

**Findings.**
- **The learned estimator, not RLS, accounts for V2's gain over plain V7 self-play.**
  - V2 - B2: post-switch J +0.177 and capture +0.231 are positive on all three seeds (J only +0.01 on seed 0); common-bank J +0.105 on all three; final-set J +0.049 on two of three.
  - V1 - B2 (estimator, readout fixed) gives about the same switch gain: post-switch J +0.166 and capture +0.242, all three seeds; final-set J +0.049, all three seeds (+0.01 to +0.11); common-bank J +0.048, mixed.
  - V2 - V1 (training with RLS) is mixed on every measure except V7-rule exploitability (-0.088, lower on all three seeds, -0.02 on seed 100). This answers the F35 question (yes, the estimator changes V7 self-play) and the F36 question (live RLS adds no consistent gain over the fixed readout).
- **Updating RLS at test time does nothing.** V2 - V2_frozen is within ±0.013 on every measure, and switching RLS on at test time for pursuers trained without it (V1_live - V1, amendment 2) is within ±0.019. Amendment 2's registered predictions both **held**: (1) |V1_live - V1| ≤ 0.02 on post-switch J (-0.001), final-set J (+0.006) and common-bank J (+0.001); (2) V1_full - V1 > V1_live - V1 on final-set J on every seed (+0.062 vs +0.009, +0.036 vs -0.002, +0.045 vs +0.011). V2 - V1_live therefore repeats V2 - V1 (post-switch J +0.012, V7 exploitability -0.085, lower on all three seeds): what training with RLS changes is the policy, not the readout at test time. Consistent with F14 (-0.009), F17 (+0.004) and F24 (+0.005), and with F34/F40's offline result that RLS lowers prediction error by only 0.002-0.010.
- **A more accurate estimate helps without retraining.** V2_full - V2 is positive on all three seeds for post-switch J (+0.066), cross-bank J (+0.044), common-bank J (+0.049) and final-set J (+0.049); V1_full - V1 is +0.03 to +0.05 with one seed at +0.00 on post-switch J. These are the most seed-consistent effects in F37. Offline, the swap lowers test error from 0.150 to 0.126 (MLP + RLS, F38). The policies were trained on the capped estimator's outputs, so this is the value of a better input at test time, not what retraining with it would give.
- **Every pursuer is highly exploitable under V7.**
  - Exploitability is 0.68-0.83 against the V7-rule exploiter and 0.69-0.79 against the Roncero-rule exploiter.
  - Exploiters win mainly by surviving to the 15 s limit (timeout share 0.45-0.73), then by making the pursuer leave the arena (0.03-0.26); capture against exploiters is 0.02-0.15 (`posthoc.md` §3).
  - No primary exploitability contrast has the same sign on all three seeds except V2 - V1 (V7 exploiter).
  - V3's exploiters rely most on survival (timeout 0.70-0.73, pursuer exit 0.03).
- **F37's cross-bank J is biased by bank composition; use the common bank or the final set.**
  - Each pursuer's bank drops only its own campaign, so arms face different banks.
  - The bank's evader families differ strongly in difficulty: every pursuer has J 0.20-0.52 against evaders from the estimator campaigns (V1, V3, V2) and 0.54-0.84 against B1 / B2 evaders (`posthoc.md` §5).
  - On the common bank, V1 - B2 shrinks from +0.114 (all seeds) to +0.048 (mixed) and V2 - V1 flips from +0.041 to -0.014.
  - V2's pursuers still neutralise more than B2's against every evader family (B1 0.780 vs 0.722; B2 0.751 vs 0.545; V1 0.457 vs 0.293; V3 0.437 vs 0.343; V2 0.424 vs 0.266).
  - The final-evader set is the same for every arm except B1 (which drops F25), so final-set J needs no correction.
- **Estimator campaigns produce harder evaders, which reverses the in-campaign ranking.**
  - The evaders are plain in every arm, but in V1 / V3 / V2 they trained against estimator pursuers.
  - In-campaign, the stage-k pursuer neutralises its newest evader (stage k - 1) at 0.713 (B2), 0.574 (V1), 0.458 (V2) and 0.244 (V3) over stages 14-24, the reverse of F37's order for B2 vs V1 / V2.
  - In every arm, the next evader beats the pursuer it trained against: J 0.17-0.26 over stages 14-24.
  - Forgetting does not explain this: stage-24 pursuers keep J 0.94-0.96 against evaders 1-11 (`posthoc.md` §1).
  - B2's in-campaign advantage therefore reflects weaker evaders, not stronger pursuers.
- **F39's late collapse is mainly a weaker pursuer, not harder evaders.**
  - The F39 section asked this. V3's pursuers are below V1's against every evader family (e.g. B2 evaders 0.567 vs 0.783), and V3 - V1 on the common bank is -0.109, lower on all three seeds.
  - V3's evaders are about as hard as V1's: the B2 pursuer gets 0.343 vs 0.293 against them, and V2 gets 0.437 vs 0.457.
  - V3 - V1 final-set J is -0.139, lower on all three seeds.
- **The switch test measures play against the second evader, not adaptation.**
  - In every condition and direction, post-switch J is within -0.023 to +0.051 of the fixed-control J against the second evader alone; B1 has the largest gaps, +0.051 / +0.033. Examples: V2: F27 -> plain 0.735 vs 0.758, plain -> F27 0.570 vs 0.548; B2: 0.463 vs 0.453, 0.488 vs 0.480 (`posthoc.md` §4).
  - No pursuer does worse after the switch than against the second evader alone, so arm differences in post-switch J are differences against those two evaders. The test cannot show a benefit from adapting.
  - Caveat: post-switch shares count episodes alive at the switch; fixed controls count all episodes.
- **B2 - B1 (V7 vs Roncero's rules, no estimator) is confounded on the switch test.**
  - B1's plain switch evader is F25's final evader (its own family); the other arms use F33's. Its -0.090 post-switch J comes entirely from the F27 -> plain direction (B1 0.651 vs B2 0.463). With F27 as the second evader both are equal (0.480 vs 0.488).
  - On common evaders, B2 - B1 is mixed: common bank +0.029, final set +0.077 (two of three seeds).
- **The estimator's in-training error rises as evaders improve.**
  - The logged training statistic `adapt_pred_err` (an EMA of the error norm; compare across arms, not with offline errors) rises from stages 2-12 to 14-24: V1 0.193 -> 0.277, V2 0.185 -> 0.258, V3 (GRU) 0.162 -> 0.192.
  - F34's training data came from B2 / F25 evaders, so the late evaders of the estimator campaigns are outside it.
  - The GRU's lower error again did not give a better pursuer.

**Limits.** Three seeds per arm with no registered predictions, so all results are descriptive. "On all three seeds" is a sign count, not a test. Each pursuer is evaluated at stage 24 only, with one exploiter per rule. All results are at 0.10 m; estimator claims hold under V7 only (plan scope). The post-hoc analyses (common bank, family split, switch by direction, in-campaign curves) were done after seeing the registered results. The _full conditions swap the estimator at test time only. The in-campaign J values depend on each campaign's evaders and are not comparable across arms.

<a id="final-s23"></a>

## F37 stage-23 re-analysis and failure-penalized switch time (post-hoc, 2026-12-09 KST; 3 seeds; for [FINAL_RESULTS](FINAL_RESULTS.md))

**Why.** User request (2026-12-09): FINAL_RESULTS reports the generalisation tests against stage-23 evaders only (F37 registered stages 23 + 25), and the switch test's failure-penalized time (F15's metric, never computed for F37). Re-analysis of F37's existing evaluation files; no new runs. Script: `scripts/experiments/thesis/final_results_figs.py`; output `final_results/final_results.json` (per seed) and the FINAL_RESULTS figures.

**Definitions.**
- *Legacy cross bank:* stage-23 evaders of F25 / F33 / F35 / F39 / F36, the pursuer's own campaign excluded (14 evaders), equal weight per campaign.
- *Final set:* stage-23 evaders of F23 / F24 / F27 / F25, own campaign excluded (12; 11 for AMSPBH), equal weight per campaign. F23 / F24 / F27 were trained under pre-V7 rules (V3 / V3b / V4), F25 under Roncero's.
- *Legacy common bank (FINAL_RESULTS pre-amendment-5 definition):* for a pursuer of seed s, the stage-23 evaders of all five legacy cross-bank families from the other two seeds: the same 10 evaders for every pursuer of that seed; equal weight per family. It replaced the pairwise "families of neither arm" common bank of `posthoc.md` §6 for the earlier FINAL_RESULTS report.
- *AMSPBH evaders:* the two F25 stage-23 evaders of the other seeds (never the AMSPBH pursuer's own campaign), from the cross-bank files.
- *Estimator w/ RLS evaders:* the two F36 stage-23 evaders of the other seeds, from the cross-bank files. This is the same F36 opponent set for every pursuer of a seed, unlike the cross-bank family split, which also includes the same-seed F36 evader for non-F36 pursuers.
- *Failure-penalized time:* among episodes alive at the switch, the time from the switch to neutralisation (capture, evader crash or evader exit, as J); every other episode counts the remaining horizon (15 s minus the switch time). Mean over switch times, then directions, then seeds. The switch test itself is unchanged (stage-25 final evaders); post-switch J reproduces F37's registered values exactly (asserted).
- Exploitability is unchanged from F37.

Mean of 3 seeds (stage-24 pursuers, 0.10 m):

| condition | post-switch J | post-switch capture | failure-penalized time (s) | exploitability, thesis-rule exploiter | exploitability, Roncero-rule exploiter | final-set J | cross-bank J | common-bank J | J vs AMSPBH evaders | capture vs AMSPBH evaders |
|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.652 | 0.509 | 6.88 | 0.692 | 0.715 | 0.662 | 0.594 | 0.595 | 0.795 | 0.701 |
| V1 | 0.641 | 0.519 | 7.31 | 0.780 | 0.727 | 0.649 | 0.552 | 0.546 | 0.836 | 0.737 |
| B2 | 0.475 | 0.278 | 9.45 | 0.794 | 0.733 | 0.607 | 0.441 | 0.450 | 0.760 | 0.585 |
| B1 | 0.566 | 0.358 | 8.26 | 0.827 | 0.792 | 0.531 | 0.384 | 0.401 | 0.615 | 0.504 |
| V3 | 0.440 | 0.326 | 9.37 | 0.765 | 0.735 | 0.511 | 0.440 | 0.435 | 0.761 | 0.671 |
| V2_frozen | 0.654 | 0.510 | 6.82 | 0.698 | 0.728 | 0.662 | 0.595 | 0.597 | 0.800 | 0.706 |
| V1_live | 0.640 | 0.515 | 7.40 | 0.777 | 0.708 | 0.655 | 0.552 | 0.547 | 0.836 | 0.739 |
| V1_full | 0.680 | 0.557 | 6.86 | 0.738 | 0.729 | 0.695 | 0.581 | 0.574 | 0.862 | 0.769 |
| V2_full | 0.719 | 0.575 | 6.06 | 0.677 | 0.690 | 0.708 | 0.636 | 0.635 | 0.808 | 0.714 |

Switch test by switch time: post-switch J / failure-penalized time in seconds, averaging the two directions equally per seed and then averaging seeds. Each time conditions on episodes still alive at that switch; the remaining horizon for a failure also varies with switch time.

| condition | 0.5 s | 1.0 s | 1.5 s | 2.0 s |
|---|---|---|---|---|
| V2 | 0.653 / 7.48 | 0.665 / 6.74 | 0.658 / 6.52 | 0.634 / 6.80 |
| V1 | 0.642 / 7.86 | 0.651 / 7.28 | 0.650 / 6.94 | 0.621 / 7.14 |
| B2 | 0.465 / 10.31 | 0.481 / 9.57 | 0.485 / 9.06 | 0.470 / 8.88 |
| B1 | 0.540 / 9.24 | 0.565 / 8.45 | 0.581 / 7.83 | 0.577 / 7.50 |

Switch test by direction: post-switch J / failure-penalized time in seconds, averaging switch times equally per seed and then averaging seeds. Plain refers to the F33 evader for V2, V1 and B2, and the F25 evader for B1; the other evader is the F27 final evader.

| condition | F27 → Plain / F25 | Plain / F25 → F27 |
|---|---|---|
| V2 | 0.735 / 5.68 | 0.570 / 8.09 |
| V1 | 0.757 / 6.00 | 0.525 / 8.61 |
| B2 | 0.463 / 9.36 | 0.488 / 9.55 |
| B1 | 0.651 / 6.97 | 0.480 / 9.54 |

Against AMSPBH stage-23 evaders, mean evader outcome flag rates over the two other-seed opponents and then the three pursuer seeds:

| condition | evader exit | evader crash |
|---|---:|---:|
| V2 | 0.083 | 0.011 |
| V1 | 0.085 | 0.015 |
| B2 | 0.154 | 0.022 |
| B1 | 0.099 | 0.012 |

Outcome flags can co-occur; J counts the union of capture, evader exit and evader crash, not the sum of their rates.

Against Estimator w/ RLS stage-23 evaders: J / capture / timeout / pursuer exit or crash (summed) rates, equally averaged over the two other-seed opponents per pursuer seed and then over pursuer seeds. These F36 evaders use plain observations, but trained against pursuers with the estimator and RLS.

| condition | mean | seed 0 | seed 100 | seed 200 |
|---|---|---|---|---|
| V2 | 0.452 / 0.292 / 0.293 / 0.257 | 0.648 / 0.559 / 0.033 / 0.321 | 0.441 / 0.277 / 0.382 / 0.179 | 0.266 / 0.038 / 0.464 / 0.271 |
| V1 | 0.252 / 0.147 / 0.370 / 0.379 | 0.249 / 0.183 / 0.106 / 0.647 | 0.220 / 0.090 / 0.702 / 0.079 | 0.288 / 0.168 / 0.303 / 0.412 |
| B2 | 0.253 / 0.139 / 0.305 / 0.444 | 0.362 / 0.275 / 0.033 / 0.608 | 0.214 / 0.080 / 0.451 / 0.338 | 0.184 / 0.061 / 0.431 / 0.386 |
| B1 | 0.246 / 0.093 / 0.368 / 0.388 | 0.208 / 0.113 / 0.199 / 0.594 | 0.318 / 0.109 / 0.411 / 0.275 | 0.212 / 0.057 / 0.495 / 0.294 |

J against stage-23 evaders by source family (the two other-seed evaders per family, then mean of 3 pursuer seeds; same opponents for every pursuer of a seed):

| pursuer | F36 (Est. w/ RLS) | F35 (Est. w/o RLS) | F33 (Plain) | F25 (AMSPBH) |
|---|---|---|---|---|
| V2 | 0.452 | 0.494 | 0.771 | 0.795 |
| V1 | 0.252 | 0.395 | 0.824 | 0.836 |
| B2 | 0.253 | 0.292 | 0.599 | 0.760 |
| B1 | 0.246 | 0.317 | 0.533 | 0.615 |

In-campaign: each campaign's final stage-24 pursuer against its own campaign's evaders by evader stage (from `db/matchups.json`; mean of 3 seeds; the evader sets differ by campaign, so this is not a cross-campaign test). J / capture / timeout:

| condition | stage 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 J | 0.95 | 0.99 | 0.99 | 0.97 | 0.93 | 0.88 | 0.80 | 0.67 | 0.62 | 0.57 | 0.43 | 0.39 |
| V1 J | 0.95 | 0.94 | 0.99 | 0.97 | 0.96 | 0.91 | 0.93 | 0.90 | 0.86 | 0.67 | 0.54 | 0.38 |
| B2 J | 0.98 | 0.96 | 0.97 | 0.94 | 0.95 | 0.88 | 0.91 | 0.89 | 0.87 | 0.75 | 0.67 | 0.57 |
| B1 J | 0.95 | 0.99 | 0.99 | 0.98 | 0.98 | 0.98 | 0.96 | 0.97 | 0.91 | 0.90 | 0.90 | 0.51 |
| V2 capture | 0.72 | 0.98 | 0.98 | 0.93 | 0.88 | 0.74 | 0.62 | 0.56 | 0.51 | 0.35 | 0.29 | 0.29 |
| V1 capture | 0.73 | 0.82 | 0.98 | 0.90 | 0.90 | 0.86 | 0.87 | 0.83 | 0.76 | 0.55 | 0.43 | 0.30 |
| B2 capture | 0.82 | 0.86 | 0.88 | 0.79 | 0.83 | 0.81 | 0.88 | 0.84 | 0.81 | 0.67 | 0.56 | 0.43 |
| B1 capture | 0.49 | 0.95 | 0.97 | 0.95 | 0.96 | 0.97 | 0.91 | 0.95 | 0.83 | 0.82 | 0.83 | 0.43 |
| V2 timeout | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.08 | 0.26 | 0.30 | 0.35 | 0.47 | 0.50 |
| V1 timeout | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.04 | 0.08 | 0.26 | 0.41 | 0.56 |
| B2 timeout | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.05 | 0.05 | 0.06 | 0.06 | 0.17 | 0.26 | 0.34 |
| B1 timeout | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.39 |

Paired contrasts, mean over seeds; * = same sign on all three seeds.

| contrast | post-switch J | post-switch capture | failure-penalized time (s) | exploitability, thesis-rule exploiter | exploitability, Roncero-rule exploiter | final-set J | cross-bank J | common-bank J | J vs AMSPBH evaders | capture vs AMSPBH evaders |
|---|---|---|---|---|---|---|---|---|---|---|
| V2 - B2 | +0.177* | +0.231* | -2.57* | -0.103 | -0.018 | +0.055 | +0.153* | +0.145* | +0.035 | +0.116* |
| V1 - B2 | +0.166* | +0.242* | -2.15* | -0.015 | -0.006 | +0.042 | +0.111* | +0.096* | +0.076 | +0.152 |
| V2 - V1 | +0.011 | -0.010 | -0.42 | -0.088* | -0.012 | +0.013 | +0.041 | +0.049 | -0.041 | -0.035 |
| B2 - B1 | -0.090* | -0.080 | +1.20* | -0.032 | -0.059 | +0.076 | +0.057 | +0.049 | +0.146* | +0.081 |
| V2 - B1 | +0.087 | +0.151* | -1.37* | -0.135 | -0.077 | +0.131* | +0.210* | +0.194* | +0.180* | +0.197* |
| V1 - B1 | +0.076* | +0.161* | -0.95* | -0.047 | -0.065 | +0.118* | +0.168* | +0.145* | +0.222* | +0.233* |
| V3 - V1 | -0.201 | -0.193 | +2.06 | -0.015 | +0.007 | -0.138* | -0.112* | -0.111 | -0.075* | -0.066 |
| V2 - V2_frozen | -0.001 | -0.002 | +0.07 | -0.006 | -0.013 | -0.000 | -0.001 | -0.002 | -0.005 | -0.004 |
| V1_live - V1 | -0.001 | -0.004 | +0.10* | -0.003 | -0.019 | +0.005 | +0.000 | +0.001 | -0.000 | +0.002 |
| V1_full - V1 | +0.039* | +0.038 | -0.45 | -0.042 | +0.001 | +0.045* | +0.029* | +0.028* | +0.026 | +0.032 |
| V2_full - V2 | +0.066* | +0.067* | -0.83* | -0.015 | -0.025* | +0.046* | +0.042* | +0.039* | +0.013* | +0.013* |

Outcome shares (pursuer view; capture / evader crash / evader exit / pursuer crash / pursuer exit / timeout):

| condition | vs thesis-rule exploiter | common bank |
|---|---|---|
| V2 | 0.122 / 0.002 / 0.185 / 0.002 / 0.221 / 0.471 | 0.482 / 0.015 / 0.099 / 0.050 / 0.226 / 0.134 |
| V1 | 0.052 / 0.005 / 0.164 / 0.002 / 0.211 / 0.568 | 0.440 / 0.015 / 0.092 / 0.033 / 0.240 / 0.186 |
| B2 | 0.094 / 0.005 / 0.107 / 0.021 / 0.154 / 0.621 | 0.297 / 0.020 / 0.134 / 0.022 / 0.297 / 0.234 |
| B1 | 0.042 / 0.005 / 0.126 / 0.001 / 0.220 / 0.608 | 0.254 / 0.015 / 0.132 / 0.022 / 0.290 / 0.290 |
| V3 | 0.121 / 0.010 / 0.105 / 0.003 / 0.030 / 0.732 | 0.326 / 0.014 / 0.096 / 0.047 / 0.257 / 0.266 |

Cross bank by evader family (stage 23; own campaign excluded, so a pursuer meets its own family's other two seeds):

| pursuer | F25 (AMSPBH) | F33 (Plain) | F35 (Est. w/o RLS) | F39 (GRU) | F36 (Est. w/ RLS) |
|---|---|---|---|---|---|
| V2 | 0.799 | 0.768 | 0.452 | 0.450 | 0.452 |
| V1 | 0.826 | 0.819 | 0.395 | 0.423 | 0.246 |
| B2 | 0.752 | 0.599 | 0.279 | 0.361 | 0.268 |
| B1 | 0.615 | 0.570 | 0.303 | 0.268 | 0.242 |
| V3 | 0.762 | 0.592 | 0.267 | 0.346 | 0.203 |
| V2_frozen | 0.804 | 0.760 | 0.459 | 0.446 | 0.463 |
| V1_live | 0.823 | 0.805 | 0.393 | 0.432 | 0.255 |
| V1_full | 0.850 | 0.844 | 0.417 | 0.470 | 0.269 |
| V2_full | 0.815 | 0.816 | 0.513 | 0.511 | 0.467 |

In-training estimator error (`adapt_pred_err`, last 10 logged values per pursuer stage, mean of 3 seeds; from `posthoc.json`):

| arm | P0 | P2 | P4 | P6 | P8 | P10 | P12 | P14 | P16 | P18 | P20 | P22 | P24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V1 | 0.311 | 0.151 | 0.165 | 0.168 | 0.195 | 0.238 | 0.237 | 0.244 | 0.252 | 0.276 | 0.313 | 0.289 | 0.290 |
| V2 | 0.261 | 0.135 | 0.131 | 0.156 | 0.197 | 0.240 | 0.248 | 0.263 | 0.248 | 0.254 | 0.245 | 0.265 | 0.276 |
| V3 | 0.309 | 0.122 | 0.131 | 0.119 | 0.170 | 0.208 | 0.225 | 0.200 | 0.205 | 0.203 | 0.189 | 0.178 | 0.179 |

**Reading.**
- Stage-23-only pools keep every ranking of F37's stages-23/25 pools: Estimator w/ RLS > Estimator w/o RLS > Plain > AMSPBH on final set, cross bank and common bank.
- Both estimator arms beat Plain on the common bank on all three seeds (+0.145 with RLS, +0.096 without) and are 2.2-2.6 s faster after the switch (all seeds). V2 - V1 is +0.049 on the common bank but mixed across seeds; its only same-sign difference is thesis-rule exploitability (-0.088).
- Every thesis-rule pursuer beats the AMSPBH pursuer against AMSPBH's own evaders (J +0.146 to +0.222), each on all three seeds.
- The new common bank differs from `posthoc.md` §6 (pairwise families of neither arm): there V2 - V1 was -0.014; the sign depends on which families enter, so V2 vs V1 on generalisation is a tie.


<a id="f37-apf"></a>

### F37 amendment 3: APF evader (2026-12-09 KST; 27 evaluations; post-hoc, no predictions)

Every F37 condition's stage-24 pursuer against Sanchez Roncero et al.'s APF evader (scripted `apf_evader`; tracked without velocity feed-forward and at a constant heading, see [plan F37 amendment 3](RESEARCH_PLAN.md#f37)). F37's pool-job setup, 36,187-60,003 episodes per evaluation. Source: `F37_final_eval/evals/{cond}_s{seed}_apf.json`, aggregated in `final_results/final_results.json`. Mean of 3 seeds; outcome shares can co-occur.

| condition | J | capture | evader crash | evader exit | pursuer crash | pursuer exit | timeout |
|---|---|---|---|---|---|---|---|
| V2 | 0.955 | 0.794 | 0.105 | 0.058 | 0.036 | 0.012 | 0.000 |
| V1 | 0.957 | 0.758 | 0.125 | 0.077 | 0.026 | 0.009 | 0.009 |
| B2 | 0.962 | 0.729 | 0.140 | 0.096 | 0.024 | 0.015 | 0.001 |
| B1 | 0.976 | 0.795 | 0.114 | 0.068 | 0.017 | 0.007 | 0.001 |
| V3 | 0.937 | 0.741 | 0.123 | 0.076 | 0.034 | 0.011 | 0.021 |
| V2_frozen | 0.943 | 0.767 | 0.111 | 0.068 | 0.042 | 0.011 | 0.006 |
| V1_live | 0.966 | 0.785 | 0.118 | 0.066 | 0.025 | 0.011 | 0.000 |
| V1_full | 0.954 | 0.746 | 0.128 | 0.082 | 0.029 | 0.009 | 0.010 |
| V2_full | 0.952 | 0.789 | 0.105 | 0.059 | 0.037 | 0.013 | 0.000 |

Paired contrasts (* = same sign on all three seeds):

| contrast | J | capture |
|---|---|---|
| V2 - B2 | -0.008 | +0.065 |
| V1 - B2 | -0.005 | +0.029 |
| V2 - V1 | -0.003 | +0.036* |
| B2 - B1 | -0.013 | -0.066* |
| V2 - B1 | -0.021* | -0.001 |
| V1 - B1 | -0.018* | -0.037* |
| V3 - V1 | -0.020* | -0.017* |
| V2 - V2_frozen | +0.011* | +0.027* |
| V1_live - V1 | +0.009* | +0.027* |
| V1_full - V1 | -0.004* | -0.012* |
| V2_full - V2 | -0.003* | -0.004* |

**Reading.**
- The APF evader does not separate the variants: every pursuer neutralises it in 0.937-0.976 of episodes, and J differs by at most 0.021 between the four main variants. AMSPBH is highest (0.976; both estimator variants lower on all seeds, -0.018 / -0.021).
- On capture, Estimator w/ RLS (0.794) and AMSPBH (0.795) are level; Estimator w/o RLS is 0.036 below Estimator w/ RLS (all seeds) and Plain 0.066 below AMSPBH (all seeds).
- The evader still fails on its own in 0.16-0.24 of episodes (crash + exit), close to the tuned scripted flee evader in the smoke tests, so capture is the more informative measure here.
- Scripted evaders are easy for every learned pursuer; the variant differences of F37 appear only against learned evaders.

<a id="f37-uniform"></a>

### F37 amendment 4: uniform opponent sampling on the full protocol (2026-12-10 13:48-16:48 KST; 3 seeds; one registered prediction)

V2_uniform = the stage-24 pursuers of the D4 γ = 1.0 campaigns `thesis-D4-hedge-g10-s{0,100,200}`: F36's setup (estimator, live RLS) with uniform opponent sampling on both roles instead of Hedge γ = 0.7. It was evaluated exactly as V2 (RLS live): its own thesis-rule and Roncero-rule exploiters (100M frames), the switch test with V2's partners, fixed controls, the **legacy F37 cross bank**, final set, **legacy F37 common bank** and APF evader; 69 jobs, 3,818-61,660 episodes per matchup ([plan F37 amendment 4](RESEARCH_PLAN.md#f37)). Generalisation pools use stage-23 evaders as in the [stage-23 re-analysis](#final-s23). The final set and legacy common bank are the same evaders for V2 and V2_uniform. The legacy cross bank is not: V2_uniform's also holds its own seed's F36 campaign, which V2 skips as its own (15 vs 14 campaigns). Source: `F37_final_eval/{evals,exploiters}/V2_uniform_*`, aggregated in `final_results/final_results.json`; driver `exps/f37_uniform_eval.py`. No other condition's number changed.

| measure | V2 (Hedge γ 0.7) | V2_uniform (γ 1.0) | V2_uniform − V2 | per seed s0 / s100 / s200 |
|---|---|---|---|---|
| post-switch J ↑ | 0.652 | 0.817 | +0.164* | +0.273 / +0.160 / +0.059 |
| post-switch capture ↑ | 0.509 | 0.740 | +0.231* | +0.337 / +0.171 / +0.186 |
| failure-penalized time (s) ↓ | 6.885 | 4.320 | −2.564* | −3.196 / −2.793 / −1.704 |
| exploitability, thesis-rule exploiter ↓ | 0.692 | 0.737 | +0.045 | −0.157 / +0.015 / +0.277 |
| exploitability, Roncero-rule exploiter ↓ | 0.715 | 0.716 | +0.001 | −0.240 / +0.117 / +0.127 |
| final set J ↑ | 0.662 | 0.771 | +0.109* | +0.152 / +0.147 / +0.026 |
| legacy cross bank J ↑ | 0.594 | 0.673 | +0.079* | +0.035 / +0.146 / +0.057 |
| **legacy common bank J ↑ (registered)** | 0.595 | 0.679 | **+0.083*** | +0.056 / +0.137 / +0.057 |
| J vs AMSPBH evaders ↑ | 0.795 | 0.797 | +0.002 | +0.084 / −0.021 / −0.058 |
| J vs Estimator w/ RLS evaders ↑ | 0.452 | 0.419 | −0.033 | −0.205 / +0.060 / +0.046 |
| J vs APF evader ↑ | 0.955 | 0.957 | +0.002 | +0.020 / −0.004 / −0.008 |

\* same sign on all three seeds.

Outcome shares (mean of 3 seeds; flags can co-occur):

| pool | pursuer | capture | evader exit | pursuer exit | pursuer crash | timeout |
|---|---|---|---|---|---|---|
| legacy common bank | V2 | 0.482 | 0.099 | 0.226 | 0.050 | 0.134 |
| legacy common bank | V2_uniform | 0.598 | 0.064 | 0.257 | 0.029 | 0.039 |
| thesis-rule exploiter | V2 | 0.122 | 0.185 | 0.221 | 0.002 | 0.471 |
| thesis-rule exploiter | V2_uniform | 0.135 | 0.125 | 0.544 | 0.002 | 0.195 |

**Prediction (registered before any V2_uniform F37 data): V2_uniform − V2 > 0 on legacy common-bank J on all three seeds. Held** (+0.056 / +0.137 / +0.057, mean +0.083).

**Reading.**
- Uniform sampling gives a better pursuer on every J measure against learned evaders except the hardest family. Post-switch J, failure-penalized time, final set, legacy cross bank and legacy common bank all improve on all three seeds. The post-switch gain (+0.164) is about the size of the estimator's gain over Plain (V2 − B2 +0.177, [stage-23 re-analysis](#final-s23)); the legacy common-bank gain (+0.083) is about half of it (+0.145).
- The gain comes from more captures and fewer timeouts: on the legacy common bank capture rises 0.482 → 0.598 and timeouts fall 0.134 → 0.039, while pursuer exits rise slightly (0.226 → 0.257).
- It is not less exploitable. Exploitability changes sign across seeds under both exploiter rules: seed 0 is much harder to exploit (−0.157 / −0.240) and seed 200 much easier (+0.277 / +0.127). The thesis-rule exploiters beat the uniform pursuers mainly by drawing them out of the arena (pursuer exit 0.544 vs 0.221; seed 200 0.836), whereas V2's exploiters mainly survive to the time limit (timeout 0.471).
- Against the Estimator w/ RLS (F36) evaders, the hardest family, there is no gain (−0.033, mixed; seed 0 −0.205). Pursuer exit + crash against them is 0.516 vs 0.257, higher on all seeds. By legacy cross-bank family the change is F25 +0.027, F33 +0.155, F35 +0.090, F39 +0.235 and F36 −0.064 (F36 includes V2_uniform's own-seed campaign).
- AMSPBH evaders and the APF evader do not separate the two (|Δ| ≤ 0.002 in the mean, mixed signs).
- This confirms D4's screen on F37's tests: γ = 1.0 beats γ = 0.7 on closed-loop J. The cost is a more aggressive pursuer that exits more against evaders trained to exploit it.

**Head-to-head with F36 (post-hoc, 2026-12-11, no predictions).** Stage-24 pursuers against the other campaign's stage-23 evaders, all 3 x 3 seed pairs (RLS live for both pursuers; F37 pool-job setup, 5,303-17,674 episodes per matchup). Uniform pursuer vs F36 evaders is taken from V2_uniform's legacy cross bank; F36 pursuer vs uniform evaders was run for this (`exps/f37_cross_uniform.py`, `run.py --exp F37xu`, outputs `F37_final_eval/evals/V2_s{seed}_xuniform.json`). The reference row is V2's legacy cross bank (other-seed F36 evaders only, 6 pairs).

| pursuer | evaders (stage 23) | J [pursuer s0 / s100 / s200] | capture | pursuer exit | pursuer crash | timeout | evader exit |
|---|---|---|---|---|---|---|---|
| F36 (Hedge γ 0.7) | uniform campaigns | 0.400 [0.376 / 0.332 / 0.493] | 0.246 | 0.411 | 0.055 | 0.139 | 0.141 |
| uniform (γ 1.0) | F36 | 0.388 [0.380 / 0.504 / 0.281] | 0.291 | 0.530 | 0.015 | 0.070 | 0.083 |
| F36 (reference) | F36, other seeds | 0.452 [0.648 / 0.441 / 0.266] | 0.292 | 0.246 | 0.011 | 0.293 | 0.154 |

- Head to head the two campaigns are level: each pursuer neutralises the other campaign's final evaders in about 0.39-0.40 of episodes, with no consistent sign across seeds.
- The uniform campaigns' evaders are not weak opponents in general: F36's pursuers do slightly worse against them (0.400) than against F36's own other-seed evaders (0.452). The high in-campaign J of the uniform campaigns (p13 vs e12 0.75-0.95, § D4) is their pursuers beating their own lineage, not weak evaders.
- Both pursuers lose mainly by leaving the arena (exit 0.41 / 0.53), more than F36 against its own family (0.25), where it loses more to timeouts (0.29).

<a id="d5-uniform-v1-b2"></a>

## D5 uniform sampling for V1 and Plain (training 2026-12-11 to 12-12; evaluation complete 2026-12-12 15:17 KST; 3 seeds)

Estimator w/o RLS (V1, F35 setup) and Plain (B2, F33 setup), each trained with `hedge_gamma = 1.0` on both roles (uniform sampling) for 26 stages x 50M frames and seeds 0 / 100 / 200. Each final pursuer received the full F37 protocol: switch and fixed controls, thesis- and Roncero-rule exploiters, legacy cross/final pools, and APF evader (69 jobs per arm). The reported legacy F37 stage-23 cross/common pools use the same ten opponents per seed as the corresponding Hedge baseline. Values are means of three seeds; contrasts are paired by seed. The CIs below are 95% bootstrap intervals over three seed-level differences and are necessarily coarse. Source: [`D5_uniform_v1_b2/results.json`](D5_uniform_v1_b2/results.json) and `F37_final_eval/{evals,exploiters}/{V1,B2}_uniform_*`.

The registered predictions were that both uniform arms would improve common-bank J on all three seeds. **V1's prediction held; B2's did not.**

| measure | V1 (Hedge) | V1 uniform | uniform − Hedge (mean; s0 / s100 / s200) |
|---|---:|---:|---|
| Post-switch J ↑ | 0.641 | 0.691 | +0.050; +0.005 / +0.007 / +0.138* |
| Post-switch capture ↑ | 0.519 | 0.587 | +0.068; +0.008 / +0.055 / +0.140* |
| Failure-penalized time (s) ↓ | 7.306 | 6.268 | −1.039; −0.727 / −0.600 / −1.789* |
| Thesis-rule exploitability ↓ | 0.780 | 0.725 | −0.055; −0.123 / +0.160 / −0.202 |
| Roncero-rule exploitability ↓ | 0.727 | 0.716 | −0.011; −0.104 / +0.459 / −0.388 |
| Final-set J ↑ | 0.649 | 0.699 | +0.049; −0.016 / +0.075 / +0.089 |
| Legacy cross-bank J ↑ | 0.552 | 0.577 | +0.024; +0.019 / +0.033 / +0.021* |
| **Legacy common-bank J ↑ (registered)** | 0.546 | 0.584 | **+0.039 [0.018, 0.057]**; +0.040 / +0.057 / +0.018* |
| J vs AMSPBH evaders ↑ | 0.836 | 0.875 | +0.039; +0.093 / −0.057 / +0.081 |
| J vs Estimator w/ RLS evaders ↑ | 0.252 | 0.297 | +0.044; +0.110 / −0.129 / +0.152 |
| APF-evader J ↑ | 0.957 | 0.945 | −0.012; −0.036 / +0.001 / −0.001 |
| APF-evader capture ↑ | 0.758 | 0.763 | +0.005; −0.011 / +0.029 / −0.002 |

| measure | B2 (Hedge) | B2 uniform | uniform − Hedge (mean; s0 / s100 / s200) |
|---|---:|---:|---|
| Post-switch J ↑ | 0.475 | 0.485 | +0.010; −0.114 / +0.283 / −0.139 |
| Post-switch capture ↑ | 0.278 | 0.311 | +0.034; −0.162 / +0.256 / +0.008 |
| Failure-penalized time (s) ↓ | 9.454 | 9.095 | −0.359; +1.728 / −3.177 / +0.373 |
| Thesis-rule exploitability ↓ | 0.794 | 0.821 | +0.026; +0.231 / −0.083 / −0.069 |
| Roncero-rule exploitability ↓ | 0.733 | 0.880 | +0.147; +0.174 / −0.022 / +0.288 |
| Final-set J ↑ | 0.607 | 0.570 | −0.037; −0.071 / +0.003 / −0.044 |
| Legacy cross-bank J ↑ | 0.441 | 0.464 | +0.023; −0.036 / +0.088 / +0.016 |
| **Legacy common-bank J ↑ (registered)** | 0.450 | 0.462 | **+0.012 [−0.071, +0.125]**; −0.071 / +0.125 / −0.017 |
| J vs AMSPBH evaders ↑ | 0.760 | 0.690 | −0.070; −0.291 / +0.121 / −0.041 |
| J vs Estimator w/ RLS evaders ↑ | 0.253 | 0.369 | +0.116; −0.016 / +0.225 / +0.139 |
| APF-evader J ↑ | 0.962 | 0.970 | +0.008; +0.002 / +0.001 / +0.020* |
| APF-evader capture ↑ | 0.729 | 0.791 | +0.062; +0.004 / +0.008 / +0.174* |

*The difference has the same sign on all three seeds. Exploitability is `1 − J` against the fresh exploiter, so lower is better; all other contrasts are uniform minus Hedge on the named measure.*

Legacy common-bank outcome shares (capture / evader crash / evader exit / pursuer crash / pursuer exit / timeout; flags can co-occur):

| pursuer | Hedge | uniform |
|---|---|---|
| V1 | 0.440 / 0.015 / 0.092 / 0.033 / 0.240 / 0.186 | 0.482 / 0.023 / 0.080 / 0.042 / 0.282 / 0.098 |
| B2 | 0.297 / 0.020 / 0.134 / 0.022 / 0.297 / 0.234 | 0.340 / 0.015 / 0.108 / 0.029 / 0.389 / 0.124 |

**Interpretation.** Uniform sampling gave the fixed-estimator pursuer a modest but seed-consistent gain on the registered legacy common bank and legacy cross bank, plus better post-switch J and shorter failure-penalized time. Its exploitability changes are mixed, and the gain includes more pursuer exits as well as fewer timeouts. For Plain, legacy common-bank J is mixed across seeds; several other changes are also mixed, and exploitability is higher on average. Together with D4/F37's V2 result, uniform sampling is promising for some pursuer setups but is not a uniform improvement across arms. `*` marks a same-sign contrast on all seeds; this is descriptive three-seed evidence, not a population-level guarantee.

<a id="f37-uniform-banks"></a>

### F37 amendment 5: uniform-arm cross-variant and cross-seed banks (2026-12-13; 3 seeds; no cross-arm prediction)

Each uniform-trained stage-24 pursuer was evaluated on its arm-specific cross-variant and cross-seed banks as defined in [FINAL_RESULTS A.5](FINAL_RESULTS.md#a5-tests). There were 99 unique matchups: 81 cross-variant and 18 cross-seed. The 27 F25 cross-variant matchups were reused from validated F37 outputs; the other 72 matchups were newly evaluated in 36 resumable batch jobs. All 99 matchup records meet the 2,048-episode minimum; episode counts range from 3,539 to 75,064. The new evaluation uses the existing F37 settings (V7 rules, 4,096 environments, 1,500-step cutoff and pursuer seed + 1,000).

J is first averaged equally over each seed-specific source campaign, then over the three pursuer seeds. Cross-variant has nine source campaigns per pursuer; cross-seed has two. The bootstrap intervals below are over the three pursuer-seed means and are coarse at this sample size. Opponent banks differ by pursuer arm, so do not interpret between-arm differences as matched or causal contrasts. Source: `F37_final_eval/uniform_banks/results.json`; batch records: `F37_final_eval/evals/uvb_*`.

| uniform pursuer arm | bank | mean J [95% bootstrap CI] | J by pursuer seed 0 / 100 / 200 | mean capture | opponents per pursuer | episode range per matchup |
|---|---|---:|---|---:|---:|---:|
| Estimator w/ RLS (V2_uniform) | cross-variant | 0.848 [0.821, 0.862] | 0.860 / 0.862 / 0.821 | 0.779 | 9 | 4,899-75,064 |
| Estimator w/ RLS (V2_uniform) | cross-seed | 0.757 [0.597, 0.892] | 0.783 / 0.597 / 0.892 | 0.654 | 2 | 13,305-34,478 |
| Estimator w/o RLS (V1_uniform) | cross-variant | 0.735 [0.711, 0.781] | 0.712 / 0.781 / 0.711 | 0.623 | 9 | 3,917-56,812 |
| Estimator w/o RLS (V1_uniform) | cross-seed | 0.549 [0.350, 0.693] | 0.604 / 0.693 / 0.350 | 0.439 | 2 | 7,882-23,268 |
| Plain (B2_uniform) | cross-variant | 0.461 [0.423, 0.508] | 0.451 / 0.423 / 0.508 | 0.342 | 9 | 3,539-17,979 |
| Plain (B2_uniform) | cross-seed | 0.634 [0.538, 0.817] | 0.548 / 0.817 / 0.538 | 0.507 | 2 | 8,176-16,841 |

Outcome shares (mean of three pursuer seeds; capture / evader crash / evader exit / pursuer crash / pursuer exit / timeout; flags can co-occur):

| uniform pursuer arm | bank | outcome shares |
|---|---|---|
| Estimator w/ RLS (V2_uniform) | cross-variant | 0.779 / 0.016 / 0.054 / 0.028 / 0.119 / 0.008 |
| Estimator w/ RLS (V2_uniform) | cross-seed | 0.654 / 0.013 / 0.091 / 0.034 / 0.198 / 0.015 |
| Estimator w/o RLS (V1_uniform) | cross-variant | 0.623 / 0.023 / 0.089 / 0.049 / 0.177 / 0.046 |
| Estimator w/o RLS (V1_uniform) | cross-seed | 0.439 / 0.035 / 0.075 / 0.072 / 0.231 / 0.156 |
| Plain (B2_uniform) | cross-variant | 0.342 / 0.013 / 0.107 / 0.027 / 0.339 / 0.176 |
| Plain (B2_uniform) | cross-seed | 0.507 / 0.024 / 0.104 / 0.037 / 0.204 / 0.129 |

Per-seed, per-source-campaign J and outcome rates are in [`uniform_banks/results.json`](F37_final_eval/uniform_banks/results.json). **Reading.** Results are descriptive for each arm's own opponent bank. Cross-seed J varies notably across pursuer seeds, especially for the two-opponent banks. Since the sources differ across arms, these values do not establish that one pursuer variant is better than another; use the shared final set for matched cross-arm comparisons. The figure reports seed means and min-max whiskers, not confidence intervals.

<a id="f37-amendment-6"></a>

### F37 amendment 6: AMSPBH pursuer on the cross-variant and cross-seed banks (2026-12-13; 3 seeds; no cross-arm prediction)

The F25/AMSPBH stage-24 pursuer was evaluated on the two banks defined in [FINAL_RESULTS A.5](FINAL_RESULTS.md#a5-tests). Its cross-variant bank excludes its own F25 evaders and uses the nine stage-23 evaders from the three uniform-trained arms across all seeds. Its cross-seed bank uses the two F25 stage-23 evaders from the other seeds. This adds 33 unique B1 bank matchups: 27 new cross-variant matchups and 6 cross-seed matchups reused from completed F37 records. All 33 records meet the 2,048-episode minimum; episode counts range from 3,451 to 22,225 for cross-variant and 4,216 to 7,112 for cross-seed. The nine new cross-variant batches completed successfully on 2026-12-13 18:03 KST using the amendment 5 protocol.

J is averaged equally over the seed-specific source campaigns, then over the three pursuer seeds. Cross-variant has nine source campaigns per pursuer; cross-seed has two. Bootstrap intervals use 2,000 resamples over the three pursuer-seed means and are coarse at this sample size. These results are descriptive for B1's arm-specific banks; they are not matched cross-arm comparisons. Source: `F37_final_eval/uniform_banks/results.json`; new batch records: `F37_final_eval/evals/uvb_B1_*`.

| pursuer | bank | mean J [95% bootstrap CI] | J by pursuer seed 0 / 100 / 200 | mean capture | opponents per pursuer | episode range per matchup |
|---|---|---:|---|---:|---:|---:|
| AMSPBH (B1) | cross-variant | 0.455 [0.363, 0.535] | 0.363 / 0.535 / 0.466 | 0.271 | 9 | 3,451-22,225 |
| AMSPBH (B1) | cross-seed | 0.615 [0.581, 0.680] | 0.583 / 0.680 / 0.581 | 0.504 | 2 | 4,216-7,112 |

Outcome shares (mean of three pursuer seeds; capture / evader crash / evader exit / pursuer crash / pursuer exit / timeout; flags can co-occur):

| pursuer | bank | outcome shares |
|---|---|---|
| AMSPBH (B1) | cross-variant | 0.271 / 0.020 / 0.164 / 0.029 / 0.245 / 0.274 |
| AMSPBH (B1) | cross-seed | 0.504 / 0.012 / 0.099 / 0.024 / 0.236 / 0.128 |

All 132 registered bank matchups across amendments 5 and 6 are now complete: 99 from the three uniform-trained arms and 33 for AMSPBH. The B1 cross-variant source list contains all three uniform variants and no F25 source; the cross-seed records pair each B1 pursuer only with the other two F25 seeds.

<a id="d4"></a>

## D4 Hedge uniform-floor screen (training 2026-12-08 to 12-10 07:14, evaluation 2026-12-10 11:39 KST; 3 seeds, 0.10 m; screening, no predictions)

F36's setup (V7, MLP estimator with live RLS, Hedge on both roles, 26 stages x 50M) with the shared Hedge uniform floor γ ∈ {0.0, 0.3, 0.5, 0.7, 1.0}; sampling probability = (1 - γ) Hedge + γ uniform, so γ = 1.0 is uniform sampling over the pool for both roles. F36 is the γ = 0.7 arm; 12 new campaigns `thesis-D4-hedge-g{00,03,05,10}-s{0,100,200}`. Each stage-24 pursuer (RLS live) faced the same 12 evaders: F25 and F33, seeds 0/100/200, stages 23 and 25 (180 matchups, 3,088-16,965 episodes each). Family J = mean over its 6 evaders; common bank = mean of the two families. Source: `D4_hedge_uniform_floor/{results.json,summary.md}`.

**Evaluation fix (2026-12-10).** The first evaluation pass (07:14) launched the pursuers without their estimator overrides; the 31-input checkpoints failed to load, so no result was produced. The driver now passes F36's estimator settings with live RLS (as F37 evaluates V2), and lanes skip jobs another lane holds. Failed log kept as `evals/g00/s0_batch00_log_failed_noestimator_20261210.txt`.

| γ | F25 bank J | F33 bank J | common-bank J [s0 / s100 / s200] | common − F36 per seed | in-campaign P24 vs E23 J | capture | pursuer exit | timeout |
|---|---|---|---|---|---|---|---|---|
| 0.0 (Hedge only) | 0.583 | 0.603 | 0.593 [0.789 / 0.644 / 0.346] | +0.061 / -0.150 / -0.426 | 0.677 | 0.410 | 0.189 | 0.201 |
| 0.3 | 0.770 | 0.570 | 0.670 [0.692 / 0.698 / 0.621] | -0.036 / -0.095 / -0.151 | 0.361 | 0.496 | 0.172 | 0.093 |
| 0.5 | 0.806 | 0.693 | 0.749 [0.725 / 0.743 / 0.780] | -0.003 / -0.050 / +0.008 | 0.357 | 0.608 | 0.163 | 0.042 |
| 0.7 (F36) | 0.780 | 0.749 | 0.765 [0.728 / 0.794 / 0.772] | 0 | 0.388 | 0.651 | 0.143 | 0.048 |
| 1.0 (uniform) | **0.825** | **0.914** | **0.870** [0.897 / 0.887 / 0.824] | +0.169 / +0.093 / +0.053 | 0.856 | **0.804** | **0.110** | 0.001 |

Capture, pursuer exit and timeout are means over all 12 matchups x 3 seeds.

**Reading.**
- Common-bank J rises with the floor, and uniform sampling (γ = 1.0) is best: +0.105 over F36, higher on all three seeds. The gain is in captures (0.651 -> 0.804), with fewer pursuer exits and almost no timeouts, not in evader self-failures.
- Pure Hedge (γ = 0.0) is unstable: seed 200 collapses (common bank 0.346, in-campaign J 0.08).
- With uniform sampling the pursuer beats its own latest evader in 0.75-0.95 of episodes (in-campaign P24 vs E23), against 0.11-0.49 for γ 0.3-0.7 (except F36 s0, 0.865): the uniform campaigns' evaders are weaker against their own pursuers. (2026-12-11: they are not weak against F36's pursuers, J 0.400; see [head-to-head](#f37-uniform).)
- The bank holds plain-observation F25 / F33 evaders only. This is a screen; γ = 1.0 is evaluated on the full F37 protocol in [F37 amendment 4](#f37-uniform).

<a id="f36-matrix-posthoc"></a>

## F36 win matrix, movement and cross-play post-hoc (added 2026-12-07; 3 seeds)

**Scope.** These are descriptive analyses of F36 seeds 0 / 100 / 200, added after the original F37 report. Outcome percentages pool raw episode counts across the three seeds. They are event rates, not mutually exclusive shares: multiple flags can occur in an episode, so a row may sum above 100%. The full matrix uses every available RL pursuer for each evader stage; because P0 was not evaluated against E1, that row has 12 rather than 13 pursuer stages per seed. The two adjacent-stage views are different matchups: E_k vs P_(k-1) and P_k vs E_(k-1). Sources: the F36 `db/{pursuer_pool,evader_pool,matchups}.json` files and training logs.

Outcome columns are capture / pursuer OOB / pursuer crash / timeout / evader OOB / evader crash.

### All RL pursuers vs each evader stage

| Evader | Episodes | Capture | P OOB | P crash | Timeout | E OOB | E crash |
|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 641,571 | 80.0% | 2.4% | 0.4% | 0.0% | 17.4% | 0.5% |
| E3 | 523,813 | 91.4% | 0.6% | 0.4% | 6.2% | 1.3% | 0.2% |
| E5 | 438,063 | 90.2% | 0.6% | 0.5% | 6.9% | 1.6% | 0.2% |
| E7 | 309,612 | 82.5% | 5.0% | 2.0% | 6.3% | 3.7% | 0.8% |
| E9 | 233,092 | 75.7% | 8.7% | 2.3% | 8.3% | 4.3% | 1.0% |
| E11 | 172,522 | 65.0% | 12.7% | 2.6% | 10.4% | 8.5% | 1.3% |
| E13 | 103,656 | 41.7% | 21.1% | 2.1% | 19.4% | 14.9% | 1.2% |
| E15 | 77,308 | 24.5% | 26.1% | 1.1% | 37.3% | 10.5% | 0.9% |
| E17 | 70,560 | 19.6% | 29.0% | 1.0% | 38.8% | 11.0% | 0.9% |
| E19 | 67,411 | 14.3% | 33.9% | 0.6% | 35.4% | 15.5% | 0.6% |
| E21 | 65,269 | 12.4% | 39.4% | 0.4% | 34.0% | 13.5% | 0.5% |
| E23 | 56,336 | 10.5% | 39.1% | 0.6% | 40.1% | 9.4% | 0.5% |
| E25 | 50,689 | 5.0% | 43.3% | 0.5% | 40.5% | 10.4% | 0.5% |

### The newest evader vs its immediately previous pursuer (E_k vs P_(k-1))

E1 has no P0 matchup in the recorded matrix; it was evaluated against scripted pursuers. Percentages below are pooled across the three seed-specific matchups.

| Matchup | Episodes | Capture | P OOB | P crash | Timeout | E OOB | E crash |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 vs P2 | 19,154 | 12.6% | 1.2% | 0.6% | 79.6% | 5.9% | 0.2% |
| E5 vs P4 | 13,255 | 15.2% | 6.4% | 1.3% | 68.3% | 7.4% | 1.5% |
| E7 vs P6 | 24,087 | 55.7% | 23.9% | 11.2% | 1.3% | 6.2% | 2.5% |
| E9 vs P8 | 19,140 | 59.2% | 20.5% | 3.9% | 9.6% | 5.7% | 1.7% |
| E11 vs P10 | 18,570 | 72.1% | 9.9% | 2.4% | 5.6% | 9.3% | 1.4% |
| E13 vs P12 | 8,954 | 34.8% | 25.8% | 1.6% | 17.1% | 20.4% | 1.1% |
| E15 vs P14 | 7,373 | 10.7% | 50.0% | 1.1% | 26.6% | 10.9% | 1.1% |
| E17 vs P16 | 4,614 | 10.4% | 16.4% | 1.6% | 57.7% | 13.4% | 0.7% |
| E19 vs P18 | 4,167 | 6.1% | 12.1% | 0.4% | 57.9% | 23.1% | 0.5% |
| E21 vs P20 | 3,764 | 4.4% | 10.9% | 0.2% | 60.7% | 23.5% | 0.3% |
| E23 vs P22 | 3,833 | 7.0% | 28.8% | 0.4% | 53.9% | 9.9% | 0.2% |
| E25 vs P24 | 3,474 | 6.9% | 27.1% | 0.2% | 54.5% | 11.1% | 0.3% |

### Each pursuer vs the evader from the preceding generation (P_k vs E_(k-1))

| Matchup | Episodes | Capture | P OOB | P crash | Timeout | E OOB | E crash |
|---|---:|---:|---:|---:|---:|---:|---:|
| P2 vs E1 | 207,874 | 82.4% | 1.4% | 0.6% | 0.0% | 16.0% | 0.3% |
| P4 vs E3 | 93,454 | 96.8% | 0.9% | 0.5% | 0.0% | 1.6% | 0.4% |
| P6 vs E5 | 78,564 | 97.9% | 0.2% | 0.7% | 0.0% | 0.8% | 0.4% |
| P8 vs E7 | 46,246 | 94.2% | 1.9% | 1.3% | 0.0% | 2.2% | 0.6% |
| P10 vs E9 | 34,046 | 92.5% | 2.9% | 1.2% | 0.0% | 2.9% | 0.8% |
| P12 vs E11 | 21,105 | 83.4% | 5.3% | 1.5% | 1.2% | 7.8% | 1.2% |
| P14 vs E13 | 10,736 | 66.2% | 11.4% | 1.6% | 6.2% | 13.8% | 1.3% |
| P16 vs E15 | 5,666 | 29.8% | 15.5% | 1.3% | 40.1% | 12.7% | 0.8% |
| P18 vs E17 | 4,789 | 20.4% | 8.2% | 1.9% | 50.3% | 17.7% | 1.7% |
| P20 vs E19 | 4,124 | 7.9% | 8.5% | 0.4% | 59.5% | 23.4% | 0.5% |
| P22 vs E21 | 5,770 | 44.4% | 12.2% | 0.3% | 28.3% | 15.2% | 0.2% |
| P24 vs E23 | 6,077 | 53.9% | 12.2% | 0.2% | 26.6% | 7.2% | 0.1% |

### E25 vs every pursuer stage

This is the seed-pooled stage-25 matchup table requested separately; it complements, rather than replaces, the all-stage matrix.

| Matchup | Episodes | Capture | P OOB | P crash | Timeout | E OOB | E crash |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 vs E25 | 6,374 | 0.4% | 83.4% | 0.4% | 12.9% | 2.9% | 0.1% |
| P2 vs E25 | 3,545 | 2.0% | 39.5% | 0.4% | 49.8% | 8.0% | 0.3% |
| P4 vs E25 | 4,359 | 2.9% | 58.3% | 0.3% | 27.6% | 9.7% | 1.4% |
| P6 vs E25 | 3,991 | 6.7% | 48.9% | 0.8% | 31.5% | 11.9% | 0.8% |
| P8 vs E25 | 3,535 | 8.3% | 34.6% | 0.9% | 43.8% | 11.6% | 1.0% |
| P10 vs E25 | 3,859 | 9.9% | 38.1% | 1.1% | 34.5% | 15.7% | 1.2% |
| P12 vs E25 | 3,928 | 6.7% | 45.5% | 0.4% | 35.7% | 11.0% | 0.7% |
| P14 vs E25 | 4,802 | 4.5% | 57.2% | 0.3% | 27.8% | 10.3% | 0.3% |
| P16 vs E25 | 3,287 | 4.9% | 28.4% | 0.2% | 56.6% | 9.6% | 0.3% |
| P18 vs E25 | 3,211 | 6.9% | 18.8% | 0.5% | 58.7% | 15.0% | 0.2% |
| P20 vs E25 | 3,039 | 4.9% | 11.1% | 0.2% | 70.2% | 13.5% | 0.2% |
| P22 vs E25 | 3,285 | 3.3% | 20.6% | 0.4% | 63.9% | 11.6% | 0.3% |
| P24 vs E25 | 3,474 | 6.9% | 27.1% | 0.2% | 54.5% | 11.1% | 0.3% |

### Movement and the pursuer-OOB increase

Episode-weighted behavior descriptors pool every available RL pursuer matchup against each evader stage. `P speed` is the pursuer-subject descriptor; `toward alignment` is the negative of its `flee_cos`. The approach component is the product of those two stage means, a rough proxy rather than the exact mean radial closing speed. `E radius` is horizontal distance from the arena centre.

| Evader stage | P speed (m/s) | Toward alignment | Approx. approach component (m/s) | E speed (m/s) | E flee alignment | E radius (m) |
|---:|---:|---:|---:|---:|---:|---:|
| E1 | 1.150 | 0.640 | 0.736 | 1.016 | -0.107 | 1.071 |
| E3 | 1.378 | 0.699 | 0.963 | 0.927 | 0.012 | 1.175 |
| E5 | 1.407 | 0.735 | 1.033 | 0.788 | 0.092 | 1.211 |
| E7 | 1.559 | 0.717 | 1.117 | 0.982 | 0.330 | 1.338 |
| E9 | 1.665 | 0.710 | 1.182 | 1.149 | 0.368 | 1.327 |
| E11 | 1.709 | 0.702 | 1.200 | 1.307 | 0.411 | 1.345 |
| E13 | 1.680 | 0.691 | 1.161 | 1.475 | 0.494 | 1.367 |
| E15 | 1.725 | 0.710 | 1.225 | 1.619 | 0.519 | 1.395 |
| E17 | 1.697 | 0.704 | 1.196 | 1.571 | 0.542 | 1.420 |
| E19 | 1.710 | 0.708 | 1.211 | 1.572 | 0.545 | 1.466 |
| E21 | 1.667 | 0.703 | 1.171 | 1.511 | 0.535 | 1.474 |
| E23 | 1.647 | 0.697 | 1.148 | 1.506 | 0.539 | 1.434 |
| E25 | 1.670 | 0.704 | 1.176 | 1.530 | 0.559 | 1.426 |

- **Later evaders are harder, but the pursuer does not keep getting faster.** Pursuer speed rises from 1.15 m/s against E1 to about 1.7 m/s by E11 and then plateaus. Evader speed and flee alignment rise over the same period; mean radius increases more modestly. In the E25-vs-all-pursuers table, capture is only 0.4-9.9% and timeout / pursuer OOB dominate.
- **This does not show that evaders intentionally make the pursuer leave the arena.** The V7 reward gives no special reward for an opponent OOB: own OOB/crash is penalized, while opponent OOB/crash is terminal-neutral. A timeout has zero terminal reward for both roles; the evader does receive +1.25 per step of survival. The OOB trend can therefore be an indirect result of trajectories and pursuit control, not an explicit OOB bonus. The data are descriptive and do not identify a causal mechanism.
- **No timeout-specific pursuer penalty exists.** The pursuer does not receive a separate terminal penalty just because the evader survives to the time limit; the timeout terminal reward is zero. The evader's per-step survival reward continues until the episode ends.

### Opponent sampling and interpretation

F36 uses Hedge on both roles, with shared `gamma=0.7` and `eta=2`:

`p_i = gamma/N + (1 - gamma) * c_i^eta / sum_j(c_j^eta)`.

The pursuer's challenge is `c_i = 1 - J_i`; the evader's is `c_i = J_i`. The scripted bootstrap pools are uniform (four evaders at 25% for pursuer stage 0; two pursuers at 50% for evader stage 1); later pools are RL-only. Opponents are assigned per environment at stage start and remain fixed during the stage. `uniform_mix=1.0` is separate and affects the default sampler, not Hedge, so it does not make the F36 Hedge distribution uniform.

### F37 cross-play and exploitability

Family-split J from F37's cross bank (`F37_final_eval/posthoc.md` §5; final, the F39 rerun left it unchanged): per pursuer seed, the mean over the family's three source campaigns (equal weight) of J against their stage-23 / 25 evaders; then the mean over pursuer seeds. Corrected 2026-12-08: the F33-vs-F36 row previously read 0.294 [0.333 / 0.318 / 0.232], which does not match the evaluation files; the other rows differed only by rounding.

| Pursuer family | Evader family | Mean J | Seed 0 / 100 / 200 |
|---|---|---:|---|
| F36 | F25 | 0.780 | 0.742 / 0.826 / 0.772 |
| F33 | F25 | 0.722 | 0.793 / 0.699 / 0.674 |
| F25 | F36 | 0.255 | 0.214 / 0.287 / 0.264 |
| F25 | F33 | 0.542 | 0.486 / 0.647 / 0.492 |
| F33 | F36 | 0.266 | 0.332 / 0.278 / 0.188 |
| F33 | F33 | 0.545 | 0.648 / 0.429 / 0.557 |

- Late F36 evaders are harder than F33 evaders for both F25 pursuers (0.255 vs 0.542) and F33 pursuers (0.266 vs 0.545), on every pursuer seed. F36 pursuers score higher than F33 pursuers against F25 evaders on average (+0.058), but the seed direction is mixed; this is not a seed-consistent pursuer improvement.
- The V7-exploiter exploitability is 0.692 for F36 vs 0.794 for F33. The average favors F36, but the paired seed differences are mixed. Each pursuer faced one trained exploiter, so this is a finite-exploiter probe, not an optimal exploitability bound; both remain substantially exploitable.

### In-training estimator-error statistic by pursuer stage

The table averages the last 10 logged `train/stats.adapt_pred_err` values per seed at each pursuer stage, then takes an equal-weight mean across seeds. The statistic is a running per-environment EMA, not an offline validation metric.

| Pursuer stage | Seed 0 | Seed 100 | Seed 200 | Mean |
|---:|---:|---:|---:|---:|
| P0 | 0.278 | 0.252 | 0.253 | 0.261 |
| P2 | 0.147 | 0.131 | 0.128 | 0.135 |
| P4 | 0.133 | 0.129 | 0.132 | 0.131 |
| P6 | 0.156 | 0.158 | 0.154 | 0.156 |
| P8 | 0.188 | 0.210 | 0.191 | 0.197 |
| P10 | 0.240 | 0.254 | 0.228 | 0.240 |
| P12 | 0.238 | 0.255 | 0.251 | 0.248 |
| P14 | 0.267 | 0.264 | 0.256 | 0.263 |
| P16 | 0.231 | 0.249 | 0.263 | 0.248 |
| P18 | 0.237 | 0.247 | 0.278 | 0.254 |
| P20 | 0.235 | 0.235 | 0.264 | 0.245 |
| P22 | 0.321 | 0.226 | 0.249 | 0.265 |
| P24 | 0.366 | 0.223 | 0.239 | 0.276 |

The figure compares the estimator without RLS (F35) and with RLS (F36) at pursuer stages. Lines show the equal-weight mean across seeds and shaded bands show the seed min-max range (not confidence intervals).

![F35 and F36 estimator error by pursuer stage](F35_F36_estimator_error_by_stage.png)

**Definition.** F36 sets the adapter target to `dvel` and horizon `H=10`. When the delayed target becomes available, let `y = v_e(t+H) - v_e(t)` be the observed 10-control-step change in the evader's world velocity and `y_hat` the stored prediction made H steps earlier. The instantaneous prediction error is the Euclidean norm

`e_t = ||y - y_hat||_2` (m/s).

For each environment, the logged statistic updates only when that delayed target is valid:

`EMA_t = 0.8 * EMA_(t-1) + 0.2 * e_t`.

Thus it measures the magnitude of the 0.2-second-ahead velocity-change residual, in m/s. It is not directly an acceleration error, nor an offline held-out error.

<a id="audit-2026-11-10"></a>

## Appendix: code and results audit, 2026-11-10

(Merged here on 2026-12-01 from the former `AUDIT_2026-11-10.md`; content unchanged apart from heading levels. Statuses are as of 2026-11-10; later fixes are in the experiment sections and PROGRESS.md.)

Triggered by the F8c stage-cap bug. Four read-only reviews (Roncero rules + F8/F9; self-play eval/analysis F2-F8;
fixed-pool experiments + shared infrastructure; RESULTS.md numbers vs source files). Findings marked "verified" were
re-checked by hand before acting.

### Bugs that change results

| # | finding | affects | status |
|---|---|---|---|
| 1 | `f3_sampler_sp._policies` caps stages at 8; F8c / F9c reused it, so F8c evaluated pursuer stage 8 (not 24) and F8 evader stages 1-7 (verified from eval logs) | F8c (all numbers), F9c (not yet run) | fixed (`f8_roncero_sp.all_stages`); F8c outputs archived; F8c re-run queued; RESULTS.md marked |
| 2 | Roncero k_sm smoothness term computed in `_pre_sim_step`, which runs once per physics substep (2 per step): always 0 in the reward (verified) | both F8 campaigns, all Roncero-rules exploiters; not thesis-rules runs or F9 | fixed 19:25 (`roncero_reward.rate_jerk`, regression test); F8 re-run from scratch as `thesis-F8b-*` (user), then F8c |
| 3 | Frozen RL opponents get sensor noise when `include_noise=true` (opponent obs built with the agent's obs config; verified) | noisy conditions of A3b/c/d, F4 (training + eval), F4c, F5 noisy evals | open: user decision (fix + re-run noisy evals; F4 training as deviation) |
| 4 | D1b / D1c "train" differences mixed groups (D1 with v9/evader:s15, D1b/D1c without) (verified, recomputed) | D1b, D1c tables at 0.10 / 0.15 m | fixed in RESULTS.md (like-for-like; differences ~0.02-0.03 larger, conclusions unchanged) |

### Methodology

- Percentile bootstrap CI over 3-5 seeds is anti-conservative (nominal 95 % covers 0 under the null 76 % at n = 3,
  86 % at n = 5). Affects every "CI excludes 0 = supported" claim. Open: user decision (t-interval / exact sign-flip).
- Independent noise draws for the observation and the estimator / oracle inputs of the same quantity (A3b/c/d, F4, F5):
  estimator arms see two noisy copies. Open, with #3.
- Paired "other campaigns' evaders" sets differ in size between arms (F6/F6b vs F3, F7, F8 roncero vs hedge). Footnote.
- A1b `gap_closed` uses the seed-0 baseline (X4 uses the M0 seed mean); only in A1b summary.md, not RESULTS.md.

### RESULTS.md transcription / prose (fixed 11-10)

F1 range 0.82 -> 0.74-0.97 (+ reference row 5), F6b +0.011 -> +0.012, F2a CI bound, F3 per-seed rounding, X4 0.21 ->
0.20, X1 episode max, F7 cross-play pair order, D1c floor mass, exploitability "upper" -> "lower" bound at 0.15 m (F5,
F6), F8 exploiter "762 iterations" (39 / 41 logged updates), F8 post-hoc Vendi order and s1 late-evader diversity, X3
exploiters vs generalist seeds 3-4, F5 post-hoc capture / length / next-stage ranges, F1 "1 in 3-5" failure counts,
stale F2a "only intervention" claim. Not changed (minor, noted): A1a/A3a/A3d/A2a ratio wording, F5 prediction 2
wording (pre-registered metric set not re-checked), F2c v9-only vs whole-pool comparison.

### Cosmetic / latent (no reported number changes)

- `analyse_f8` header hard-coded the stage label; F8 metrics lacked `exploiter_roncero_pursuer_oob`; the 0.15 m re-score
  did not clear pursuer out-of-bounds for new captures in Roncero-rules evals: fixed 11-11 (labels from the evaluated
  checkpoints, new metric, `rescore(..., pursuer_oob_terminal=True)`), summary regenerated from the F8 re-run.
- `f8_transitivity.py` shared-space Vendi now compares equal evader counts (F8 as E1-7 and E19-25): fixed 11-11.
- F9 summary: reference cells for other_f9 used F8's other_f8 (fixed); pre-registered measure (a) now printed (fixed).
- `rescore_all.py` reuses an existing mirror without refreshing it; cross-experiment reads need all inputs re-scored in
  the same invocation.
- Time stats in half-seconds (`sim.dt` instead of `sim.dt x substeps`) in `time_to_capture` / classic eval; terminal
  stats snapshot one step stale; motor effort double-counted on reset steps; checkpoint loading falls back to
  `strict=False`; `rl_policies` silently skips missing checkpoints; `f5_outcomes.ARMS` lacks seed 300.
- `use_time_encoding` feeds only the unused `state` key: no network sees time.
- Checked clean: final-policy selection in every other experiment (all eval logs), campaign seeds, opponent ids,
  stage-1 exclusion, train/test split, sampler maths, outcome classification, transitivity / Vendi maths.
