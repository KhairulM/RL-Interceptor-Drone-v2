# D6 uniform GRU + RLS

Three seeds; live RLS; thrust ratio 1.0.

| Metric | Mean [95% seed bootstrap CI] | s0 | s100 | s200 |
|---|---:|---:|---:|---:|
| post_switch_j | 0.6780 [0.6288, 0.7629] | 0.7629 | 0.6422 | 0.6288 |
| failure_penalized_time_s | 6.3435 [5.1633, 7.8571] | 5.1633 | 6.0102 | 7.8571 |
| exploitability_thesis | 0.8890 [0.8520, 0.9629] | 0.8520 | 0.9629 | 0.8520 |
| exploitability_roncero | 0.6728 [0.4542, 0.8586] | 0.4542 | 0.8586 | 0.7056 |
| final_j | 0.6477 [0.5572, 0.7710] | 0.7710 | 0.5572 | 0.6150 |
| cross_j | 0.5497 [0.4650, 0.5938] | 0.5938 | 0.5904 | 0.4650 |
| common_j | 0.5539 [0.4296, 0.6206] | 0.6206 | 0.6113 | 0.4296 |
| apf_j | 0.9253 [0.8724, 0.9621] | 0.9415 | 0.8724 | 0.9621 |
| cross_variant_j | 0.6341 [0.5181, 0.7911] | 0.7911 | 0.5181 | 0.5930 |
| cross_seed_j | 0.4602 [0.2780, 0.6373] | 0.6373 | 0.4653 | 0.2780 |

Paired differences against uniform arms are in results.json. Cross-variant banks differ by arm; F39 changes both sampler and RLS and is not an isolated comparison.
