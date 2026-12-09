# F38 GRU estimator vs NF (offline)

Mean error |y - y_hat| (m/s) of the evader's velocity change over H = 10 steps, replayed through OpponentAdapter. val = F34's 20 % held-out seed-0/100 envs; test = seed-200 policies + F27 final evaders; F27 = test, mean of the three F27 evaders.

| set | NF_fixed | NF_RLS | NF_full_fixed | NF_full_RLS | GRU_fixed | GRU_RLS |
|---|---|---|---|---|---|---|
| val | 0.1641 | 0.1535 | 0.1316 | 0.1298 | 0.1171 | 0.1159 |
| test | 0.1604 | 0.1495 | 0.1286 | 0.1259 | 0.1162 | 0.1140 |
| F27 | 0.1939 | 0.1932 | 0.1656 | 0.1683 | 0.1531 | 0.1550 |

Tuned RLS (val grid): NF {'delta': 0.01, 'forgetting': 0.999}, NF_full {'delta': 0.01, 'forgetting': 0.999}, GRU {'delta': 0.01, 'forgetting': 0.999}

Step cost at 4096 envs (ms): nf_fixed 2.96, nf_rls 2.56, gru_fixed 2.41, gru_rls 3.08

**F39 gate: FAIL.** GRU variant (val) GRU_RLS; reference NF_full_RLS: test 0.1140 vs 0.1259 (ratio 0.906), F27 0.1550 vs 0.1683 (ratio 0.921); accuracy fail; estimated slowdown 0.9 % (pass).

## F38b: GRU under F34's 1.5M-sample cap (user, 14:30)

1500876 training samples from 707 whole envs (F34's MLP: 1.5M windows drawn from all training envs). Tuned RLS {'delta': 0.01, 'forgetting': 0.999}.

| set | GRU_cap_fixed | GRU_cap_RLS |
|---|---|---|
| val | 0.1517 | 0.1492 |
| test | 0.1500 | 0.1460 |
| F27 | 0.1943 | 0.1963 |
