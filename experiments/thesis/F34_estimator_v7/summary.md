# F34 estimator (V7 arena) summary

Mean error |y - y_hat| (m/s) of the evader's velocity change over H = 10 steps. val = 20 % of the recorded seed-0/100 envs (not used to train the basis); test = seed-200 policies + F27 final evaders.

| set | zero | FD_persistence | NF_frozen | NF_RLS | F5_frozen | F5_RLS |
|---|---|---|---|---|---|---|
| val | 0.5662 | 0.2120 | 0.1641 | 0.1535 | 0.2189 | 0.1971 |
| test | 0.5510 | 0.1978 | 0.1604 | 0.1495 | 0.2053 | 0.1868 |

Tuned RLS (val grid): {'delta': 0.01, 'forgetting': 0.999}. F5 estimator replayed with its RLS {'delta': 0.01, 'forgetting': 0.999}.

Data amount (val, frozen readout): 25pct 0.1972, 50pct 0.1837, 100pct 0.1641
