# F40 readout adaptation rules (offline)

Mean error |y - y_hat| (m/s) of the evader's velocity change over H = 10 steps, replayed through OpponentAdapter. Parameters tuned on F34's val envs (mean error). val / test as F34; F27 = test, mean of the three F27 evaders.

## NF

| set | fixed | rls | kf | bocpd | bank |
|---|---|---|---|---|---|
| val | 0.1641 | 0.1535 | 0.1529 | 0.1527 | 0.1548 |
| test | 0.1604 | 0.1495 | 0.1490 | 0.1492 | 0.1516 |
| F27 | 0.1939 | 0.1932 | 0.1972 | 0.1937 | 0.1884 |
| test 0-25 steps | 0.2148 | 0.2169 | 0.2169 | 0.2168 | 0.2134 |
| test 100+ steps | 0.1620 | 0.1519 | 0.1524 | 0.1522 | 0.1559 |
| switch f27_to_plain pre_-50_0 | 0.1827 | 0.1800 | 0.1784 | 0.1770 | 0.1705 |
| switch f27_to_plain post_0_25 | 0.2655 | 0.2661 | 0.2652 | 0.2632 | 0.2595 |
| switch f27_to_plain post_25_50 | 0.2455 | 0.2380 | 0.2376 | 0.2339 | 0.2418 |
| switch f27_to_plain post_50_100 | 0.1956 | 0.1985 | 0.1991 | 0.1947 | 0.1914 |
| switch plain_to_f27 pre_-50_0 | 0.1721 | 0.1609 | 0.1596 | 0.1600 | 0.1641 |
| switch plain_to_f27 post_0_25 | 0.2348 | 0.2413 | 0.2416 | 0.2400 | 0.2328 |
| switch plain_to_f27 post_25_50 | 0.2300 | 0.2254 | 0.2260 | 0.2261 | 0.2211 |
| switch plain_to_f27 post_50_100 | 0.2698 | 0.2737 | 0.2756 | 0.2720 | 0.2649 |

Tuned: kf kf_lambda=0.001/kf_q=0.0001; bocpd hazard=0.04/n_runs=5/noise_r=0.03; bank noise_r=0.003/stay=0.9

## GRU_cap

| set | fixed | rls | kf | bocpd | bank |
|---|---|---|---|---|---|
| val | 0.1517 | 0.1492 | 0.1489 | 0.1489 | 0.1483 |
| test | 0.1500 | 0.1460 | 0.1457 | 0.1459 | 0.1466 |
| F27 | 0.1943 | 0.1963 | 0.1951 | 0.1965 | 0.1914 |
| test 0-25 steps | 0.2146 | 0.2151 | 0.2151 | 0.2150 | 0.2138 |
| test 100+ steps | 0.1597 | 0.1554 | 0.1549 | 0.1552 | 0.1558 |
| switch f27_to_plain pre_-50_0 | 0.1737 | 0.1722 | 0.1722 | 0.1719 | 0.1673 |
| switch f27_to_plain post_0_25 | 0.2659 | 0.2660 | 0.2658 | 0.2658 | 0.2630 |
| switch f27_to_plain post_25_50 | 0.2415 | 0.2385 | 0.2381 | 0.2374 | 0.2419 |
| switch f27_to_plain post_50_100 | 0.1960 | 0.1984 | 0.1973 | 0.1957 | 0.1950 |
| switch plain_to_f27 pre_-50_0 | 0.1592 | 0.1545 | 0.1545 | 0.1546 | 0.1561 |
| switch plain_to_f27 post_0_25 | 0.2374 | 0.2463 | 0.2458 | 0.2455 | 0.2391 |
| switch plain_to_f27 post_25_50 | 0.2369 | 0.2375 | 0.2372 | 0.2386 | 0.2333 |
| switch plain_to_f27 post_50_100 | 0.2841 | 0.2851 | 0.2843 | 0.2844 | 0.2776 |

Tuned: kf kf_lambda=0.001/kf_q=1e-05; bocpd hazard=0.04/n_runs=5/noise_r=0.03; bank noise_r=0.003/stay=0.9

Step cost at 4096 envs, NF basis (ms): fixed 3.14, rls 3.39, kf 5.87, bocpd 4.72, bank 3.26

Switch windows: steps since the switch at which the H-step prediction resolves (pre = the 50 steps before). Switch data are from F35 s0's pursuer vs F27 s100 <-> F33 s100 final evaders. The full grid on the switch data is in part_b.json (exploratory).
