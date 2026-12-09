# F40 post-hoc grid extension (exploratory)

Selections over the registered + extended grids on val; registered selections and results are in summary.md. Same measures as summary.md.

## NF

| set | fixed | rls | kf | bocpd | bank |
|---|---|---|---|---|---|
| val | 0.1641 | 0.1535 | 0.1528 | 0.1526 | 0.1541 |
| test | 0.1604 | 0.1495 | 0.1487 | 0.1488 | 0.1501 |
| F27 | 0.1939 | 0.1932 | 0.1989 | 0.1931 | 0.1871 |
| test 0-25 steps | 0.2148 | 0.2169 | 0.2170 | 0.2165 | 0.2143 |
| test 100+ steps | 0.1620 | 0.1519 | 0.1534 | 0.1511 | 0.1541 |
| switch f27_to_plain pre_-50_0 | 0.1827 | 0.1800 | 0.1764 | 0.1765 | 0.1693 |
| switch f27_to_plain post_0_25 | 0.2655 | 0.2661 | 0.2646 | 0.2625 | 0.2579 |
| switch f27_to_plain post_25_50 | 0.2455 | 0.2380 | 0.2382 | 0.2344 | 0.2388 |
| switch f27_to_plain post_50_100 | 0.1956 | 0.1985 | 0.2003 | 0.1944 | 0.1894 |
| switch plain_to_f27 pre_-50_0 | 0.1721 | 0.1609 | 0.1581 | 0.1602 | 0.1619 |
| switch plain_to_f27 post_0_25 | 0.2348 | 0.2413 | 0.2426 | 0.2380 | 0.2329 |
| switch plain_to_f27 post_25_50 | 0.2300 | 0.2254 | 0.2280 | 0.2260 | 0.2201 |
| switch plain_to_f27 post_50_100 | 0.2698 | 0.2737 | 0.2783 | 0.2711 | 0.2631 |

Selected: kf kf_lambda=0.003/kf_q=0.0003; bocpd hazard=0.1/n_runs=5/noise_r=0.1; bank noise_r=0.0003/stay=0.9

## GRU_cap

| set | fixed | rls | kf | bocpd | bank |
|---|---|---|---|---|---|
| val | 0.1517 | 0.1492 | 0.1489 | 0.1486 | 0.1471 |
| test | 0.1500 | 0.1460 | 0.1457 | 0.1454 | 0.1446 |
| F27 | 0.1943 | 0.1963 | 0.1951 | 0.1949 | 0.1880 |
| test 0-25 steps | 0.2146 | 0.2151 | 0.2151 | 0.2149 | 0.2134 |
| test 100+ steps | 0.1597 | 0.1554 | 0.1549 | 0.1540 | 0.1531 |
| switch f27_to_plain pre_-50_0 | 0.1737 | 0.1722 | 0.1722 | 0.1718 | 0.1655 |
| switch f27_to_plain post_0_25 | 0.2659 | 0.2660 | 0.2658 | 0.2651 | 0.2604 |
| switch f27_to_plain post_25_50 | 0.2415 | 0.2385 | 0.2381 | 0.2377 | 0.2402 |
| switch f27_to_plain post_50_100 | 0.1960 | 0.1984 | 0.1973 | 0.1957 | 0.1923 |
| switch plain_to_f27 pre_-50_0 | 0.1592 | 0.1545 | 0.1545 | 0.1552 | 0.1555 |
| switch plain_to_f27 post_0_25 | 0.2374 | 0.2463 | 0.2458 | 0.2432 | 0.2359 |
| switch plain_to_f27 post_25_50 | 0.2369 | 0.2375 | 0.2372 | 0.2379 | 0.2304 |
| switch plain_to_f27 post_50_100 | 0.2841 | 0.2851 | 0.2843 | 0.2837 | 0.2736 |

Selected: kf kf_lambda=0.001/kf_q=1e-05; bocpd hazard=0.1/n_runs=5/noise_r=0.3; bank noise_r=0.0003/stay=0.7

