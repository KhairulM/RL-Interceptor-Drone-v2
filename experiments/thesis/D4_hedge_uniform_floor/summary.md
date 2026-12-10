# D4 Hedge uniform-floor screening

Three seeds per shared Hedge gamma; F36 is reused for gamma=0.7. Evaluation uses the same 12 F25/F33 evaders at stages 23 and 25 for every arm. Family scores are equal-weight means over the six policies in that family; the common-bank score is the equal-weight mean of F25 and F33. These are descriptive screening results.

| gamma | F25 bank J | F33 bank J | common-bank J | in-campaign P24 vs E23 J |
|---:|---:|---:|---:|---:|
| 0.0 | 0.583 | 0.603 | 0.593 | 0.677 |
| 0.3 | 0.770 | 0.570 | 0.670 | 0.361 |
| 0.5 | 0.806 | 0.693 | 0.749 | 0.357 |
| 0.7 | 0.780 | 0.749 | 0.765 | 0.388 |
| 1.0 | 0.825 | 0.914 | 0.870 | 0.856 |

Per-seed common-bank J:
- gamma 0.0: 0.789 / 0.644 / 0.346
- gamma 0.3: 0.692 / 0.698 / 0.621
- gamma 0.5: 0.725 / 0.743 / 0.780
- gamma 0.7: 0.728 / 0.794 / 0.772
- gamma 1.0: 0.897 / 0.887 / 0.824
