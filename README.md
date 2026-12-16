# Tennis Hot-Hand Project

This project tests whether winning a point is associated with a higher chance of winning the next point in professional tennis, beyond chance and serving patterns. It also examines whether the effect differs between men's and women's matches and across court surfaces.

## Data

Point-by-point data come from Jeff Sackmann's [Tennis Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject). Run `clean_data.ipynb` to create the cleaned point and match files in `data/clean/`.

## Analysis files

- `clean_data.ipynb` loads, cleans, and saves the match and point data.
- `permutation_test.ipynb` tests the hot-hand statistic with shuffle models and compares three references with confidence intervals and a reduction test in sections 8–9.
- `point_bias_check.ipynb` simulates independent point outcomes to estimate and correct finite-sample bias under an IID model.
- `null_d_null1.csv` contains the saved permutation null distribution for the within-match/server shuffle.

## Sub-question 1: null-model comparison

Section 8 compares independent points with a common win probability (IID), shuffling within match, and shuffling within match and server. A paired whole-match bootstrap gives confidence intervals; section 9 tests whether the estimated excess decreases.

Excess falls **2.42 → 1.45 → 0.21 percentage points**. The total reduction is **2.20 pp** (95% CI **2.15–2.26**, one-sided **p = 0.0001**), supporting H₁₁ for these references. The bootstrap uses count-based approximations to mean shuffled D. This is a comparison of statistical models, not proof of a psychological hot hand.
