# Tennis Hot-Hand Project

This project tests whether winning a point is associated with a higher chance of winning the next point in professional tennis, beyond chance and serving patterns. It also examines whether the effect differs between men's and women's matches and across court surfaces.

## Data

Point-by-point data come from Jeff Sackmann's [Tennis Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject). Run `clean_data.ipynb` to create the cleaned point and match files in `data/clean/`.

## Analysis files

- `clean_data.ipynb` loads the raw charting data, cleans the point records and saves the cleaned point and match files in `data/clean/`.
- `permutation_test.ipynb` runs point-level shuffle tests, compares three null models, tests the reduction between null models (sections 8–9) and analyzes the association between preceding streak length and continuation probability (section 10).
- `point_bias_check.ipynb` simulates independent point outcomes under an IID model to estimate the finite-sample bias in the hot-hand statistic.
- `bootstrap_gender.ipynb` uses whole-match bootstrap confidence intervals to summarize effects by gender and surface, compares men’s and women’s results and checks calibration with independent-point simulations.
- `null_d_null1.csv` stores the permutation null distribution for the within-match/server shuffle used in `permutation_test.ipynb`.

## Sub-question 1: null-model comparison

Section 8 compares independent points with a common win probability (IID), shuffling within match, and shuffling within match and server. A paired whole-match bootstrap gives confidence intervals; section 9 tests whether the estimated excess decreases.

Excess falls **2.42 → 1.45 → 0.21 percentage points**. The total reduction is **2.20 pp** (95% CI **2.15–2.26**, one-sided **p = 0.0001**), supporting H₁₁ for these references. The bootstrap uses count-based approximations to mean shuffled D. This is a comparison of statistical models, not proof of a psychological hot hand.

## Sub-question 2: men vs. women

`bootstrap_gender.ipynb` estimates the excess probability of repeating the previous point winner, relative to an independent-points model, separately for men and women. It resamples whole matches to calculate confidence intervals for the difference (men minus women) and checks the result with a permutation test of gender labels.

The estimated effect was **0.42 percentage points for men** and **0.19 percentage points for women**. The difference was **0.22 pp** (95% bootstrap CI **0.06–0.39 pp**, two-sided bootstrap **p = 0.0062**; gender-label permutation **p = 0.0070**). At **α = 0.05**, H₀₂ is rejected; in this sample, the estimated effect was higher in men.

## Sub-question 3: preceding winning-streak length

Section 10 of `permutation_test.ipynb` tests whether the probability that the current streaking player wins the next point increases with the exact preceding streak length. Streaks continue across game and server changes and reset at match boundaries or point-number gaps. The one-sided shuffle test keeps each point’s server fixed and shuffles `server_won` within match/server groups; it compares the observed trend slope with 1,000 shuffled slopes.

The observed slope is **−0.002310**, compared with a mean shuffled slope of **0.004624** (central 95% shuffle interval **0.004216–0.005031**; one-sided Monte Carlo **p = 1.0000**). At **α = 0.05**, H₀₃ is not rejected: the analysis finds no evidence of an increasing continuation probability with longer preceding streaks beyond this shuffle null. Exact streak lengths are reported through 28; lengths above 28 have no transistions, so estimates at higher lengths are unavailable.