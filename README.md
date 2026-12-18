# Tennis Hot-Hand Project

This project investigates whether winning a point is associated with a greater chance of winning the next point in professional tennis, beyond chance and serving patterns. It uses point-by-point data from the [Tennis Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) and examines null models, gender differences and preceding winning-streak length.

## Repository contents

- `clean_data.ipynb` combines and cleans the men's and women's charting files and saves analysis-ready points and match metadata.
- `permutation_test.ipynb` tests point-to-point dependence under shuffle null models, compares three null models (sections 8–9) and analyzes preceding streak length (sections 10–11).
- `point_bias_check.ipynb` simulates independent point outcomes under an IID model to estimate finite-sample bias in the hot-hand statistic.
- `bootstrap_gender.ipynb` estimates effects by gender and court surface, compares men and women with whole-match bootstrap confidence intervals and a gender-label permutation test and checks its null-model calibration by simulation.
- `null_d_null1.csv` stores the within-match/server permutation null distribution used by `permutation_test.ipynb`.

## Data and setup

The raw Tennis Match Charting Project CSVs are not included in this repository. Obtain the six point files and two match files from the dataset and place them in `data/` with these exact names:

```text
data/
├── charting-m-matches.csv
├── charting-w-matches.csv
├── charting-m-points-to-2009.csv
├── charting-m-points-2010s.csv
├── charting-m-points-2020s.csv
├── charting-w-points-to-2009.csv
├── charting-w-points-2010s.csv
└── charting-w-points-2020s.csv
```

Run the notebooks in this order:

1. Run `clean_data.ipynb`. It creates `data/clean/points_clean.csv` and `data/clean/matches_clean.csv`.
2. Run `permutation_test.ipynb`, `point_bias_check.ipynb` and `bootstrap_gender.ipynb`. Each analysis notebook reads the cleaned points file from `data/clean/`.

The analysis notebooks contain their assumptions and method details.

## Research questions, hypotheses, and results

### Main research question

**Does a hot-hand effect exist in professional tennis, or can observed winning streaks be explained by randomness, differences in player ability, serving advantage, and finite-sample bias?**

- **H₀:** Point outcomes are conditionally independent given relevant player and serving characteristics. There is no additional positive sequential dependence beyond the null model.
- **H₁:** Point outcomes show positive sequential dependence beyond the null model; after accounting for player and serving characteristics and finite-sample bias, winning a point increases the chance of winning the next point.

The project evaluates sequential dependence using shuffle tests and simulated independent-point outcomes. The results below describe the specific null models and statistics used; they do not establish a psychological mechanism.

### Sub-question 1: comparison of null models

**How does the estimated hot-hand effect change when increasingly realistic statistical null models are introduced?**

- **H₀₁:** Accounting for player ability and serving advantage does not significantly change the estimated effect relative to simpler null models.
- **H₁₁:** Accounting for player ability and serving advantage significantly reduces the estimated effect relative to simpler null models.

In `permutation_test.ipynb`, the excess repeat statistic falls from **2.42 pp** under the IID reference to **1.45 pp** under the within-match shuffle and **0.21 pp** under the within-match/server shuffle. The total reduction is **2.20 pp** (95% bootstrap CI **2.15–2.26 pp**, one-sided **p = 0.0001**). H₀₁ is rejected in this comparison. The bootstrap uses count-based approximations to mean shuffled D; this is evidence about the specified statistical references, not proof of a psychological hot hand.

### Sub-question 2: men and women

**Does the magnitude of the hot-hand effect differ between men's and women's professional tennis matches?**

- **H₀₂:** The magnitude of the hot-hand effect does not significantly differ between men's and women's matches.
- **H₁₂:** The magnitude of the hot-hand effect significantly differs between men's and women's matches.

`bootstrap_gender.ipynb` estimates excess repeat probability relative to an exact independent-points expectation that uses each match's server win rates and the standard game-ending rule. It excludes normal tiebreaks and resamples whole matches for confidence intervals. The estimated effects are **0.42 pp for men** (95% CI **0.32–0.51 pp**) and **0.19 pp for women** (95% CI **0.06–0.33 pp**). The men-minus-women difference is **0.22 pp** (95% bootstrap CI **0.06–0.39 pp**, two-sided bootstrap **p = 0.0062**); a gender-label permutation test gives **p = 0.0070**. At α = 0.05, H₀₂ is rejected; the estimated effect is higher for men in this sample. Of the gender comparisons by surface, only the men–women comparison on clay remains significant after Holm correction (**adjusted p = 0.0234**).

The notebook analyzes **11,777 eligible matches**; one of the 11,778 cleaned matches contributes no eligible pairs. A simulation calibration check found that a plain shuffle overestimates the expected repeat rate for independent points because it does not account for games ending at a fixed score. The exact game-rule null is used for the gender analysis.

### Sub-question 3: preceding winning-streak length

**Is the probability of winning a point associated with the length of the player's preceding winning streak, beyond what is expected under the null model?**

- **H₀₃:** Preceding winning-streak length is not associated with the probability of winning the next point beyond what is expected under the null model.
- **H₁₃:** Longer preceding winning streaks are associated with increasingly positive sequential dependence relative to the null model.

Section 10 of `permutation_test.ipynb` identifies the winner as a player. Streaks continue across game and server changes and reset at match boundaries or point-number gaps. The one-sided shuffle test keeps each point's server fixed and shuffles `server_won` within match/server groups; it compares the observed trend slope with 1,000 shuffled slopes.

The observed slope is **−0.002310**, compared with a mean shuffled slope of **0.004624** (central 95% shuffle interval **0.004216–0.005031**, one-sided Monte Carlo **p = 1.0000**). At α = 0.05, H₀₃ is not rejected; the analysis finds no evidence of an increasing continuation probability as preceding streak length increases. Exact lengths are displayed through 28; length 28 has one observed transition and lengths above 28 have none. The shuffle preserves group win rates but changes point order, so it cannot isolate streak momentum from all other temporal patterns.

## Conclusion

The results do not support one simple conclusion that winning a point consistently makes a player more likely to win the next. The estimated excess repeat rate decreases substantially as the null model accounts for match and serving differences and the streak-length analysis finds no evidence of an increasing trend beyond its shuffle null. The gender analysis does find a small positive excess for both groups and a statistically significant difference, with a higher estimate for men in this sample. Together, the findings show that conclusions about a hot-hand effect depend on the comparison model and the question being tested. These observational data cannot establish that momentum causes subsequent points to be won; unmeasured factors and the limits of the charted sample may also affect the estimates.
