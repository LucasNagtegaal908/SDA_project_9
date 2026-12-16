# Sub-question 1: null-model comparison

How does estimated hot-hand excess change under more realistic null models?

## Notebooks

- [permutation_test.ipynb](../../permutation_test.ipynb): sections 6–7 contain the two shuffle tests; section 8 adds the IID reference and bootstrap intervals; section 9 tests the reduction.
- [subquestion_1_server_win.ipynb](subquestion_1_server_win.ipynb): full analysis, including legal scoring and same-score comparisons.

## Null models

| Reference | What it preserves |
| --- | --- |
| IID, common probability | Overall server-win probability |
| Shuffle within match | Each match's overall server-win rate |
| Shuffle within match and server | Each player's serve-win rate per match |

The IID reference also appears in `point_bias_check.ipynb`.

Excess falls approximately **2.42 → 1.45 → 0.21 pp**. The **2.20 pp reduction** has a 95% bootstrap interval of approximately **2.15–2.26 pp** (one-sided p = 0.0001), supporting H₁₁ for these references.

The short extension reuses existing shuffles and keeps the original pair rule. The full notebook excludes one additional pair spanning a missing point and uses different simulation seeds/counts, so small numerical differences are expected. Bootstrap intervals use count-based approximations to mean shuffled D.

The full notebook's legal-scoring calibration gives **+0.69 pp**, conditional on its simulation assumptions. Its same-score comparison gives **+0.04 pp [−0.22, +0.30]**, p = 0.39: no clear positive association, without proving a zero effect.

Input: `data/clean/points_clean.csv`. Only the full notebook uses the saved `results/server_win/simulations.csv`. Dependencies are in `requirements.txt`.

Data: Jeff Sackmann and contributors, [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
