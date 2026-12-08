# Tennis Hot-Hand Project

This project tests whether winning a point is associated with a higher chance of winning the next point in professional tennis, beyond chance and serving patterns. It also examines whether the effect differs between men's and women's matches and across court surfaces.

## Data

Point-by-point data come from Jeff Sackmann's [Tennis Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject). Run `clean_data.ipynb` to create the cleaned point and match files in `data/clean/`.

## Analysis files

- `clean_data.ipynb` loads, cleans, and saves the match and point data.
- `permutation_test.ipynb` calculates the hot-hand statistic and tests it by shuffling point outcomes within each match and server.
- `point_bias_check.ipynb` simulates independent point outcomes to estimate and correct finite-sample bias under an IID model.
- `null_d_null1.csv` contains the saved permutation null distribution for the within-match/server shuffle.
