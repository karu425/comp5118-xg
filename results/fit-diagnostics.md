# Fit diagnostics and sensitivity checks

The original fixed-width lane comparison was rerun on the audited export.
Its two prediction files and aggregate metrics matched the previous repeat
run byte for byte. Changes below come from separate analyses.

## Overfitting and underfitting

Log loss is averaged across the five existing match-grouped training
folds. The fit columns are evaluated on the matches used in each fold's
fit. The validation columns use different matches from the same training
partition. Test matches were never used to select parameters.

| Original full feature set | Setting | Fit loss | Validation loss |
|---|---|---:|---:|
| Logistic regression | C = 0.1 (selected) | 0.25940 | 0.26516 |
| Logistic regression | C = 100 | 0.25795 | 0.26635 |
| XGBoost | depth 2, 100 trees (selected) | 0.25290 | 0.26732 |
| XGBoost | depth 3, 200 trees | 0.22255 | 0.26941 |

The higher-capacity XGBoost setting fits the training matches much
better and validates worse. That is evidence of overfitting for the
more complex setting. The selected XGBoost also has a greater
fit-to-validation gap than the selected logistic model. The logistic
gap is smaller and relaxing regularization actually worsens
validation loss. The tested grids provide no clear evidence that
the selected configurations need greater capacity. The gaps are
descriptive and the winning validation scores were used in tuning.

The original full XGBoost model's log loss changed from 0.25269 to
0.25654 on the calibration fitting sample. This is not evidence for
improving the calibration fitting sample at the expense of the test.
The sigmoid accepts raw probabilities for XGBoost and a decision score
for logistic regression. Those score domains differ, and a sigmoid of
probability cannot represent the identity map over the full range. The
degradation is reason to test a margin-based calibration separately,
rather than infer calibration overfitting from test loss alone.

## Alternate geometry

Both model families were refitted with the goalpost cone and separate
keeper depth and lateral offset. The shot IDs and all four partitions
were held fixed. The original and alternate geometry runs kept the
same training and calibration protocol. For calibrated XGBoost at the
World Cup, the change attributed to adding passing was −0.00559 with
the lane and −0.00209 with the cone. The cone interval
[−0.00603, +0.00156] includes zero. The clearest original passing gain
therefore depends on the spatial feature definition.

Full predictions, CV diagnostics, model settings, and interval
tables are under the ignored local run directories
`results/runs/review-primary/` and `results/runs/review-geometry/`.

## Same-season leave-one-league-out

Each row holds out an entire 2015/16 league. Both other leagues supplied
training and separate calibration matches. The World Cup was excluded.
All models use the alternate geometry and Platt-calibrated logistic
regression. Delta is the change in log loss after adding passing.

| Held-out league | Shots | Spatial log loss | With passing | Delta (paired 95% interval) |
|---|---:|---:|---:|---:|
| Premier League | 9,817 | 0.25756 | 0.25750 | −0.00006 [−0.00132, +0.00120] |
| La Liga | 9,071 | 0.26377 | 0.26296 | −0.00081 [−0.00200, +0.00034] |
| Serie A | 9,877 | 0.23215 | 0.23125 | −0.00090 [−0.00193, +0.00012] |

All three intervals include zero. The rotation does not provide clear
evidence for a consistent passing benefit in these leagues. It is a
separate check from the original Premier League to World Cup transfer.
