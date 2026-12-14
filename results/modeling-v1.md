# xG model comparison, run 1

The primary comparison asked whether linked passing features add predictive
value after the model receives shot freeze-frame features. We used the same
shots and match partitions for all four feature sets and both models.

## Data and method

The StatsBomb Open Data revision was
`4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The four partitions contained
5,803 training shots, 2,110 calibration shots, 1,904 internal test shots, and
1,430 external test shots. The test sets had 177 and 152 goals, respectively.
Both the base model and preprocessing were fitted using training data only.
Each feature set used the same five match-grouped folds and hyperparameter
grid within its model family. The calibration set had 192 goals across 76
matches and was used to fit separate sigmoid calibrators. Log loss and Brier
score were evaluated on each test set. Match bootstrap intervals use 2,000
paired resamples with seed 42 and treat the fitted models as fixed.

## Passing features beyond freeze frames

Lower log loss is better. Delta is the log loss with passing features minus
the log loss without them. Both columns use Platt-calibrated probabilities.
The intervals are descriptive and unadjusted for multiple comparisons.

| Held-out matches | Model | Freeze frame | Freeze frame + passing | Delta (95% interval) |
|---|---|---:|---:|---:|
| Premier League | Logistic Regression | 0.26344 | 0.26349 | +0.00005 [−0.00339, +0.00305] |
| Premier League | XGBoost | 0.27145 | 0.27246 | +0.00101 [−0.00201, +0.00411] |
| World Cup | Logistic Regression | 0.27332 | 0.27332 | +0.00001 [−0.00347, +0.00341] |
| World Cup | XGBoost | 0.28293 | 0.27733 | −0.00559 [−0.01046, −0.00060] |

The largest improvement in this comparison was for calibrated XGBoost on
World Cup matches. Its Brier score also improved by 0.00234 (95% interval
[−0.00417, −0.00047]). The corresponding raw XGBoost log-loss interval
included zero, as did the other three calibrated comparisons. The result
supports a benefit in one setting, with uncertainty about consistency
across models and competitions.

Platt calibration on the full feature set did not consistently improve
either model's test log loss. All four paired intervals for the full
model's raw-to-Platt log-loss difference included zero. StatsBomb xG had
the lowest observed log loss on both sets, at 0.26309 and 0.26650. Its
training overlap is unknown. The external test also changes both era and
competition setting, so the two effects cannot be isolated.

## Subgroup calibration

Each prediction column is the mean Platt-calibrated xG. The data include
shots without linked passes in the main experiment. These subgroups may
overlap. The cutback counts are small, so their averages are descriptive.

| Split | Subgroup | Shots / goals | Goal rate | LR freeze | LR + passing | XGB freeze | XGB + passing |
|---|---|---:|---:|---:|---:|---:|---:|
| Premier League | Cross | 273 / 37 | 13.55% | 16.68% | 15.32% | 15.01% | 14.21% |
| Premier League | Header | 294 / 40 | 13.61% | 10.28% | 10.05% | 9.38% | 9.83% |
| Premier League | Cutback | 37 / 5 | 13.51% | 15.06% | 11.45% | 12.59% | 12.23% |
| World Cup | Cross | 244 / 42 | 17.21% | 14.31% | 13.15% | 13.08% | 12.12% |
| World Cup | Header | 252 / 28 | 11.11% | 10.24% | 10.28% | 9.27% | 9.98% |
| World Cup | Cutback | 29 / 7 | 24.14% | 17.99% | 13.61% | 13.88% | 12.28% |

Passing features moved the mean prediction for crosses closer to the
observed goal rate in the Premier League and further away at the World Cup
for both models. Overall probability accuracy can improve while a
particular subgroup gap grows.

Run locally using the command in the README. Full metric tables, bin
counts, reliability plots, saved models, shot-level predictions, and the
recorded settings are in the local `results/runs/modeling-v1/` folder.
