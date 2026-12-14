# Experiment and data verification

The reported study uses 11,247 non-penalty shots from 444 matches at
StatsBomb Open Data revision 4b73468fc5b0f1950f9f66fada70ad3a4f9327cb.
The fresh export agreed with the original tables in every original
column. Goalpost coordinates add three columns to the export.

| Feedback | Checked or completed | Remaining |
|---|---|---|
| 1. Single-season development and a held-out competition | Confirmed the 380 Premier League and 64 World Cup matches. The report explains the combined time and club/international shift. The same filters found 9,071 La Liga shots and 9,877 Serie A shots from full 2015/16 schedules. Both sets have complete freeze-frame and provider-score coverage. | Completed the separate three-league rotation. All three passing log-loss intervals included zero. |
| 2. No key pass | Audited all 8,214 links for preceding timestamp and event index, same match, team, and period. The remaining 2,642 PL and 391 WC shots were retained. Added mutually exclusive rules for direct set pieces, rebound candidates, same-shooter dribble candidates, and other set-piece phases. | Rule-based counts have no video validation. 724 PL and 105 WC attempts remain unclassified. |
| 3. Calibration set | Confirmed 2,110 shots and 192 goals over 76 separate matches. Existing Platt fits and paired comparisons on both test sets are documented. | The study compares raw probabilities with Platt. It does not compare Platt with isotonic or infer that small subgroups are well calibrated. |
| 4. Goalkeeper position and shooting cone | Added depth from the goal line, absolute lateral offset, and the count inside the triangle from shooter to goalposts. The cone is unavailable for two attempts on or past the goal line. The keeper coordinates are missing for 13. A training attempt at x=120.2 was retained to preserve the original comparison. | Refitted both model families with the alternate geometry on the same shots and splits. The calibrated World Cup XGBoost passing interval included zero with this geometry. |
| 5. Wider passing context | Confirmed the key-pass flags, endpoint, and pass-completion-to-shot interval are allowed features. Among 8,214 linked shots, 32 timing values are missing. Without a key pass, passing values are missing rather than false. | All four additions are used in the reported passing comparison. |
| 6. Passing after geometry | Verified the run contains both core plus freeze frame and core plus freeze frame plus passing for the same shots. Used raw outcome labels. Recomputed Brier and log loss independently for all 34 model/test combinations and independently verified 24 paired bootstrap intervals. | The improvement for calibrated XGBoost on the World Cup is specific to that comparison and the original geometry. |
| 7. Subgroup calibration | The report gives the mean prediction and observed goal rate for crosses, headers, and cutbacks, on both tests. Counts, goal rates, and mean xG were independently checked for all 102 saved subgroup rows. | These are calibration-in-the-large estimates within each group. Full curves for small groups would be unreliable. |

The original feature comparison was reproduced byte for byte for both saved prediction files and its score tables. The goalpost and rotation runs are separate checks. The revised ACM report, the model release candidate, and the GitHub source
require author review before publication. The project page requires the public
source link in the paper and a model release for P2-a.
