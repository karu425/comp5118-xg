# Data Preparation Pipeline

## 1. Data Source

Source: StatsBomb Open Data

Development dataset:

- Competition: Premier League 2015/16
- Competition ID: 2
- Season ID: 27
- Matches: 380

External evaluation dataset:

- Competition: FIFA World Cup 2022
- Competition ID: 43
- Season ID: 106
- Matches: 64

Total: 444 matches and 11,247 extracted shots.

Data source revision is recorded in:
`data/processed/split_manifest.json`

## 2. Shot Selection

Each shot is extracted from StatsBomb event JSON.

Excluded:

- Penalty kicks
- Penalty shootouts (period 5)

Target variable:

- goal = 1 if shot.outcome.name == "Goal"
- goal = 0 otherwise

## 3. Feature Engineering

### Shot Geometry

- distance: Distance to goal center (120, 40)
- angle: Opening angle between goalposts (120, 36) and (120, 44)

Distances use StatsBomb coordinate units.
Angles are measured in degrees.

### Shot Characteristics

- body_part
- shot_type
- technique
- first_time
- play_pattern
- under_pressure

### Passing Context

Passing context is extracted from the pass referenced by
`shot.key_pass_id`.

Features:

- `pass_height`: Height of the linked pass.
- `pass_cross`: Whether the pass was a cross.
- `pass_cutback`: Whether the pass was a cutback.
- `pass_through_ball`: Whether the pass was a through ball.
- `pass_end_x`: X coordinate where the pass ended.
- `pass_end_y`: Y coordinate where the pass ended.
- `pass_to_shot_seconds`: Time between pass completion and
  the shot, calculated as:

  shot timestamp - (pass timestamp + pass duration)

Timing is computed only within the same period when both timestamps and
pass duration are available. A negative result within 0.1 seconds of
zero is recorded as zero. A larger negative result remains missing.

If no matching pass exists, passing-context fields are missing.

For linked passes, absent cross, cutback, and through-ball
flags are interpreted as False.

### Freeze-Frame Features

Derived from `shot.freeze_frame`:

- nearest_defender_distance:
  Distance to nearest visible opposing outfield player.

- nearby_defenders:
  Number of visible opposing outfield players within
  10 StatsBomb coordinate units of the shooter.

- goalkeeper_distance:
  Distance from opposing goalkeeper to goal center.

- shooting_lane_defenders:
  Number of visible opposing outfield players within
  2 coordinate units of the shooter-to-goal-center line,
  between the shooter and the goal.

These features use player positions at shot time,
not post-shot information.

## 4. Missing Values

Premier League:

- 13 shots have missing goalkeeper_distance.
- 2,642 shots lack linked passing context.

World Cup:

- No missing goalkeeper_distance values.
- 391 shots lack linked passing context.

Missing goalkeeper distances remain missing in CSVs.
Imputation should be fitted on the training partition only.

Missing Boolean flags such as first_time and
under_pressure are treated as False.

## 5. Dataset Splitting

Premier League matches are randomly split using seed 42:

- Training: 228 matches, 5,803 shots
- Calibration: 76 matches, 2,110 shots
- Internal test: 76 matches, 1,904 shots

World Cup:

- External test: 64 matches, 1,430 shots

Splits are performed by match ID to prevent
shots from the same match appearing in multiple partitions.

The World Cup dataset is never used for training
or calibration.

Exact match assignments are stored in:
`data/processed/split_manifest.json`

## 6. Model Feature Sets

Core features:

- distance
- angle
- body_part
- shot_type
- technique
- first_time
- play_pattern
- under_pressure

Passing features:

- pass_height
- pass_cross
- pass_cutback
- pass_through_ball
- pass_end_x
- pass_end_y
- pass_to_shot_seconds

Freeze-frame features:

- nearest_defender_distance
- nearby_defenders
- goalkeeper_distance
- shooting_lane_defenders

The following fields must not be used as model inputs:

- goal
- outcome
- statsbomb_xg
- shot_id
- match_id
- key_pass_id
- player
- team

`statsbomb_xg` is retained only for provider comparison.

## 7. Reproducibility

- Source: StatsBomb Open Data
- Source Git revision: recorded in split_manifest.json
- Split seed: 42
- Split method: match-level random shuffle
- Python tests: 19 passing at documentation time

Data extraction:

- src/xg_project/shots.py
- src/xg_project/dataset.py

Dataset splitting:

- src/xg_project/splits.py

Dataset export:

- scripts/export_dataset.py

Validation:

- scripts/inspect_dataset.py
- tests/

## 8. Generated Files

The export script generates:

- data/processed/train.csv
- data/processed/calibration.csv
- data/processed/internal_test.csv
- data/processed/external_test.csv
- data/processed/split_manifest.json

Raw and processed datasets are stored locally and
should not be committed to the repository.

To regenerate the processed datasets:

1. Obtain the specified StatsBomb Open Data revision.
2. Download the selected competition event files.
3. Run `python -m scripts.export_dataset`.
4. Run `python -m pytest -v`.
