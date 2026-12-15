# COMP 5118F: xG prediction

Ethan Yang and Shivam Khanna — **P2-a: An open, calibrated xG model**.

[GitHub repository](https://github.com/karu425/comp5118-xg) · [Final ACM report source](docs/report/report.tex) · [Results summary](results/modeling-v1.md) · [Data pipeline documentation](docs/data_pipeline.md)

## Status and plan

The data pipeline exports four match-disjoint partitions. The modeling script compares Logistic Regression and XGBoost with core features, core plus passing, core plus freeze frame, and all features. It tunes on training matches, fits sigmoid calibration on separate calibration matches, and scores both the internal and external test sets against observed goals and StatsBomb xG. See the [data pipeline](docs/data_pipeline.md) for the export schema and the [proposal](docs/proposal/proposal.tex) for project requirements.

## Files

```text
docs/proposal/    Original LaTeX proposal
docs/report/      ACM report draft, figures, and result tables
src/xg_project/  Data processing, training, and evaluation code as needed
tests/           Small tests as code is added
results/         Final figures, tables, and experiment metadata
scripts/         Data export, experiments, and Overleaf packaging
```

Create additional folders only when needed. There is no required task board or progress log.

## Setup

Use Python 3.11+ (macOS/Linux):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

This installs the modeling dependencies and pytest. XGBoost may also require the OpenMP runtime (`libomp`) on macOS.

## Obtain StatsBomb Open Data

The raw data is **not included in this repository**. Keep a separate [StatsBomb Open Data](https://github.com/statsbomb/open-data) Git checkout alongside `comp5118-xg`. The experiment uses this exact source revision:

```text
4b73468fc5b0f1950f9f66fada70ad3a4f9327cb
```

From the **parent directory** containing `comp5118-xg`, run:

```bash
git clone https://github.com/statsbomb/open-data.git statsbomb-data
cd statsbomb-data
git checkout 4b73468fc5b0f1950f9f66fada70ad3a4f9327cb
cd ../comp5118-xg
```

The resulting StatsBomb data root is `../statsbomb-data/data`, containing `matches/` and `events/`. You may store the data elsewhere by changing the `--data-root` argument in the commands below.

Please follow StatsBomb's data-use licence, attribution, and logo requirements when using or redistributing their data.

## Run the model comparison

Set the data root to the StatsBomb checkout's directory containing
`matches/` and `events/`. Use revision
`4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` to match the report. The export
records the actual checkout revision and requires a fresh output directory.

The paths below assume StatsBomb was cloned beside this repository as described above.

```sh
python -m scripts.export_dataset --data-root "../statsbomb-data/data" --output-dir data/modeling-v1
python -m scripts.run_experiment --data-dir data/modeling-v1 --output-dir results/runs/modeling-v1
python -m pytest -q
```

Run the raw-event audit with `python -m scripts.audit_shots --data-root
"/path/to/open-data/data" --export-dir data/modeling-v1 --saved-run
results/runs/modeling-v1`. To test the alternate goalkeeper position and
goalpost count, repeat the modeling command with `--goalpost-geometry`
and a fresh output directory. The separate three-league rotation
can be launched with `python -m scripts.run_competition_check --data-root
"/path/to/open-data/data"`. The results and fit diagnostics are summarized in [the sensitivity notes](results/fit-diagnostics.md).

Use a fresh output directory for each run. The output includes test predictions, overall and subgroup metrics, reliability curves and bin counts, paired match-bootstrap intervals, fitted calibrators, and experiment metadata. Use `--families logistic` to run Logistic Regression alone. To make predictions from a saved full Logistic Regression pipeline:

```python
import joblib
import pandas as pd

model = joblib.load("results/runs/modeling-v1/logistic_core_freeze_passing_platt.joblib")
shots = pd.read_csv("data/modeling-v1/external_test.csv")
xg = model.predict_proba(shots)[:, 1]
```

## Report

The final ACM-format report is maintained in [`docs/report/report.tex`](docs/report/report.tex), with associated figures and table inputs in the report directory.

To compile locally, from `docs/report/` run:

```bash
latexmk -pdf -outdir=../../artifacts/report report.tex
```
