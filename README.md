# COMP 5118F: xG prediction

Ethan Yang and Shivam Khana — **P2-a: An open, calibrated xG model**.

[GitHub](https://github.com/karu425/comp5118-xg) (private) · [Proposal](docs/proposal/proposal.tex) · [Codex instructions](AGENTS.md)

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

## Setup and data

Use Python 3.11+ (macOS/Linux):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

This installs the modeling dependencies and pytest. XGBoost may also require the OpenMP runtime (`libomp`) on macOS.

Keep [StatsBomb data](https://github.com/statsbomb/open-data) in a separate, read-only checkout and pass its path to the scripts. Do not commit raw/processed datasets, model binaries, or credentials. Record data revision, match/split IDs, seed, and parameters with results. Follow StatsBomb's license, attribution, and logo requirements.

## Run the model comparison

Set the data root to the StatsBomb checkout's directory containing
`matches/` and `events/`. Use revision
`4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` to match the report. The export
records the actual checkout revision and requires a fresh output directory.

```sh
python -m scripts.export_dataset --data-root "/path/to/open-data/data" --output-dir data/modeling-v1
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

## Proposal and collaboration

The [report draft](docs/report/report.tex) presents the four feature comparisons and the instructor feedback. To compile it locally, run `latexmk -pdf -outdir=../../artifacts/report report.tex` from `docs/report/`. For Overleaf, upload the report source, its table inputs, and the `figures/` directory. See the [modeling results](results/modeling-v1.md) for a shorter summary.

Edit `docs/proposal/proposal.tex` in Codex or Overleaf. Run `python3 scripts/package_proposal.py` to rebuild `artifacts/overleaf/proposal-overleaf.zip`; upload it to Overleaf with pdfLaTeX. Generated exports stay local. The PDF in `artifacts/archive/` is an older version.

Before editing, pull the latest changes and agree on who handles which files. After checking a change, commit and push it; saving a file alone does not update GitHub. Invite the teammate through GitHub Settings → Collaborators. The course requires public source code for final submission, so revisit visibility before handing it in.
