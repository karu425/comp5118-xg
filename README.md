# COMP 5118F: xG prediction

Ethan Yang and Shivam Khana — **P2-a: An open, calibrated xG model**.

[GitHub](https://github.com/karu425/comp5118-xg) (private) · [Proposal](docs/proposal/proposal.tex) · [Codex instructions](AGENTS.md)

## Status and plan

The proposal and a small Python scaffold are ready. Data processing, models, evaluation, and tests are not implemented yet.

We will compare Logistic Regression and XGBoost, calibrate both, and evaluate on a held-out competition against StatsBomb xG. We will also test adding pass height and a cross indicator. See the proposal for details and the [course site](https://people.scs.carleton.ca/~ahmedelroby/COMP5118_F26/) for submission requirements.

## Files

```text
docs/proposal/    LaTeX proposal; add the final report under docs/ later
src/xg_project/  Data processing, training, and evaluation code as needed
tests/           Small tests as code is added
results/         Final figures, tables, and experiment metadata
scripts/         Overleaf packaging helper
```

Create additional folders only when needed. There is no required task board or progress log.

## Setup and data

Use Python 3.11+ (macOS/Linux):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

This installs the package scaffold and pytest. Pipeline commands and tests will be added with their implementation.

Keep [StatsBomb data](https://github.com/statsbomb/open-data) in a separate, read-only checkout. The current local copy is `/Users/karu/Documents/GitHub/open-data`; code must accept other paths. Do not commit raw/processed datasets, model binaries, or credentials. Record data revision, match/split IDs, seed, and parameters with results. Follow StatsBomb's license, attribution, and logo requirements.

## Proposal and collaboration

Edit `docs/proposal/proposal.tex` in Codex or Overleaf. Run `python3 scripts/package_proposal.py` to rebuild `artifacts/overleaf/proposal-overleaf.zip`; upload it to Overleaf with pdfLaTeX. Generated exports stay local. The PDF in `artifacts/archive/` is an older version.

Before editing, pull the latest changes and agree on who handles which files. After checking a change, commit and push it; saving a file alone does not update GitHub. Invite the teammate through GitHub Settings → Collaborators. The course requires public source code for final submission, so revisit visibility before handing it in.
