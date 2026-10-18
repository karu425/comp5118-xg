# COMP 5118F: xG prediction

Two-person project by Ethan Yang and Shivam Khana: **P2-a, An open, calibrated xG model**.

[GitHub repository](https://github.com/karu425/comp5118-xg) (currently private) · [Proposal source](docs/proposal/proposal.tex) · [Development rules](AGENTS.md)

## Current status

The ACM proposal, repository structure, Python package scaffold, and Overleaf packaging helper are ready. Data processing, model training, calibration, evaluation, and tests are **not implemented yet**. The package currently has no model/data dependencies.

Course requirements were checked against the [course site](https://people.scs.carleton.ca/~ahmedelroby/COMP5118_F26/) and [research program](https://people.scs.carleton.ca/~ahmedelroby/COMP5118_F26/Sports_Analytics_Program.pdf). The proposal is due October 19, 2026, at 11:59 PM; the final paper is due December 18 at 11:59 PM. P2-a requires a released model and report. The final paper must have at least seven ACM `sigconf` pages and link to a public source repository. The repository is private during development; arrange public visibility or an instructor-approved alternative before final submission.

## Directory layout

```text
AGENTS.md                 Codex instructions and data/evaluation rules
pyproject.toml            Python package and optional test dependencies
src/xg_project/           Future extraction, features, models, and evaluation
scripts/                  Runnable helpers (currently proposal packaging)
tests/                    Future tests using small synthetic fixtures
configs/                  Future experiment configurations
notebooks/                Optional exploration
docs/                    Written deliverables
  proposal/proposal.tex   Current ACM proposal
  report/                 Future final report source
data/
  manifests/              Versioned data selections, provenance, and splits
  processed/              Generated shot tables (ignored)
models/                   Generated model artifacts (ignored)
results/
  figures/                Small final figures to include in Git
  tables/                 Small final result tables to include in Git
  runs/                   Per-run outputs (ignored)
artifacts/                Generated exports and archived files (ignored)
```

Empty directories contain `.gitkeep` files so they survive cloning. Add modules and tests as features are implemented; these folders do not represent completed work.

## Python setup

Use Python 3.11 or later. From the repository root (macOS/Linux):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

This installs the package scaffold and pytest. There are no training commands or tests to run yet. Add runtime dependencies and verified pipeline/test commands with the first implementation.

## Data and planned experiments

Use a separate, read-only [StatsBomb Open Data](https://github.com/statsbomb/open-data) checkout. The current local copy is `/Users/karu/Documents/GitHub/open-data`; teammates may choose any location. Future code must accept a configurable data root. See [data guidance](data/README.md).

- Compare Logistic Regression and XGBoost using eight core shot features, then add pass height and a cross indicator.
- Calibrate both models using a separate calibration partition; group all splits by match.
- Evaluate Brier score, log loss, calibration curves, and auxiliary ROC-AUC on held-out matches and a separate competition; compare against StatsBomb xG on the same shots.
- Exclude penalties and shootouts in the proposed main analysis. Confirm competitions, actual sample counts, and filters before modeling. Keep pass-to-shot time optional and 360 work outside the core scope.

Raw data, processed shot tables, model binaries, virtual environments, and generated exports are excluded from normal Git commits. Keep small manifests, configuration, and final figures/tables in Git. Release trained models separately when ready; ignoring local binaries does not remove the model-release requirement. Follow the source license and StatsBomb attribution/logo requirements when sharing analysis.

## Proposal and Overleaf

Edit `docs/proposal/proposal.tex` in Codex or Overleaf. It uses `acmart` with `sigconf,nonacm`, with references embedded in the source. The previous source passed compilation and a two-page layout check; no experiments have been run.

Rebuild the Overleaf upload package from the current source:

```sh
python3 scripts/package_proposal.py
```

The ZIP is written to `artifacts/overleaf/proposal-overleaf.zip`. Import it into Overleaf as an existing ZIP project, choose `proposal.tex` as the main document, and use pdfLaTeX. Generated ZIPs remain local. An obsolete PDF export is preserved in `artifacts/archive/proposal-initial-export.pdf`; use the current editor preview or recompile in Overleaf for submission.

## Working together and syncing

1. The owner invites the teammate through the repository's **Settings → Collaborators**; private access requires accepting the invitation.
2. Start a task from an updated branch (`git pull --ff-only`). Use a short branch when working concurrently; Codex-created branches use `codex/`.
3. Agree on file ownership, make one small change, and run relevant checks. Avoid editing the same files simultaneously.
4. Review `git status` and the diff, then stage only intended files, commit, and push. Use a pull request for teammate review when useful.

GitHub is updated by a push, not automatically when a local file is saved. Keep README status and commands accurate as implementation progresses. No separate task board or progress log is required.

Next: implement a configurable shot-extraction pipeline on a few selected matches, report filtering/missing-field counts, and add meaningful fixture-based tests.
