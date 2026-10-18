# Working in this repository

## Starting point and scope

- This is a two-person COMP 5118F xG project. At workflow setup, the repository had no implementation, datasets, dependency manifest, or tests. See README.md for current status and the planned scope.
- Inspect the current files and Git diff before working. Preserve teammates' changes; never reset or overwrite unrelated work.
- Prefer one small, reviewable task at a time. Keep scripts and dependencies simple; avoid frameworks, dashboards, deep learning, or additional models unless requested. Do not introduce task boards, mandatory planning files, or multi-agent delegation by default.
- Label proposals, implemented features, and measured results accurately. Course requirements must come from the actual assignment; no assignment document is currently in this repository.

## Repository layout

- `src/xg_project/`: reusable Python code; `tests/`: small synthetic fixtures and tests; `configs/`: experiment settings; `notebooks/`: exploration; `scripts/`: runnable helpers.
- `docs/proposal/proposal.tex`: the proposal source of truth; `docs/report/`: future report source. Rebuild the ignored Overleaf ZIP with `python3 scripts/package_proposal.py` after proposal edits.
- `data/manifests/`: versioned data selections/splits; `data/processed/` and `models/`: ignored local outputs; `results/figures/` and `results/tables/`: small final results; `results/runs/` and `artifacts/`: ignored generated files.
- Add model/data dependencies when the corresponding implementation is introduced. The initial Python package is a scaffold, not a working prediction pipeline. Test configuration alone does not mean tests exist.

## Development principles

- Keep reusable processing, training, and evaluation logic in small modules or scripts. Use notebooks for exploration when useful; avoid relying on hidden notebook state.
- Make the input data root configurable. Do not hard-code a teammate's absolute path into application code.
- For reproducible experiments, record the source-data revision when available, competition/season and match IDs, filtering rules, split membership, random seed, parameters, and dependency versions. Keep this metadata with results rather than creating a separate management system.
- Compare models on the same eligible shots, feature definitions, and splits. Fit preprocessing on training data only; group splits by match. Keep external test competitions out of tuning, feature selection, and calibration.
- Fit calibrators on predictions from data not used to fit the base model. Evaluate raw and calibrated predictions separately; never assume calibration improves results.
- Use goal outcome as the label. StatsBomb xG is a comparison value, not a feature or label. Exclude shot endpoints, save results, `goal_assist`, shot duration, and other information that reveals what happened after the shot.
- Validate field definitions and data versions. Distinguish documented true-only Boolean fields from genuinely unknown values. Preserve shots without linked assist passes with explicit missing/no-linked-pass handling.

## Testing and verification

- Run checks proportionate to the change. Documentation-only edits need a diff and link/command review, not new tests or a model run.
- When implementing data processing, add small synthetic fixtures for meaningful risks: distance/angle edge cases, missing fields, pass links, and period-aware event ordering. Do not copy full matches into tests.
- For splitting and evaluation, check that matches do not overlap, held-out competitions remain isolated, probabilities are finite and in [0, 1], and comparisons use aligned shot IDs.
- Smoke-test pipeline changes on a few explicitly selected matches before a full run. Keep raw inputs unchanged. Model changes need a relevant reproducible evaluation, not only a successful import.
- Once tooling exists, document the actual setup and check commands in README.md. Until then, do not invent commands or claim tests passed. Report what ran, what did not, and any limitations.

## Data and output safety

- Treat the external StatsBomb checkout and all raw datasets as read-only. Never edit, delete, move, or reformat source match files as part of processing.
- Write derived data and model outputs separately from raw data. Use distinct run paths; do not overwrite another person's results.
- Do not add raw datasets, bulk derived tables, model binaries, virtual environments, credentials, or secrets to Git by default. Add appropriate ignore rules when these outputs are introduced.
- Start with local data and targeted reads; avoid automatic bulk downloads or scanning the entire dataset for a small inspection task.
- Before publishing data-derived work, follow the source README/license, including StatsBomb attribution and logo requirements. Do not assume that code licensing grants redistribution rights to data.

## When approval is required

Existing authorization in the current request or conversation counts; do not ask again.

- Proceed with ordinary reversible edits within the requested scope, read-only inspection, and targeted checks without extra approval.
- Obtain explicit authorization before changing raw datasets, modifying another checkout, deleting/overwriting shared results, rewriting shared Git history, pushing/publishing/uploading work, or starting paid resources or substantial new downloads.
- Confirm material scope changes, such as introducing 360 processing, sequence models, or a web application. Routine implementation choices do not need approval.
- If approval is needed, first finish independent authorized work and present the exact proposed action and its consequences.

## Handoff

End with a short summary of changed files, checks/results, and remaining work. Update README.md when implementation makes its status or commands outdated. No separate progress log is required.
