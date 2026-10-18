# Working on this project

Two-person COMP 5118F xG project. Read README.md and inspect the Git diff before editing. Preserve teammates' work. The repository currently has a proposal and Python scaffold; models, pipelines, and tests are not implemented yet.

## Keep development small

- Use `src/xg_project/` for reusable code, `tests/` for tests, `results/` for small final outputs and experiment metadata, and `docs/` for writing. Add folders and dependencies only when needed.
- Work on one small task at a time. Prefer simple scripts; do not add frameworks, task boards, extra models, or multi-agent delegation by default.
- Keep the data root configurable. Record source revision, selected matches, filtering, splits, seed, parameters, and dependency versions with results.
- Compare models on the same shots and splits. Group by match; fit preprocessing on training data only. Keep test competitions out of tuning, feature selection, and calibration. Fit calibrators on data unused for base-model fitting.
- Use observed goals as labels. StatsBomb xG is a comparison value. Exclude shot endpoints, save outcomes, goal-assist flags, shot duration, and other post-shot information from features.
- Check field definitions and Boolean/missing conventions; retain shots without linked assist passes with explicit handling. Distinguish plans from implemented features and measured results.

## Checks and data safety

- Use targeted checks. Documentation-only changes need diff/link review, not new tests. For processing code, use small synthetic fixtures for geometry, missing fields, event links, and ordering; smoke-test a few matches before a full run.
- Verify disjoint match splits, aligned evaluation shot IDs, and finite probabilities in [0, 1]. Model changes need a reproducible evaluation. Report exactly what ran; do not claim nonexistent tests passed.
- Treat raw data and the external StatsBomb checkout as read-only. Keep derived data, model binaries, environments, secrets, and bulk run outputs out of normal Git commits. Do not overwrite another person's results.
- Use local data first; avoid unnecessary bulk downloads. Follow source licensing, attribution, non-commercial, and logo requirements when publishing. Ignoring model binaries locally does not remove the course's model-release requirement.

## Approval and handoff

- Proceed with routine reversible work in scope. Existing user authorization counts; do not ask twice.

- Get explicit authorization for raw-data changes, modifications to other checkouts, deletion/overwriting of shared results, shared-history rewrites, pushes/publication, paid resources, or substantial new downloads. Confirm material scope changes such as 360 processing or sequence models.

- Summarize changes and checks briefly; update README.md when status or commands change. After proposal edits, rebuild the local Overleaf ZIP with `python3 scripts/package_proposal.py`. No separate progress log is needed.

  

## Git workflow

- Check status and diff before editing or committing.
- Update with `git pull --ff-only` only when the working tree is clean.
- If histories diverge, inspect the changes; do not automatically reset,
  rebase, or stash teammates' work.
- Keep commits small and stage only files related to the current task.
- Use short branches when working concurrently; Codex branches use `codex/`.
- Never force-push or force-add ignored datasets, models, or credentials.
- Push when the user requests it; existing authorization counts.
