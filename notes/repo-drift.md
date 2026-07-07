---
type: drift
tags:
  - docs
  - mismatch
  - risks
---

# Repo Drift

This note tracks visible mismatches between the current codebase shape and surrounding expectations.

## README Drift

- `README.md` references `QUICK_START.md` and `ENHANCEMENTS.md`, but those files are not present.
- The README project structure mentions `demo.py`, `data/`, and `checkpoints/`, but those items are not visible in the tracked tree snapshot.
- `main.py` is currently just a greeting script, so it does not serve as a real project entry point.

## Code Drift

- [[inference-layer]] supports only `Hard`, `Clay`, and `Grass`, while [[data-loader]], [[model-architecture]], and tests all support `Carpet`.
- `src/model_old.py` appears stale and likely non-runnable as-is; it references attention-related helpers that are not initialized in that file's constructor.

## Test Drift

- `tests/test_trainer.py` expects `train_accuracy`, but the live trainer exposes task-specific metric attributes instead.
- Integration tests assume local data availability under the default path.

## Notebook Drift

- `notebooks/exploration.marimo.py` includes an unparsable cell and looks disconnected from the current main training stack.

## Operational Drift

- The repository declares a modern `uv` and Python 3.12 setup, but this workspace snapshot does not include a ready-to-run local environment.

## Why This Matters

These drift points do not define the project, but they are important context when deciding which files are authoritative:

- source of truth for behavior: current files in `src/`
- source of truth for intended workflows: `train.py` and `notebooks/tennis_training.marimo.py`
- source of truth for gaps and cleanup candidates: this note
