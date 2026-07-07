---
type: testing
tags:
  - tests
  - verification
---

# Test Surface

## Coverage Layout

- `tests/test_data_loader.py`: loader behavior, preprocessing, player mappings, carpet support
- `tests/test_dataset.py`: dataset tensorization, splits, dataloaders
- `tests/test_model.py`: model initialization, forward pass, output shape checks
- `tests/test_trainer.py`: trainer setup, steps, prediction helper, optimizer config
- `tests/test_integration.py`: end-to-end flow using real data

## What The Tests Reveal About Repo Expectations

- Real ATP CSV data is expected to exist locally under the default data path.
- All four surfaces, including Carpet, are part of the intended domain model.
- The trainer is expected to expose uncertainty-aware prediction behavior.

## Current Verification Status

- I could not fully execute the suite in this workspace because no active project test environment was available.
- `pytest` was not installed on the system Python.
- `uv run pytest` could not complete bootstrap cleanly in this restricted environment.

## Apparent Drift

- `tests/test_trainer.py` checks for `train_accuracy`, but the live trainer defines `train_winner_acc` and `train_complexity_acc`.
- Some tests rely on external data assets that are not visible in the tracked tree snapshot.

## Related Notes

- [[repo-drift]]
- [[runtime-flows]]
