---
type: support
tags:
  - notebooks
  - artifacts
---

# Notebooks And Artifacts

## Notebooks

- `notebooks/tennis_training.marimo.py`
  - active interactive training UI
  - mirrors the core training pipeline in notebook form
- `notebooks/exploration.marimo.py`
  - exploratory notebook that reads remote spreadsheet data
  - contains an unparsable cell block, which makes it look more archival than production-ready

## Logged Artifacts

- `logs/atp_p32t32_20260211/`
  - includes TensorBoard event data
  - includes `hparams.yaml` with `lr` and `weight_decay`

## What Is Not Present In The Tracked Tree

- no committed `checkpoints/` directory
- no committed `data/` directory
- no additional experiment metadata outside `logs/atp_p32t32_20260211/`

## Related Notes

- [[runtime-flows]]
- [[repo-drift]]
