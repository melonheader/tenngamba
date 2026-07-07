---
type: overview
tags:
  - repo
  - architecture
---

# Repo Overview

## Purpose

The repository implements a tennis match prediction system built around PyTorch and PyTorch Lightning. The model predicts:

- match winner probability
- match complexity as a 4-class label
- uncertainty estimates during inference

## Top-Level Directories

- `src/`: primary application and model code
- `tests/`: unit and integration coverage for loader, dataset, model, trainer, and pipeline
- `notebooks/`: marimo notebooks for exploration and interactive training
- `logs/`: existing experiment output
- `notes/`: Foam-style knowledge units for this graph

## Runtime Assumptions

- `pyproject.toml` declares Python `>=3.12`.
- Dependency management is set up for `uv`.
- The code expects ATP data under `data/jeffsackmann/tennis_atp`.
- The tracked tree currently does not show `data/` or `checkpoints/`, so those appear to be expected runtime assets rather than committed source.

## Primary Notes

- [[runtime-flows]]
- [[source-code-map]]
- [[test-surface]]
- [[repo-drift]]
