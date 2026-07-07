---
type: hub
tags:
  - foam
  - repo
  - map
---

# Tenngamba Repo Map

This note is the entry point for the repository knowledge graph.

## Core Hubs

- [[repo-overview]]
- [[runtime-flows]]
- [[source-code-map]]
- [[test-surface]]
- [[notebooks-and-artifacts]]
- [[repo-drift]]

## Current Shape

- The repo is a Python ML project for tennis match prediction and match complexity classification.
- The main execution path is `train.py` -> [[data-loader]] -> [[dataset-layer]] -> [[model-architecture]] -> [[training-module]].
- The main prediction path is `src/inference.py` -> [[inference-layer]] -> serialized mappings and checkpoints.
- The workspace currently contains `src/`, `tests/`, `notebooks/`, `logs/`, and `notes/`.

## Entry Points

- `train.py` is the main training CLI.
- `src/inference.py` is the main inference CLI and library wrapper.
- `notebooks/tennis_training.marimo.py` is the main interactive workflow.
- `main.py` is currently a stub and is not part of the ML pipeline.

## Useful Traversal

- Start with [[repo-overview]] for project intent and filesystem shape.
- Open [[runtime-flows]] to understand how data and control move through the codebase.
- Use [[source-code-map]] as the module index.
- Check [[repo-drift]] before trusting README or test assumptions.
