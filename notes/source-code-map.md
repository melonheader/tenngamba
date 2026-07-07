---
type: index
tags:
  - source
  - modules
---

# Source Code Map

## Active Modules

- [[data-loader]]: ATP CSV loading, preprocessing, player mappings, training frame preparation
- [[dataset-layer]]: dataset wrapper, train-validation split, dataloader creation
- [[model-architecture]]: transformer-style neural architecture with player and context tokens
- [[training-module]]: Lightning module, losses, metrics, logging, uncertainty-enabled prediction
- [[inference-layer]]: checkpoint loading and user-facing prediction helpers

## Entry Scripts

- `train.py`: production training entry point
- `main.py`: placeholder script printing a greeting

## Legacy Or Transitional Code

- `src/model_old.py` appears to be a prior architecture snapshot and is not the active model path

## Cross-Cutting Notes

- [[runtime-flows]]
- [[test-surface]]
- [[repo-drift]]
