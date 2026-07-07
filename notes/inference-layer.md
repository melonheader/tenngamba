---
type: module
tags:
  - src
  - inference
---

# Inference Layer

Source: `src/inference.py`

## Responsibilities

- Load persisted player mappings
- Rebuild the model shape for the saved player universe
- Restore the Lightning trainer module from a checkpoint
- Offer prediction helpers for single matches, batches, matrices, and ranking

## Public Helpers

- `predict()`
- `predict_batch()`
- `get_player_strength()`
- `compare_players()`
- `rank_players()`
- `get_player_info()`
- `load_predictor()`

## Inputs And Outputs

- Inputs are raw player ids plus human-readable surface and court labels.
- Outputs are prediction dictionaries produced by [[training-module]] with extra metadata attached.

## Important Coupling

- Assumes mapping pickle schema emitted by [[data-loader]]
- Assumes checkpoint compatibility with [[training-module]]
- Reconstructs [[model-architecture]] using hard-coded default architecture values

## Known Mismatch

- The surface map here handles `Hard`, `Clay`, and `Grass`, while the model and preprocessing pipeline also support `Carpet`. See [[repo-drift]].
