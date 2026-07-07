---
type: module
tags:
  - src
  - dataset
---

# Dataset Layer

Source: `src/dataset.py`

## Responsibilities

- Wrap a preprocessed dataframe as a PyTorch `Dataset`
- Materialize tensor columns eagerly for faster item access
- Build train and validation `DataLoader` instances
- Split data either chronologically or randomly

## Expected Columns

- `player_a_idx`
- `player_b_idx`
- `winner_is_a`
- `surface_encoded`
- `court_type`
- `complexity_norm`

## Design Notes

- `winner` is stored as float for BCE loss in [[training-module]].
- `complexity` is stored as integer class labels for cross-entropy loss.
- Time-based validation uses `tourney_date` when available.

## Main Connections

- Consumes frames from [[data-loader]]
- Feeds batches into [[training-module]]
