---
type: module
tags:
  - src
  - model
---

# Model Architecture

Source: `src/model.py`

## Responsibilities

- Learn player skill embeddings
- Encode static player attributes from handedness and height
- Encode match context from surface and court vectors
- Run a compact transformer-like block over two player tokens and one context token
- Emit winner logits and 4-class complexity logits

## Shape Summary

- player skill embedding: learnable `nn.Embedding`
- static player features: 2-dim hand one-hot plus piecewise-linear height bins
- context input: 4 surface dims plus 2 court dims
- token stack: `player_a`, `player_b`, `context`

## Outputs

- `winner_logit`
- `complexity_logits`

## Special Behavior

- `add_new_player()` expands the embedding table for unseen players.
- `get_player_embedding()` exposes learned skill vectors for downstream analysis.

## Main Connections

- Receives mappings from [[data-loader]]
- Is trained and evaluated by [[training-module]]
- Is reconstructed inside [[inference-layer]]

## Nearby History

- `src/model_old.py` preserves an older design but is not the active implementation path. See [[repo-drift]].
