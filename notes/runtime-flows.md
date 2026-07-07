---
type: flow
tags:
  - runtime
  - training
  - inference
---

# Runtime Flows

## Training CLI Flow

`train.py` orchestrates the main pipeline:

1. Instantiate [[data-loader]].
2. Load player metadata and yearly match files.
3. Preprocess matches and build player mappings.
4. Prepare doubled training rows by mirroring player order.
5. Split data via [[dataset-layer]].
6. Build [[model-architecture]].
7. Wrap the model in [[training-module]].
8. Train with PyTorch Lightning callbacks and loggers.

## Inference Flow

`src/inference.py` provides the main prediction wrapper:

1. Load serialized player mappings from pickle.
2. Reconstruct [[model-architecture]] with the saved player count.
3. Restore [[training-module]] from a Lightning checkpoint.
4. Convert player ids and context into model inputs.
5. Delegate to `predict_match()` for probabilities and uncertainty.

## Notebook Flow

`notebooks/tennis_training.marimo.py` exposes the same core training path through UI controls:

- choose year range and min-match threshold
- load and summarize data
- configure model and training hyperparameters
- run training interactively

## Serialization Points

- Player mappings are written by [[data-loader]] to `data/player_mappings.pkl`.
- Model state is written by Lightning checkpoints under `checkpoints/`.
- Training metrics and figures are written under `logs/`.

## Related Notes

- [[data-loader]]
- [[dataset-layer]]
- [[model-architecture]]
- [[training-module]]
- [[inference-layer]]
