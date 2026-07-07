---
type: module
tags:
  - src
  - training
---

# Training Module

Source: `src/trainer.py`

## Responsibilities

- Wrap [[model-architecture]] as a Lightning module
- Compute BCE loss for winner prediction
- Compute cross-entropy loss for complexity classification
- Track training and validation metrics
- Generate ROC and PR figures during validation
- Provide MC-dropout-based single-match prediction with uncertainty

## Metrics

- winner accuracy, AUROC, AUPRC
- complexity accuracy, macro AUROC, macro AUPRC

## Prediction Output

`predict_match()` returns:

- win probabilities for both players
- expected total games
- predicted complexity class and class distribution
- epistemic, aleatoric, and total uncertainty
- a derived confidence score

## Main Connections

- Consumes batches from [[dataset-layer]]
- Owns the active use of [[model-architecture]]
- Is loaded from checkpoints by [[inference-layer]]

## Notes

- Validation plots assume access to a logger experiment object compatible with `add_figure()`.
