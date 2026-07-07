---
type: migration
tags:
  - qwen
  - gpu
  - modelling
  - migration
---

# Qwen History GPU Migration

Purpose: move the frozen-Qwen history line to a GPU box with the code, notes,
and lockfile committed, while keeping generated data out of git.

## Current State

- Branch: `crossattn`
- Main module: `src/qwen_history_embeddings.py`
- Entry point: `train-qwen-history-embedding-matchup`
- Frozen encoder: `Qwen/Qwen3-0.6B`
- Current embedding size: `1024`
- Current matchup feature width: `5131`
- Local probe cap: `max_history_points=16`, `max_text_tokens=256`
- Generated artifacts are under `data/research/corrected_path/` and remain
  ignored by git.

## Local Probe Readout

The useful signal is still rare-case rescue, not global accuracy.

| run | test rows | 2:1 upset hits | structured hits | Qwen Brier | structured Brier |
|---|---:|---:|---:|---:|---:|
| probe512 calibrated | 291 | 20/31 | 1/31 | 0.243 | 0.562 |
| probe1024 calibrated | 582 | 11/51 | 9/51 | 0.325 | 0.494 |

For 3:1 favorite-lost rows, probe1024 calibrated hit `4/17` versus structured
GBM `1/17`, with Brier `0.307` versus `0.624`.

## GPU First Command

Start by reproducing the local probe, then scale one knob at a time.

```bash
train-qwen-history-embedding-matchup \
  --model Qwen/Qwen3-0.6B \
  --max-examples 1024 \
  --max-history-points 16 \
  --max-text-tokens 256 \
  --batch-size 8 \
  --output-dir data/research/corrected_path/qwen_history_embeddings_gpu_probe1024
```

If that matches the local story, run a larger timeline-spread probe:

```bash
train-qwen-history-embedding-matchup \
  --model Qwen/Qwen3-0.6B \
  --max-examples 4096 \
  --max-history-points 32 \
  --max-text-tokens 512 \
  --batch-size 8 \
  --output-dir data/research/corrected_path/qwen_history_embeddings_gpu_probe4096
```

## What To Watch

- Keep the primary table on 2:1 and 3:1 favorite-lost slices.
- Do not switch to Qwen hard labels; this path uses hidden states only.
- Do not fine-tune Qwen until frozen embeddings beat scratch history on the
  upset slices at larger sample sizes.
- Cache player embeddings and matchup features; reruns should reuse completed
  parquet files from the same output directory.
- If global fusion remains flat, keep Qwen history as a specialist feature or
  diagnostic rather than forcing it into the main stack.
