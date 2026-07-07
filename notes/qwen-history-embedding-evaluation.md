---
type: report
tags:
  - modelling
  - evaluation
  - qwen
  - odds
---

# Qwen History Embedding Evaluation

This report covers the frozen Qwen history-embedding probe in
`data/research/corrected_path/qwen_history_embeddings_probe96/`.

The run used `Qwen/Qwen3-0.6B` as a frozen encoder over prior decoded point
history. It sampled 96 matches across the timeline, capped each player history
at 16 decoded point lines and each Qwen input at 256 tokens. The chronological
probe split was 29 train rows, 12 validation rows, and 55 test rows.

This is a CPU feasibility probe, not the full benchmark. No real bookmaker odds
feed exists in the repo, so the odds slices use Elo-implied favorite odds.

## Global Context

Global metrics are secondary; the research question is about odds-breaking
cases.

| model | rows | accuracy | mean prob on actual winner | Brier |
|---|---:|---:|---:|---:|
| structured GBM | 55 | 0.655 | 0.561 | 0.233 |
| frozen Qwen history, calibrated | 55 | 0.509 | 0.503 | 0.275 |
| frozen Qwen history, raw | 55 | 0.491 | 0.497 | 0.277 |
| Qwen hard label | 47 | 0.489 | 0.489 | 0.511 |
| scratch text-history encoder | 55 | 0.582 | 0.557 | 0.225 |
| fusion | 55 | 0.636 | 0.565 | 0.222 |

The frozen Qwen embeddings are not globally competitive in this tiny run. They
sit near random ROC-AUC, and the calibrated probe stays close to 0.5.

## Strong Favorite Slice

For matches where the Elo-implied favorite was at least 2:1, there were 19 test
rows and 3 favorite losses.

| model | rows | hard accuracy | mean prob on actual winner | Brier | rescues vs structured |
|---|---:|---:|---:|---:|---:|
| structured GBM | 19 | 0.737 | 0.611 | 0.207 | - |
| frozen Qwen history, calibrated | 19 | 0.474 | 0.491 | 0.287 | 3 |
| frozen Qwen history, raw | 19 | 0.526 | 0.508 | 0.266 | 2 |
| Qwen hard label | 17 | 0.471 | 0.471 | 0.529 | 1 |
| scratch text-history encoder | 19 | 0.737 | 0.627 | 0.169 | 1 |
| fusion | 19 | 0.842 | 0.646 | 0.163 | 2 |

On all strong-favorite rows, the frozen Qwen embedding probe is weaker than the
existing scratch text-history model and fusion.

## Odds-Breaking Cases

For the key slice, Elo-implied favorite at least 2:1 and favorite lost, there
were only 3 rows.

| model | rows | hard upset hits | mean prob on actual winner | Brier | rescues vs structured |
|---|---:|---:|---:|---:|---:|
| structured GBM | 3 | 0/3 | 0.240 | 0.588 | - |
| frozen Qwen history, calibrated | 3 | 1/3 | 0.444 | 0.333 | 1 |
| frozen Qwen history, raw | 3 | 2/3 | 0.552 | 0.222 | 2 |
| Qwen hard label | 2 | 0/2 | 0.000 | 1.000 | 0 |
| scratch text-history encoder | 3 | 0/3 | 0.319 | 0.465 | 0 |
| fusion | 3 | 0/3 | 0.245 | 0.575 | 0 |

The interesting signal is narrow but real in this probe: raw frozen Qwen
history embeddings rescued 2 of 3 strong-favorite upsets that structured GBM
missed, and assigned the actual winner higher probability than every comparison
model in this slice.

For the stricter 3:1 favorite-lost slice, there were only 2 rows.

| model | rows | hard upset hits | mean prob on actual winner | Brier | rescues vs structured |
|---|---:|---:|---:|---:|---:|
| structured GBM | 2 | 0/2 | 0.249 | 0.580 | - |
| frozen Qwen history, calibrated | 2 | 1/2 | 0.500 | 0.278 | 1 |
| frozen Qwen history, raw | 2 | 1/2 | 0.500 | 0.274 | 1 |
| Qwen hard label | 2 | 0/2 | 0.000 | 1.000 | 0 |
| scratch text-history encoder | 2 | 0/2 | 0.330 | 0.451 | 0 |
| fusion | 2 | 0/2 | 0.264 | 0.547 | 0 |

## Readout

The frozen Qwen history idea is not globally useful yet, but it shows the exact
kind of contrarian signal we were looking for on the tiny odds-breaking slice.
The raw embedding probe is more interesting than the Platt-calibrated version
for upset detection; calibration dampens the signal toward 0.5 because the
validation sample is tiny.

The next useful run is not LoRA. It is the same frozen encoder with a larger
timeline-spread sample, ideally with GPU/MPS visible, using the existing cached
artifact path. Keep the evaluation anchored on the 2:1 and 3:1 favorite-lost
slices before changing model complexity.

## Follow-Up Probes

`probe512` and `probe1024` tested whether the rare-case rescue survived larger
timeline-spread samples. It did, especially for the calibrated frozen-Qwen
history probability.

| run | test rows | 2:1 upset rows | Qwen-history upset hits | structured upset hits | Qwen-history Brier | structured Brier |
|---|---:|---:|---:|---:|---:|---:|
| probe512 calibrated | 291 | 31 | 20/31 | 1/31 | 0.243 | 0.562 |
| probe1024 calibrated | 582 | 51 | 11/51 | 9/51 | 0.325 | 0.494 |

For stricter 3:1 upsets:

| run | rows | Qwen-history upset hits | structured upset hits | Qwen-history Brier | structured Brier |
|---|---:|---:|---:|---:|---:|
| probe512 calibrated | 16 | 9/16 | 1/16 | 0.265 | 0.676 |
| probe1024 calibrated | 17 | 4/17 | 1/17 | 0.307 | 0.624 |

The signal is positive but noisy: probe512 looked much stronger than probe1024,
while both runs still beat structured GBM on Brier for the favorite-lost slices.

The lazy fusion experiment on probe1024 did not justify adding Qwen-history to
the main fusion stack yet:

| model | global Brier | 2:1 upset hits | 2:1 upset Brier |
|---|---:|---:|---:|
| base fusion | 0.2218 | 33/477 | 0.4855 |
| + Qwen-history raw | 0.2218 | 35/477 | 0.4852 |
| + Qwen-history calibrated | 0.2222 | 32/477 | 0.4879 |

Readout: keep exploring frozen Qwen as a specialist rare-case signal, but do
not merge it into the main fusion path yet. The next run should improve runtime
first; completed embedding and feature parquet files are now reused when rerun
from the same output directory.
