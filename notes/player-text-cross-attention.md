---
type: plan
tags:
  - modelling
  - lm
  - point-descriptions
  - cross-attention
---

# Player Text Cross-Attention

## Research Bet

Decoded point-by-point descriptions should be used to learn temporally valid player
state representations. The central question is:

> Can player embeddings learned from prior decoded point descriptions predict future
> match outcomes and match complexity better than a GBM benchmark on stable and
> chronological tabular features?

This makes the GBM a benchmark to beat, not the primary modelling path.

## Updated Research Path

1. Keep the leakage-safe chronological dataset as the non-negotiable foundation.
2. Maintain a GBM on stable pre-match tabular features as the benchmark floor.
3. Learn player latent representations from decoded point-by-point histories.
4. Use attention/cross-encoder modelling for the matchup interaction:
   - player A prior point-description tokens
   - player B prior point-description tokens
   - surface and match context tokens
   - cross-attention from each player history to the opponent history and context
5. Predict both winner probability and match complexity as first-class targets.
6. Compare globally and by slices where point descriptions should matter most:
   - sparse conventional history
   - surface-specific style differences
   - serve-dominant versus rally-dominant matchups
   - late-career and rapidly changing player states

## Architecture Direction

The preferred model shape is:

```mermaid
flowchart LR
    A["Prior decoded point text for player A"] --> EA["Player A text encoder"]
    B["Prior decoded point text for player B"] --> EB["Player B text encoder"]
    C["Surface / context"] --> EC["Context embedding"]
    EA --> X["Cross-attention matchup encoder"]
    EB --> X
    EC --> X
    X --> W["Winner probability"]
    X --> P["Expected total points"]
```

The model should not read the target match's point descriptions when predicting
that same target match. Target-match points are only added to each player's
history after the prediction row is emitted.

## Current Implementation

The first executable slice is `src.text_history_cross_encoder`.

It:

- reads `event_encoder_points.parquet`, whose tokens are derived from decoded
  point descriptions
- attaches player names from the match table
- builds player A and player B histories using only prior matches
- stores role information so the same point text is represented differently when
  a player served versus returned
- stores whether each historical point token came from the same surface as the
  target match
- stores a same-surface recency bucket for every historical point token, crossing
  target-surface match status with recent, medium, stale, and old history windows
- embeds stable player age, height, and hand buckets for both players
- embeds match-context tokens for season, round, tour, and same-country status
- adds a metadata-conditioned cold-start residual prior for sparse 0-499
  prior-point player histories, using player metadata and match context as a
  correction to the text-derived player state
- encodes each player's token history with a compact Transformer encoder
- applies multi-head cross-attention between the two player histories plus
  surface context
- optionally adds an in-batch same-player contrastive auxiliary loss over player
  embeddings during training
- optionally upweights the reliable target slices currently worth testing:
  grass with 100-499 prior points, or short/medium target match shape with
  100-499 prior points
- optionally runs an older-window versus recent-window player-history view
  pretraining phase before supervised matchup fine-tuning, with optional
  hard-negative batching by surface, tour, hand, and history depth
- optionally applies a sparse-history same-player contrastive loss directly to
  learned point-text summary embeddings for 0-499 prior-point player histories
- predicts winner logit and expected total points

Command:

```bash
train-text-history-cross-encoder
```

Default output artifacts:

- `data/research/corrected_path/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_cross_encoder_predictions.parquet`
- `data/research/corrected_path/text_history_cross_encoder_slice_results.json`
- `data/research/corrected_path/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_player_embeddings.parquet`
- `data/research/corrected_path/text_history_player_embedding_diagnostics.json`
- `data/research/corrected_path/text_history_future_star_diagnostics.json`
- `data/research/corrected_path/text_history_heldout_star_diagnostics.json`
- `data/research/corrected_path/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/text_history_contrastive_weighted/`
- `data/research/corrected_path/fusion_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_pre_cross_contrastive/`
- `data/research/corrected_path/fusion_pre_cross_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_grouped_contrastive/`
- `data/research/corrected_path/fusion_grouped_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_view_pretrain/`
- `data/research/corrected_path/fusion_view_pretrain_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_hard_negative_view_pretrain/`
- `data/research/corrected_path/fusion_hard_negative_view_pretrain_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_head/`
- `data/research/corrected_path/fusion_sparse_head_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_weighted_view_pretrain/`
- `data/research/corrected_path/fusion_sparse_weighted_view_pretrain_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_recency_pool/`
- `data/research/corrected_path/fusion_recency_pool_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_cold_start_prior/`
- `data/research/corrected_path/fusion_cold_start_prior_text_history/fusion_results.json`
- `data/research/corrected_path/fusion_cold_start_prior_diagnostic_text_history/fusion_results.json`
- `data/research/corrected_path/fusion_cold_start_prior_calibrated_text_history/fusion_results.json`
- `data/research/corrected_path/fusion_cold_start_prior_embedding_summary_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary/`
- `data/research/corrected_path/fusion_sparse_summary_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_contrastive/`
- `data/research/corrected_path/fusion_sparse_summary_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_pretrain_freeze/`
- `data/research/corrected_path/fusion_sparse_summary_pretrain_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_path_freeze/`
- `data/research/corrected_path/fusion_sparse_summary_path_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_trajectory/`
- `data/research/corrected_path/fusion_sparse_summary_trajectory_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_next_window/`
- `data/research/corrected_path/fusion_sparse_summary_next_window_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_profile_ranking/`
- `data/research/corrected_path/fusion_future_profile_ranking_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_text_ranking/`
- `data/research/corrected_path/fusion_future_text_ranking_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_path_freeze/`
- `data/research/corrected_path/fusion_future_text_pretrain_path_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze/`
- `data/research/corrected_path/fusion_future_text_pretrain_encoder_freeze_text_history/fusion_results.json`

## Current Full Benchmark

The current full run uses pre-2018 training rows, 2018-2019 validation rows, and
2020+ test rows:

| Model | Winner Accuracy | ROC AUC | Log Loss | Total Points MAE |
| --- | ---: | ---: | ---: | ---: |
| Text-history cross encoder | 0.5933 | 0.6405 | 0.6601 | 44.37 |
| Text-history + target-slice weighting | 0.6139 | 0.6654 | 0.6533 | 43.23 |
| Text-history + cold-start prior | 0.6209 | 0.6669 | 0.6516 | 44.06 |
| Snapshot-set model over cold-start embeddings | 0.6300 | 0.6761 | 0.6460 | 44.87 |
| GBM structured floor | 0.6387 | 0.6941 | 0.6440 | 45.69 |
| GBM structured + point aggregates | 0.6427 | 0.6944 | 0.6457 | 44.75 |

Interpretation: the metadata-aware cross-attention text-history model improves
winner prediction over the flat-history and recency-only runs, and the
cold-start-prior variant narrows the winner gap substantially. It still does not
beat the GBM winner benchmark, but it beats both GBM baselines on total-points
MAE, which supports the bet that decoded point histories learn match shape and
style before they fully learn strength.

When added to the calibrated fusion stack, the text-history probability improves
the final model to 0.6423 accuracy, 0.6987 ROC AUC, 0.6301 log loss, and 0.2201
Brier score on the 2020+ test split. That is currently stronger than the stack
without text-history, so the point-history representation is now useful as a
complementary winner signal even though it is not yet the best standalone
predictor.

The target-slice weighted run used `--target-slice-weight 2`, upweighting 398
train rows per epoch in the reliable target gates. It improved standalone
text-history metrics and the intended slices, but calibrated fusion fell to
0.6406 accuracy, 0.6917 ROC AUC, 0.6356 log loss, and 0.2225 Brier. Treat it as
a useful slice-specialist result, not the new fusion default.

The first snapshot-set model is the cleanest downstream use of learned player
embeddings so far. It consumes each player's recent pre-match embedding
snapshots from the cold-start-prior encoder and trains a small set model over
the two player histories. It improves calibrated standalone winner probability,
especially for 100-499 prior-point histories, but it does not preserve the
complexity-head advantage. Adding its raw and Platt-calibrated probabilities to
the existing fusion stack improves accuracy to 0.6439, but ROC AUC and log loss
remain below the older main fusion, so this is not yet the replacement fusion
interface. Its learned player states do carry future-potential signal:
embedding-only early-history star-excluded ROC AUC is 0.752 versus 0.610 for
context-only, but this still trails the future-text encoder-freeze embedding
probe at about 0.810. A same-roster potential auxiliary on the snapshot model
only nudges early-history potential ROC to 0.762 while worsening calibrated
winner log loss and total-points MAE, so the next potential path should use true
held-out-star supervision rather than another same-roster auxiliary.

The prediction export also writes `text_history_player_embeddings.parquet`, with
one time-stamped 64-dimensional embedding per player per matchup side for the
validation/test rows. These rows are produced from prior point histories only,
which makes them suitable for exploratory player-state analysis.

## Slice Readout

The saved prediction artifact enables slice diagnostics:

- Overall validation/test: 6,382 rows, 0.594 winner accuracy, 0.640 ROC AUC,
  43.76 total-points MAE.
- Grass is the strongest surface slice: 0.656 winner accuracy and 0.701 ROC AUC.
- Clay is weakest by ROC AUC, while hard is intermediate.
- The 100-499 prior-point history-depth bucket has the strongest ROC AUC.
- Very deep histories recover after metadata grounding but remain weaker for
  total-points MAE.
- Short and medium matches have better winner discrimination than long matches.
- Target-slice weighting improves the named gates: `grass + 100-499` rises from
  0.666 to 0.707 ROC AUC, and `short/medium + 100-499` rises from 0.671 to
  0.738 ROC AUC. The exact three-way intersection still has only 74 rows and
  remains inspection-only.

The current architecture now makes recency and player-state drift explicit
instead of treating the last `max_history_tokens` as a flat memory. It also adds
basic player and match-context grounding without using Elo, win rates, or other
engineered performance-history features from the GBM baseline. The next full
model step should test whether this representation can help calibrated fusion
or whether the winner head needs separate pretraining from the complexity head.

The companion `text_history_player_embedding_diagnostics.json` artifact is the
first pass at the [[AYYLMAO]] "potential" idea. It computes nearest-prior-star
cosine similarity using only star embeddings that occurred before each candidate
row. This is chronological and useful for inspection, but it is not yet a
rigorous star-likelihood metric because known stars were still present during
representation learning. The stronger experiment is leave-star-out or
future-star-labelled evaluation.

`text_history_future_star_diagnostics.json` adds that first measurable gate over
the existing embeddings. It labels rows from a broader known-star roster as
positives, excludes each candidate player from its own prior-star reference set,
and asks whether nearest-prior-star similarity ranks those positives above
controls. The current result is negative: all-row ROC AUC is 0.267, and
early-history ROC AUC is 0.425. This argues against using raw cosine proximity
as a star-potential score and points toward contrastive player-history
pretraining or a retrained star-excluded evaluation.

`text_history_heldout_star_diagnostics.json` is stricter: each fold withholds a
subset of known stars from the reference anchor set, then scores those held-out
stars against controls. Its macro all-row ROC AUC is 0.305, and early-history
ROC AUC is 0.451. That makes the negative result hard to hand-wave away: the
current supervised matchup embeddings are not organized around star potential.
The next architecture experiment should introduce a representation objective,
not another cosmetic proximity readout.

`text_history_contrastive_diagnostics.json` adds the first representation gate:
given a query row, retrieve the same player's latest prior embedding from a pool
of prior player embeddings. Overall top-1 retrieval is 0.125 and top-5 retrieval
is 0.201, but deep 2,000+ point histories reach 0.423 top-1 and 0.559 top-5.
Sparse histories remain weak, so contrastive player-history pretraining should
focus on making early and medium histories preserve player identity/style before
the matchup head consumes them.

The trainer now supports this experiment directly through `--contrastive-weight`
and `--contrastive-temperature`. A bounded 128-example smoke run with weight
0.1 and temperature 0.2 completed with a nonzero contrastive loss and 38
positive contrastive rows, proving the training path works. The next meaningful
benchmark is a full contrastive-weighted run followed by the same prediction,
contrastive retrieval, and held-out-star diagnostics.

That full run has now completed. It improved standalone text-history test
accuracy from 0.593 to 0.597 and total-points MAE from 44.37 to 43.83, but it
did not improve calibrated fusion or the contrastive retrieval gate. Overall
same-player top-1 retrieval fell from 0.125 to 0.121, and sparse-history top-5
fell from 0.061 to 0.049. The useful design conclusion is that a naive in-batch
same-player auxiliary loss is too blunt. The next representation experiment
should use deliberate history augmentations, time-window positives, and hard
negative sampling before fine-tuning the matchup head.

The auxiliary loss was also moved from post-cross matchup embeddings to pre-cross
player-state embeddings. That cleaner target still did not solve the geometry:
test accuracy fell to 0.591, same-player top-1 retrieval stayed around 0.121,
and calibrated fusion fell to 0.641 accuracy with 0.6975 ROC AUC. This confirms
that the blocker is not merely where the loss attaches; it is the construction
of positives and negatives.

Player-grouped contrastive batches were then added so same-player positives are
deliberate rather than incidental. This increased positive contrastive rows to
about 4,100 per epoch, but it damaged the standalone winner model: test accuracy
fell to 0.570 and ROC AUC to 0.602. Total-points MAE improved to 43.43, and
calibrated fusion accuracy reached 0.643, but fusion log loss worsened to
0.631965 and ROC AUC fell to 0.6964. The retrieval diagnostic tells the same
story: deep 2,000+ point histories recover to 0.424 top-1 and 0.559 top-5, but
sparse 0-99 histories remain at 0.019 top-1 and medium 100-499 histories remain
at 0.029 top-1. More repeated-player rows are therefore not enough. The next
representation experiment should build better same-player views, separated
time-window positives, and hard negatives by surface, tour, hand, or style.

That next experiment is now implemented. The trainer can pretrain the pre-cross
player-state encoder on older-window versus recent-window views from the same
prior player history before supervised matchup fine-tuning. The loss is
multi-positive, so additional same-player rows in a batch are positives rather
than accidental negatives. A bounded smoke run with one view-pretraining epoch
and 160 timeline-spread examples produced 96 paired-view rows and nonzero
pretraining loss. The implementation gate is passed; the research gate remains
the full chronological benchmark and the same sparse/medium same-player
retrieval diagnostics.

The full view-pretraining benchmark has now completed. It used 5,450 paired-view
rows for one representation pretraining epoch, then the usual three supervised
matchup epochs. Standalone test accuracy reached 0.595, ROC AUC 0.636, log loss
0.6639, and total-points MAE 44.14. That is a small accuracy and MAE improvement
over the main checkpoint, but weaker ROC AUC and log loss. Calibrated fusion
reached 0.643 accuracy, 0.630550 log loss, 0.220250 Brier, and 0.6982 ROC AUC:
accuracy is slightly higher than the main fusion, but probability quality is
not better.

The representation gate still fails where it matters. Overall same-player
retrieval is 0.122 top-1 and 0.201 top-5. Sparse 0-99 histories are 0.022 top-1
and 0.059 top-5; medium 100-499 histories are 0.028 top-1 and 0.084 top-5. Deep
2,000+ histories remain much stronger at 0.418 top-1 and 0.552 top-5. This means
chronological positive views alone are not enough. The next architecture step
should introduce explicit hard negatives by surface, tour, hand, and history
depth so the embedding space learns style-relevant distinctions rather than
collapsing toward nearest generic players.

That hard-negative path is now implemented for the view-pretraining phase. With
`--view-pretrain-hard-negatives`, batches are built from player-history views
that match on target surface, tour, player hand, and prior-history depth bucket,
while preferring different players as negatives. A bounded smoke run with 160
timeline-spread examples produced 96 paired-view rows, nonzero pretraining loss,
and 3 batches containing matched-context different-player negatives. The next
research gate is the full chronological hard-negative view-pretraining run and
the same retrieval, winner, complexity, fusion, and held-out-star diagnostics.

The full hard-negative view-pretraining benchmark has now completed. It used
5,450 view rows, 5,504 positive rows across augmented batches, and 86
hard-negative batches. Standalone test accuracy was 0.593, ROC AUC 0.634, log
loss 0.6632, and total-points MAE 43.99. This improves total-points MAE versus
the main checkpoint and slightly improves log loss versus plain view pretraining,
but it does not improve winner discrimination.

The representation readout improved but did not cross the sparse-history gate.
Overall same-player retrieval rose to 0.128 top-1 and 0.211 top-5. Medium
100-499 histories improved to 0.033 top-1 and 0.089 top-5, while deep 2,000+
histories reached 0.427 top-1 and 0.558 top-5. Sparse 0-99 histories worsened
to 0.019 top-1. Held-out-star macro ROC AUC improved to 0.374 overall and 0.487
for early-history rows, still below a usable potential signal. Calibrated fusion
reached 0.643 accuracy, 0.630511 log loss, 0.220202 Brier, and 0.6981 ROC AUC,
which remains weaker than the main text-history fusion on ROC AUC. The next
architecture step should be sparse-history-aware: either a separate sparse
history pooling/head, a metadata-conditioned cold-start prior, learned recency
decay, or an objective that explicitly upweights 0-99 and 100-499 history-depth
examples.

The first sparse-history-aware head is now implemented and benchmarked. The
model embeds each player's prior-history depth bucket and mixes a sparse-specific
winner head only for matchups where at least one player has 0-499 prior points;
500+ history matchups keep the base winner head. The prediction artifact now
exports `base_winner_probability`, `sparse_winner_probability`, and
`sparse_winner_gate`. The gate behaves as intended: mean gate is about 0.40 for
0-99 and 100-499 rows and 0.0 for 500+ rows.

The full sparse-head run reached 0.598 test accuracy, 0.640 ROC AUC, 0.6635 log
loss, and 44.02 total-points MAE. Calibrated fusion reached the best accuracy
so far, 0.644, but probability quality was weaker than the main fusion: 0.630809
log loss, 0.220340 Brier, and 0.6977 ROC AUC. The embedding gate still fails:
overall same-player retrieval is 0.120 top-1 and 0.190 top-5; sparse 0-99
histories are 0.020 top-1 and 0.048 top-5; medium 100-499 histories are 0.029
top-1 and 0.067 top-5. This is a useful supervised head improvement, not a
solution to the latent player-representation problem. The next step should pair
the sparse head with a representation loss that explicitly upweights sparse and
medium history examples.

That weighted representation experiment has now completed. The view-pretraining
loss supports `--view-pretrain-early-history-weight`; the full run used a 3x
weight for 0-99 and 100-499 history-depth rows, hard-negative view batches, and
the sparse-specific winner head. It recorded 12,354 weighted positive rows from
5,504 raw positive rows. Standalone test metrics were 0.592 accuracy, 0.638 ROC
AUC, 0.6627 log loss, and 43.88 total-points MAE. Fusion fell to 0.641 accuracy,
0.630891 log loss, 0.220389 Brier, and 0.6975 ROC AUC.

This is a useful negative result. The sparse gate became more active, with mean
gate about 0.57 for both 0-99 and 100-499 history buckets, but same-player
retrieval still did not clear the gate: overall 0.125 top-1 and 0.196 top-5,
sparse 0-99 histories 0.019 top-1 and 0.050 top-5, medium 100-499 histories
0.029 top-1 and 0.070 top-5. Simple weighting makes the model listen harder to
sparse rows but does not teach stable sparse-history player geometry. The next
architecture step should change the pooling or initialization itself, such as
learned recency pooling or a metadata-conditioned cold-start prior.

Learned recency/content pooling is now implemented and benchmarked. The pooling
layer starts equivalent to masked mean pooling because its content and
recency-bucket scores are zero-initialized, then learns how much to emphasize
historical points by token content and same-surface recency bucket. The full run
reached 0.593 test accuracy, 0.636 ROC AUC, 0.6661 log loss, and 43.68
total-points MAE. The validation/test slice export reports 43.09 total-points
MAE. Calibrated fusion reached the best accuracy so far, 0.645, but probability
quality was weaker than the main fusion: 0.631175 log loss, 0.220475 Brier, and
0.6973 ROC AUC.

This is another mixed result. Learned pooling improves the match-complexity
head and raises sparse-gate usage to about 0.67 in the 0-99 and 100-499 history
buckets, but it still does not solve player geometry. Overall same-player
retrieval is 0.121 top-1 and 0.189 top-5; sparse 0-99 histories are 0.018
top-1 and 0.054 top-5; medium 100-499 histories are 0.028 top-1 and 0.066
top-5. The next architecture step should move to a metadata-conditioned
cold-start prior or richer point-text summary encoder for sparse histories,
not more simple pooling or weighting.

That metadata-conditioned cold-start prior is now implemented. It is a residual
delta applied to each player's pre-cross and post-cross state when that player's
prior history is sparse, 0-499 prior points. The prior reads age, height, hand,
history-depth, surface, season, round, tour, and same-country context. Its
delta layer is zero-initialized, so a fresh model starts exactly as the learned
pooling model and must earn any cold-start correction during training. Prediction
exports now include `cold_start_gate_a` and `cold_start_gate_b`, making it
possible to audit whether the prior is active on the intended sparse-history
rows. A bounded train/export smoke run completed with 6,382 validation/test
prediction rows and nonzero cold-start gates only in the 0-99 and 100-499
history-depth buckets.

The full cold-start-prior benchmark has now completed. Standalone test metrics
are 0.621 accuracy, 0.667 ROC AUC, 0.6516 log loss, and 44.06 total-points MAE.
This is the strongest standalone text-history winner model so far. It narrows
the GBM structured-floor accuracy gap to about 0.018 and still beats both GBM
baselines on match-complexity MAE.

The representation gate also improves, though not enough to declare the sparse
embedding problem solved. Overall same-player retrieval reaches 0.135 top-1 and
0.235 top-5. Sparse 0-99 histories improve to 0.027 top-1 and 0.074 top-5;
medium 100-499 histories improve to 0.037 top-1 and 0.098 top-5. Held-out-star
macro ROC AUC improves to 0.378 overall and 0.528 for early-history rows.
Cold-start gates are active only where intended, averaging about 0.74 in the
0-99 bucket and 0.56-0.64 in the 100-499 bucket, with 0.0 for 500+ histories.

The tradeoff is fusion calibration. Calibrated fusion with the cold-start-prior
text-history probability reaches 0.645 accuracy, but only 0.6960 ROC AUC and
0.6322 log loss, worse probability quality than the main text-history fusion.
Three follow-up fusion audits are now complete. Adding base/sparse probabilities
and sparse/cold-start gates to the scaled logistic fusion inputs worsened fusion
to 0.641 accuracy, 0.6895 ROC AUC, and 0.6380 log loss. Adding a
validation-fitted Platt calibration of the text-history probability slightly
improved standalone text-history log loss, 0.6507 versus 0.6516, but did not
recover fusion quality. Adding compact cold-start embedding geometry features,
including cosine, dot product, distances, norms, and aggregate difference/product
summaries, also failed: 0.642 accuracy, 0.6873 ROC AUC, and 0.6403 log loss.

The next step should not be more pooling, scalar fusion diagnostics, or shallow
embedding geometry features. The cold-start prior is a better standalone
text-history model and a better representation gate, but the current fusion
interface cannot exploit it cleanly. The next architecture step should train a
dedicated representation model on cold-start embeddings or build a richer
sparse-history point-text summary encoder.

The first sparse-history point-text summary encoder is now implemented and
benchmarked. It uses learned summary queries to attend over each encoded point
history, then applies a zero-initialized residual delta only for 0-499
prior-point players. Gates activate where intended: about 0.76 in 0-99 rows,
0.57-0.65 in 100-499 rows, and 0.0 for 500+ histories.

The result is mixed-negative. Standalone test metrics are 0.617 accuracy, 0.664
ROC AUC, 0.6540 log loss, and 43.94 total-points MAE. Fusion reaches only 0.643
accuracy, 0.6923 ROC AUC, and 0.6356 log loss. Same-player retrieval is roughly
flat-to-worse versus the cold-start prior: 0.135 top-1 and 0.230 top-5 overall,
0.071 top-5 for 0-99 histories, and 0.038 top-1 for 100-499 histories. The
interesting signal is held-out early-star ROC, which improves to 0.540, but that
is still too weak to use as a potential score. The next summary experiment
should add an explicit representation objective for sparse histories, not just
another residual pathway.

That explicit summary-representation path is now implemented. The trainer
exposes `--summary-contrastive-weight` and `--summary-contrastive-temperature`,
using the pre-cross learned summary embeddings rather than the matchup-conditioned
player states. The loss filters to 0-499 prior-point rows before applying
same-player contrastive learning, so deep histories cannot dominate the training
signal. A bounded 192-example grouped-positive smoke run completed with nonzero
summary contrastive loss, 3.829, and 16 sparse positive rows. The implementation
gate is passed; the next research gate is a full chronological benchmark with
the usual winner, complexity, same-player retrieval, held-out-star, and fusion
diagnostics.

The full sparse-summary-contrastive benchmark is now complete. The training path
is active at scale: summary contrastive loss falls from 4.545 to 3.825 across
three epochs, with roughly 2,740-2,765 sparse positive rows per epoch. The result
is useful but not a win. Standalone winner metrics fall to 0.613 accuracy, 0.658
ROC AUC, and 0.6669 log loss, while total-points MAE improves to 43.65. Fusion
also regresses to 0.638 accuracy, 0.6911 ROC AUC, and 0.6365 log loss.

The representation readout moves in the intended direction but not far enough:
overall same-player retrieval reaches 0.136 top-1 and 0.234 top-5; sparse 0-99
histories reach 0.0266 top-1 and 0.0739 top-5; medium 100-499 histories reach
0.0434 top-1 and 0.1104 top-5. Held-out early-star ROC rises to 0.546. This is
a partial-positive for the geometry and a negative for coupled end-to-end
prediction. The next architecture step should decouple the representation and
matchup objectives: pretrain/freeze or distill the sparse summary encoder, then
train a lighter matchup head, instead of asking one run to optimize sparse
identity geometry, winner probability, and calibration at once.

The decoupled pretrain/freeze path is implemented and smoke-tested. The trainer
now exposes `--summary-pretrain-epochs` and `--summary-pretrain-freeze-encoder`.
The pretraining phase optimizes sparse-only same-player summary contrastive loss
before supervised matchup training; the freeze option then locks the pretrained
text/summary encoder and rebuilds the optimizer for the remaining matchup
modules and heads. A bounded 192-example command-line run completed with
pretrain loss 3.618 and 18 sparse positive rows. The next full benchmark should
test this path without simultaneous supervised summary contrastive loss, then
judge whether freezing preserves the modest retrieval gains while reducing the
winner/fusion regression.

The full pretrain/freeze benchmark is now complete, and it is another instructive
partial negative. One sparse-summary pretraining epoch produced 2,756 sparse
positive rows, then the text/summary encoder was frozen for three supervised
epochs. Standalone prediction recovers some calibration versus the coupled
summary-contrastive run: 0.619 accuracy, 0.657 ROC AUC, 0.6596 log loss, and
44.16 total-points MAE. Fusion also partially recovers to 0.641 accuracy, 0.6923
ROC AUC, and 0.6354 log loss.

But freezing gives back the representation gains. Same-player retrieval falls
to 0.131 top-1 and 0.224 top-5 overall; sparse 0-99 histories are only 0.0208
top-1 and 0.0556 top-5; medium 100-499 histories are 0.0334 top-1 and 0.0848
top-5. Held-out early-star ROC is 0.538. The conclusion is that full
text/summary freezing is too blunt. The next decoupling attempt should either
freeze only the summary-query pathway while allowing the shared history encoder
and matchup layers to adapt, or export sparse-summary embeddings into a separate
lightweight matchup model instead of forcing all objectives through one model.

The selective summary-path freeze option is implemented and smoke-tested. The
trainer now exposes `--summary-pretrain-freeze-summary-path`; after sparse
summary pretraining it freezes only `summary_queries`, summary attention,
summary normalization, summary delta, and summary gate. The shared token/history
encoder, cross-attention, cold-start prior, and prediction heads remain
trainable. A bounded 192-example run completed with pretrain loss 3.897 and 18
sparse positive rows. The next full benchmark should test this option, because
it is the least invasive way to preserve the summary representation objective
while still letting the matchup model adapt to winner and complexity targets.

The full selective summary-path-freeze benchmark is now complete. It is the best
sparse-summary decoupling result for standalone winner probability: 0.620
accuracy, 0.670 ROC AUC, 0.6517 log loss, 0.2293 Brier, and 44.32 total-points
MAE. Fusion improves versus the coupled and full-freeze summary variants, to
0.641 accuracy, 0.6935 ROC AUC, and 0.6346 log loss, but it still trails the
main text-history fusion.

The representation readout remains mixed. Sparse 0-99 retrieval improves versus
full-freeze to 0.0249 top-1 and 0.0714 top-5, and held-out early-star ROC rises
to 0.554, the best sparse-summary-family value so far. Medium 100-499 histories
remain weak, at 0.0329 top-1 and 0.0895 top-5, and overall retrieval remains
0.132 top-1. This suggests same-player identity is too weak as the only
sparse-summary representation objective. The next model should add a
future-outcome or trajectory target for sparse summaries, such as next-window
surface-form bucket prediction, future complexity/total-points pairing, or a
future-match contrastive objective, while keeping selective summary-path
freezing as the safer decoupling mechanism.

The first future-outcome sparse-summary objective is now implemented. The model
has summary-level player-side heads for the upcoming match winner and normalized
total points, and the trainer exposes `--summary-trajectory-weight`. The
auxiliary loss applies only to 0-499 prior-point player sides, making it a
trajectory target for sparse summaries rather than another identity-retrieval
loss. A bounded 192-example command-line smoke run with selective
summary-path pretraining/freeze and `--summary-trajectory-weight 0.1` completed
with trajectory loss 0.847 and 60 sparse player-side rows. The next full
benchmark should test whether this future-outcome signal improves the 100-499
history bucket without giving back the selective-freeze calibration gains.

The full trajectory benchmark is now complete, and it clarifies the tradeoff.
With selective summary-path freeze plus `--summary-trajectory-weight 0.1`, the
trajectory loss trains at scale, falling from 0.760 to 0.745 over three epochs
with 2,841 sparse player-side rows per epoch. Standalone accuracy improves to
0.628 and total-points MAE improves to 43.42, making this the strongest
sparse-summary-family run for those two supervised metrics.

The representation story does not improve. ROC AUC is 0.665 and log loss is
0.6532, worse than the selective summary-path-freeze run; calibrated fusion
falls to 0.640 accuracy, 0.6923 ROC AUC, and 0.6354 log loss. Same-player
retrieval remains weak, with 0.132 top-1 overall, 0.062 top-5 for 0-99 histories,
and 0.031 top-1 for 100-499 histories. Held-out early-star ROC falls to 0.499.
This says same-target trajectory supervision helps the prediction surface and
complexity head, but it is not the right representation target. The next
trajectory objective should be temporally separated: next-window form,
next-k-match surface-form bucket, future complexity profile, or future-match
contrastive positives built after the current prediction point.

The trajectory objective is now corrected to that temporally separated shape.
When `--summary-trajectory-weight` is enabled, future labels are added only after
the chronological train split, using each player's next
`--summary-trajectory-window-matches` appearances inside the training period.
The summary heads predict next-window win rate and mean total points for sparse
0-499 prior-point player sides, and sides without a future training-window
appearance are masked out. A bounded 192-example smoke run with window size 3
logged trajectory loss 0.780 over 13 sparse future-window player-side rows. The
next full benchmark should test this no-validation/test-leakage objective against
the same-target trajectory run and the selective summary-path-freeze baseline.

The full next-window benchmark is complete. With selective summary-path freeze,
`--summary-trajectory-weight 0.1`, and a three-match future window, the
train-only trajectory loss decreases from 0.724 to 0.717 across three epochs
with 2,517 sparse future-window player-side rows per epoch. Standalone metrics
are 0.628 accuracy, 0.667 ROC AUC, 0.6525 log loss, 0.2300 Brier, and 44.16
total-points MAE. Fusion reaches 0.642 accuracy, 0.6925 ROC AUC, and 0.6352
log loss.

The representation gate improves only marginally. Overall same-player retrieval
is 0.134 top-1 and 0.229 top-5; 100-499 histories improve versus the same-target
trajectory run to 0.0368 top-1 and 0.0904 top-5, but remain far from usable.
Sparse 0-99 histories are 0.0199 top-1 and 0.0673 top-5. Held-out early-star
ROC is 0.515. The conclusion is that next-window scalar prediction is cleaner
than same-target trajectory supervision and slightly better for medium-history
retrieval, but it still is not a strong enough player-representation objective.
The next target should be pairwise or ranking-based over future windows, such as
retrieving a player's future-window summary from the current sparse summary
against hard negatives, or ranking future surface-form/complexity profiles.

That first ranking target is now implemented and benchmarked. The trainer exposes
`--summary-future-profile-ranking-weight` and
`--summary-future-profile-ranking-temperature`; when enabled, current sparse
summary predictions retrieve their own train-only future win-rate/complexity
profile against other future profiles in the batch. The full
`text_history_future_profile_ranking/` run used selective summary-path freeze and
a three-match future window. Ranking loss decreased from 5.248 to 5.167 across
three epochs with 2,517 sparse future-window rows per epoch.

The result is a partial negative. Standalone test metrics fall to 0.620 accuracy,
0.663 ROC AUC, 0.6546 log loss, and 45.83 total-points MAE. Fusion is slightly
better than the scalar next-window run on ROC/log loss, reaching 0.641 accuracy,
0.6944 ROC AUC, and 0.6345 log loss, but it remains below the main text-history
fusion. Representation moves in the intended direction only at the edge:
sparse 0-99 retrieval improves to 0.0257 top-1 and 0.0689 top-5, and held-out
early-star ROC rises to 0.529, but medium 100-499 histories remain weak at
0.0368 top-1 and 0.0926 top-5. The next ranking target should use actual future
point-window summaries or discrete surface-form/complexity buckets, because a
two-number future profile is not rich enough to organize latent player state.

The actual future point-window ranking target is now implemented and benchmarked.
The text-history builder records each target match's player-side point-token
window, and the trainer exposes `--summary-future-text-ranking-weight`,
`--summary-future-text-ranking-temperature`, and
`--summary-future-text-max-tokens`. After the chronological train split, each
sparse current summary retrieves the same player's next-k actual future
point-description window against in-batch negatives. This preserves the
pre-match prediction boundary because future text targets are attached only to
training rows as representation supervision.

The full `text_history_future_text_ranking/` run used selective summary-path
freeze, a three-match future window, and at most 128 future point tokens per
player side. The future-text ranking loss decreased from 4.067 to 4.043 over
three epochs with 2,517 sparse future-window rows per epoch. The result is not a
winner model: test metrics are 0.605 accuracy, 0.658 ROC AUC, 0.6626 log loss,
and 43.55 total-points MAE; calibrated fusion falls to 0.636 accuracy, 0.6910
ROC AUC, and 0.6367 log loss.

The representation result is more nuanced. Same-player retrieval remains weak,
with 0.132 top-1 overall, 0.0199 top-1 for 0-99 histories, and 0.0361 top-1 for
100-499 histories. But held-out early-star ROC rises to 0.559, the best recent
potential-style readout. This suggests future point text is useful signal for
trajectory/potential geometry, but the coupled objective distorts the supervised
matchup model. The next architecture step should decouple the future-text
representation objective: pretrain a sparse-summary encoder to retrieve future
point windows, freeze or distill it, then train a lighter calibrated matchup
head; a lower-weight discrete future surface-form/complexity ranking target is
the other plausible branch.

The first decoupled version is implemented and benchmarked. The trainer now
exposes `--summary-future-text-pretrain-epochs`, which runs future point-window
retrieval before supervised matchup training. The existing freeze switches then
apply to any representation pretraining path, so
`--summary-pretrain-freeze-summary-path` can freeze the summary-query pathway
after future-text pretraining while leaving the shared text encoder and matchup
layers trainable. A bounded smoke run proved the phase separation: future-text
pretraining had nonzero loss over sparse future-window rows, while the later
supervised epoch had no joint future-text auxiliary.

The full `text_history_future_text_pretrain_path_freeze/` run used one
future-text pretraining epoch, summary-path freeze, max 128 future tokens, and a
three-match future window. Pretrain loss was 4.059 over 2,517 sparse
future-window rows. This recovers much of the winner and complexity quality that
the joint future-text objective damaged: test metrics are 0.624 accuracy, 0.664
ROC AUC, 0.6527 log loss, and 44.18 total-points MAE. Calibrated fusion also
recovers to 0.641 accuracy, 0.6932 ROC AUC, and 0.6349 log loss.

The tradeoff is that the potential-style signal weakens. Held-out early-star ROC
falls from 0.559 in the joint future-text run to 0.534, and medium 100-499
same-player retrieval remains weak at 0.035 top-1 and 0.084 top-5. The
architecture lesson is clear enough: decoupling protects supervised prediction,
but freezing only the summary-query path is not enough to preserve the
future-text trajectory geometry. The next branch should freeze the full
future-text-pretrained encoder, distill sparse future-text embeddings into a
separate lightweight matchup model, or switch to a lower-coupling future
surface-form/complexity target.

The full encoder-freeze branch is now benchmarked. It uses the same one-epoch
future-text pretraining setup, but `--summary-pretrain-freeze-encoder` freezes
the token, role, surface, recency, metadata, history encoder, and summary
pathway before supervised matchup training. Future-text pretrain loss is 4.044
over 2,517 sparse future-window rows.

This is the best future-text-family supervised model: 0.626 test accuracy,
0.670 ROC AUC, 0.6520 log loss, 0.2295 Brier, and 43.90 total-points MAE.
Calibrated fusion improves over the summary-path-freeze run to 0.643 accuracy,
0.6942 ROC AUC, and 0.6341 log loss, although it still trails the older main
text-history fusion on probability quality. The representation gate remains the
blocker: held-out early-star ROC falls to 0.521, sparse 0-99 retrieval is 0.0199
top-1, and 100-499 retrieval is 0.035 top-1. Freezing more of the encoder
protects prediction best, but it does not preserve the potential-style geometry.
The next meaningful architecture step is not another freeze variant; it is
distilling future-text-pretrained sparse embeddings into a separate lightweight
matchup model, or training a star-excluded potential objective explicitly.

The first lightweight distillation/probe is now benchmarked in
`text_history_embedding_matchup_future_text_encoder_freeze/`. It exports frozen
player-side embeddings from the full-encoder future-text checkpoint, builds
matchup geometry features between player A and player B, and trains a
chronological GBM probe with validation Platt calibration. This is a useful
negative result: calibrated test metrics are 0.612 accuracy, 0.647 ROC AUC,
0.6608 log loss, and 49.72 total-points MAE. The shallow probe is weaker than
the end-to-end future-text encoder-freeze model, weaker than calibrated fusion,
and weaker than the GBM benchmark. So the next representation step should not
be another cosine/difference/product probe. It should either train a richer
sequence or set model over player-history embedding snapshots, or follow the
[[AYYLMAO]] idea directly with star-excluded future-potential supervision.

That future-potential branch now has its first explicit supervised probe.
`src.text_history_potential` trains fold-level potential probes over learned
pre-match player embeddings. Each fold withholds some known-star players and a
disjoint set of control players, then scores those held-out players as
future-star candidates. On the future-text encoder-freeze embeddings, the
embedding-plus-context probe reaches 0.810 ROC AUC and 0.503 average precision
on early-history rows with at most 500 prior points. The embedding-only ablation
is essentially as strong, 0.809 ROC AUC and 0.500 average precision, while the
context-only control is much weaker early, 0.608 ROC AUC and 0.120 average
precision. This is the first strong evidence that the learned point-history
representation contains star-potential signal beyond raw history depth and
surface context.

The caveat is important: this is a supervised probe over an existing encoder,
not yet a star-excluded retraining of the encoder itself. The next architecture
step should turn the potential probe into a representation objective or train
star-excluded encoder folds, then check whether the potential geometry can
coexist with the winner and complexity heads without damaging probability
calibration.

The first version of that representation objective is now implemented in
`src.text_history_cross_encoder`. The model exposes summary-level player-side
potential logits and the trainer accepts `--summary-potential-weight`; by default
the auxiliary BCE loss is restricted to 0-499 prior-point histories, matching the
early-career potential slice. A bounded 256-example smoke run with
`--summary-potential-weight 0.1 --summary-potential-all-histories` completed
with nonzero potential loss over 154 player-side rows, proving the command path.
The next full benchmark should add a modest potential weight to the best
future-text encoder-freeze setup, then rerun the star-excluded potential probes
and winner/complexity/fusion evaluation. The key question is whether potential
geometry can improve without giving back the calibrated matchup signal.

That full benchmark is complete in
`text_history_future_text_pretrain_encoder_freeze_potential/`. The potential
auxiliary loss trains cleanly, from 0.593 to 0.442 over three epochs, on 2,841
early-history player-side rows per epoch. It slightly improves standalone
accuracy and log loss versus the no-potential future-text encoder-freeze run,
and improves total-points MAE from 43.90 to 43.55. But it does not improve the
representation target that motivated the branch: embedding-only early-history
star-excluded ROC falls from 0.809 to 0.802, average precision from 0.500 to
0.486, and top-decile lift from 4.78 to 4.62. Fusion also slips from 0.6425
accuracy / 0.6942 ROC AUC / 0.6341 log loss to 0.6401 / 0.6935 / 0.6350.

The architecture lesson is sharp: future-potential is a real signal in the
learned point-history embeddings, but a same-roster BCE star label is too blunt
as an in-model representation objective. The next version should train the
potential geometry in the same shape used by the evaluation: star-excluded folds,
or pairwise/listwise ranking of held-out future-star candidates against matched
controls. Keep winner and complexity heads as separate audited targets, because
the potential objective can easily improve one surface while damaging
calibration.

A minimal pairwise potential-ranking objective is now implemented behind
`--summary-potential-ranking-weight`. It reuses the same summary potential logits
but ranks positive future-star player sides above controls inside each training
batch, defaulting to 0-499 prior-point histories. The smoke run completed with
ranking loss over 154 player-side rows and 63 positives. The full benchmark in
`text_history_future_text_pretrain_encoder_freeze_potential_ranking/` trained
cleanly, with ranking loss falling from 0.671 to 0.638 over three epochs on
2,841 early-history player-side rows per epoch. The result is a negative: test
ROC AUC falls to 0.663 versus 0.670 for the no-potential future-text
encoder-freeze run, fusion falls to 0.6375 accuracy / 0.6915 ROC AUC / 0.6361
log loss, and the star-excluded potential probe does not improve. Embedding-only
early-history ROC is 0.806 and average precision is 0.493, still below the
original no-potential probe at 0.809 / 0.500. The [[AYYLMAO]] potential idea
therefore remains alive as an evaluation/probe result, but same-roster
auxiliaries are exhausted for now. The next serious version should train
star-excluded encoder folds or a separate potential encoder whose training
shape matches the held-out-star evaluation.

That star-excluded encoder path now exists as a wrapper, not a new architecture:
`src.text_history_star_excluded` trains ordinary text-history checkpoints after
removing each fold's held-out star players from supervised train rows, then
exports embeddings and runs the fixed held-out potential probe. The full
`text_history_star_excluded_encoder_future_text_full/` run uses the future-text
encoder-freeze recipe across five folds. Mean standalone fold metrics are 0.622
accuracy, 0.662 ROC AUC, 0.6539 log loss, and 44.00 total-points MAE. The
embedding-only fixed potential probe reaches 0.802 early-history macro ROC AUC,
0.482 average precision, and 4.35 top-decile lift. Context-only remains much
weaker, 0.610 ROC AUC and 0.124 average precision, while embedding-plus-context
is essentially identical to embedding-only. This is the strongest evidence so
far that the decoded point-history encoder learns a genuine future-potential
signal, even when the held-out stars were removed from supervised encoder
training.

The reusable potential-score export now exists too. `src.text_history_potential`
can consume the full star-excluded encoder fold manifest through
`run-text-history-potential-probe --star-excluded-results`, train fold-local
potential heads, and write both all time-stamped player-side scores and latest
per-player scores in `text_history_star_excluded_potential_model/`. The early
history slice reaches 0.799 ROC AUC, 0.486 average precision, and 4.49
top-decile lift, while the macro early-history readout remains 0.802 / 0.482 /
4.35. Latest-player rows reach 0.865 ROC AUC and 5.54 top-decile lift. Treat
the raw probabilities as ranking scores for now; `potential_percentile` and
`latest_potential_percentile` are the useful human-facing outputs until a
separate calibration step is added.

The same artifact now writes `text_history_potential_inspection.json` and
`.md`. The latest-player top decile has a 0.211 star rate against a 0.038 base
rate, and the early-history top decile has a 0.359 star rate against a 0.080
base rate. The report also lists the most important misses: high-scored controls
such as Botic Van De Zandschulp and Hubert Hurkacz, plus low-scored known stars
such as Simona Halep and Stan Wawrinka. This is the right next inspection layer
before treating potential as a calibrated probability or adding it to match
fusion.

The latest-player potential report is now the human-facing version of that
score. It exports 892 player rows to CSV and a top-50 Markdown table, with only
percentile bands: 90 `top_decile`, 134 `high`, 223 `watchlist`, and 445
`baseline`. This keeps the [[AYYLMAO]] potential metric useful for exploration
without smuggling it into winner prediction before calibration.

The calibration audit reinforces that boundary. On latest-player rows, the base
star rate is 0.038 while the mean raw score is 0.178, with quantile ECE 0.140.
On early-history rows, the base rate is 0.080 while the mean raw score is
0.163, with ECE 0.083. So the representation is useful for ranking potential,
but the logistic score should not be read as a probability yet.

The slice diagnostic now includes intersections. This matters because the
initial intuition, `grass + 100-499 prior points + short/medium complexity`, is
only 74 rows under the current validation/test export. The broader usable gates
are `grass + 100-499`, with 273 rows and 0.666 ROC AUC, and `short/medium +
100-499`, with 1,013 rows and 0.671 ROC AUC. The next architecture experiment
should tune against those broader gates, then inspect the tiny three-way slice
only as a sanity check.

## Relation To Existing Work

- [[AYYLMAO]] defines the target inference shape: player embeddings
  cross-attended to opponent and court context.
- [[lm-modelling-plan]] records the broader LM path.
- [[model-architecture]] describes the older static player-embedding model; the
  cross-attention text-history model is the updated research direction.
- [[notebooks-and-artifacts]] should include this model once a full benchmark run
  is produced.
