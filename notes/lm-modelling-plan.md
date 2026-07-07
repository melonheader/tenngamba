---
type: plan
tags:
  - modelling
  - lm
  - qwen
  - dataset
---

# LM Modelling Plan

This plan follows [[AYYLMAO]]: keep dataset construction reliable first, then use a lightweight local LM to learn from point-by-point tennis descriptions.

## Model Choice

Primary local LM: Qwen3-1.7B.

Fallback local LM: Qwen3-0.6B if memory, training time, or inference latency become painful.

The first LM experiments should be local open-weight runs, so no hosted API key is required. API models can still be used later for comparison, evaluation assistance, or synthetic analysis, but they should not be required for the core project path.

## Core Principle

The model must predict a match from evidence available before that match starts. Point-by-point descriptions from the target match are training labels/evidence for future player representations, not inputs for that same pre-match prediction.

## Data Representation

The raw charting notation in `points.point_description` should be decoded into deterministic event text and structured tokens.

Examples:

- `4n`: wide first serve fault into the net
- `b27`: backhand return down the middle, landing short inside the service boxes
- `f+1`: forehand approach shot to direction 1
- `f2n@`: forehand down the middle into the net as an unforced error

The decoding source of truth is `data/datasets/tis_dataset/point_notation_map.json`.

## Training Artifacts

Create LM-ready examples with:

- match identity and date
- player names, surface, tournament, and round
- score state before the point
- server and point winner
- compact charting code
- decoded human-readable point text

These examples support two downstream uses:

- supervised LM adaptation on tennis point language
- aggregation into player-history summaries for match prediction

## Modelling Stack

### Stage 0: Baseline

Build a GBM predictor from stable and chronological features:

- pre-match derived Elo
- age at match date
- hand, country, height
- surface and tournament context
- recent form and surface-specific form

This is the benchmark to beat.

### Stage 1: Point Encoder

Train a compact encoder on decoded historical point sequences. The target is not only the point outcome; the more important product is a player-style embedding.

Candidate outputs:

- serve preference embedding
- return-depth embedding
- rally tolerance embedding
- pressure/error embedding
- surface-conditioned style embedding

### Stage 2: Matchup Model

Use attention/cross-encoder modelling between player A history, player B history, and context embeddings:

- player A style/history tokens
- player B style/history tokens
- surface, tournament, round, location, date

Prediction heads:

- probability player A wins
- expected total points
- complexity class

### Stage 3: Qwen Adapter

Fine-tune a small Qwen adapter on decoded tennis language and player-history summaries.

The LM should be used as an encoder/reasoner, not as the sole probability calibration mechanism. Calibrate final probabilities separately with validation data.

## Corrected Research Path

0. Build a leakage-safe temporal dataset.
1. Keep a GBM-style baseline without point text as the benchmark to beat.
2. Train text-history encoders over decoded point-by-point descriptions to learn temporally valid player state.
3. Use an attention/cross-encoder matchup model so player A history attends to player B history and court context, and vice versa.
4. Predict both winner probability and match complexity from the cross-attended player states.
5. Fine-tune Qwen3-1.7B with LoRA or use hidden-state extraction as a richer player-history encoder, falling back to Qwen3-0.6B if hardware struggles.
6. Compare against the GBM benchmark globally and by targeted slices; calibrate only after the LM-derived model has meaningful signal.

See [[player-text-cross-attention]] for the formal research bet and the first executable cross-attention implementation.

## Implemented Execution

The current implementation covers the first concrete slice of the corrected path:

- `src.research_features` builds `data/research/corrected_path/time_safe_match_features.parquet`
- `src.research_baselines` evaluates structured-only versus structured-plus-point-aggregate baselines
- `src.point_decode` decodes compact charting notation into deterministic event text
- `src.lm_dataset` creates LM-ready decoded point examples, with deterministic timeline-spread selection for bounded runs
- `src.event_dataset` creates point-token sequences for a small event encoder
- `src.event_encoder` trains a small local event encoder for point-level server-win prediction
- `src.event_embedding_features` aggregates learned point embeddings into leakage-safe player-history features
- `src.qwen_dataset` creates Qwen chat-format match-summary examples from leakage-safe features
- `src.qwen_lora` prepares local Qwen LoRA runs, checks optional LM packages, and trains bounded or full adapters
- `src.qwen_eval` evaluates trained Qwen LoRA adapters by generating JSON match predictions and scoring parse rate, winner accuracy, and total-points error
- `src.qwen_features` converts Qwen validation/test prediction reports into fusion-ready features
- `src.research_fusion` fuses and calibrates structured, point-aggregate, event-embedding, and Qwen-derived probabilities
- `src.research_ablation` reports where each model family helps or hurts across surfaces, tours, rounds, and player-history depth
- `src.text_history_cross_encoder` trains the decoded point-history matchup model with cross-attention between player histories, surface/context metadata, player age/height/hand metadata, same-surface recency embeddings, an optional same-player contrastive auxiliary loss, an optional older-window versus recent-window player-history view pretraining phase with optional hard-negative batching, and an optional sparse-history summary contrastive loss over learned point-text summary embeddings
- `src.text_history_cross_encoder` also contains the next sparse-history architecture hook: a metadata-conditioned cold-start residual prior, gated onto 0-499 prior-point player histories and exported through `cold_start_gate_a` / `cold_start_gate_b` diagnostics
- `src.text_history_cross_encoder` now also exposes a summary-level future-star potential head, trained only when `--summary-potential-weight` or `--summary-potential-ranking-weight` is enabled; by default these auxiliaries apply to 0-499 prior-point player sides so they target the early-history potential use case
- `src.text_history_embedding_matchup` exports frozen text-history player embeddings from a trained checkpoint, builds matchup geometry features, and benchmarks a lightweight calibrated matchup probe over those learned representations
- `src.text_history_snapshot_matchup` trains a small set model over each player's recent text-history embedding snapshots, preserving temporal order by withholding same-day snapshots from the prior set
- `src.text_history_potential` evaluates star-excluded future-potential probes over learned player embeddings, with held-out star players and held-out control players per fold plus embedding-only and context-only ablations; it can also turn a star-excluded encoder fold manifest into reusable out-of-fold potential-score artifacts
- `src.text_history_star_excluded` trains text-history encoder folds after excluding held-out star players from supervised train rows, then exports embeddings and runs the fixed held-out potential probe

Project commands:

- `build-research-features`
- `run-research-baselines`
- `build-lm-point-examples`
- `build-event-dataset`
- `train-event-encoder`
- `build-event-embedding-features`
- `build-qwen-dataset`
- `build-qwen-features`
- `evaluate-qwen-lora`
- `prepare-qwen-lora`
- `prepare-qwen-lora check`
- `prepare-qwen-lora train --manifest data/research/corrected_path/qwen_lora_run.json`
- `run-research-fusion`
- `run-research-ablation`
- `train-text-history-cross-encoder`
- `train-text-history-embedding-matchup`
- `train-text-history-snapshot-matchup`
- `run-text-history-potential-probe`
- `train-text-history-star-excluded`

Generated research artifacts:

- `data/research/corrected_path/time_safe_match_features.parquet`
- `data/research/corrected_path/baseline_results.json`
- `data/research/corrected_path/event_encoder_points.parquet`
- `data/research/corrected_path/event_vocab.json`
- `data/research/corrected_path/event_encoder.pt`
- `data/research/corrected_path/event_encoder_results.json`
- `data/research/corrected_path/event_match_embedding_features.parquet`
- `data/research/corrected_path/event_embedding_feature_manifest.json`
- `data/research/corrected_path/qwen_match_summaries.jsonl.gz`
- `data/research/corrected_path/qwen_match_summaries_train.jsonl.gz`
- `data/research/corrected_path/qwen_match_summaries_validation.jsonl.gz`
- `data/research/corrected_path/qwen_match_summaries_test.jsonl.gz`
- `data/research/corrected_path/qwen_split_manifest.json`
- `data/research/corrected_path/qwen_lora_run.json`
- `data/research/corrected_path/qwen_lora_smoke_adapter/training_result.json`
- `data/research/corrected_path/qwen_lora_pilot_adapter/training_result.json`
- `data/research/corrected_path/qwen_lora_pilot_validation_eval.json`
- `data/research/corrected_path/qwen_lora_pilot512_adapter/training_result.json`
- `data/research/corrected_path/qwen_lora_pilot512_validation_eval.json`
- `data/research/corrected_path/qwen_lora_fallback_full_adapter/training_result.json`
- `data/research/corrected_path/qwen_lora_fallback_full_validation_eval.json`
- `data/research/corrected_path/qwen_lora_fallback_full_test_eval.json`
- `data/research/corrected_path/qwen_prediction_features.parquet`
- `data/research/corrected_path/qwen_prediction_feature_manifest.json`
- `data/research/corrected_path/fusion_results.json`
- `data/research/corrected_path/ablation_results.json`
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
- `data/research/corrected_path/text_history_contrastive_weighted/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_contrastive_weighted/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_contrastive_weighted/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_contrastive_weighted/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_pre_cross_contrastive/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_pre_cross_contrastive/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_pre_cross_contrastive/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_pre_cross_contrastive/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_pre_cross_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_grouped_contrastive/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_grouped_contrastive/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_grouped_contrastive/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_grouped_contrastive/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_grouped_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_view_pretrain/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_view_pretrain/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_view_pretrain/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_view_pretrain/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_view_pretrain_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_hard_negative_view_pretrain/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_hard_negative_view_pretrain/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_hard_negative_view_pretrain/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_hard_negative_view_pretrain/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_hard_negative_view_pretrain_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_head/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_head/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_head/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_head/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_head_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_weighted_view_pretrain/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_weighted_view_pretrain/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_weighted_view_pretrain/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_weighted_view_pretrain/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_weighted_view_pretrain_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_recency_pool/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_recency_pool/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_recency_pool/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_recency_pool/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_recency_pool_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_cold_start_prior/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_cold_start_prior/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_cold_start_prior/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_cold_start_prior/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_cold_start_prior_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_target_slice_weighted/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_target_slice_weighted/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_target_slice_weighted/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_target_slice_weighted/text_history_cross_encoder_slice_results.json`
- `data/research/corrected_path/text_history_target_slice_weighted/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_target_slice_weighted_text_history/fusion_results.json`
- `data/research/corrected_path/fusion_cold_start_prior_diagnostic_text_history/fusion_results.json`
- `data/research/corrected_path/fusion_cold_start_prior_calibrated_text_history/fusion_results.json`
- `data/research/corrected_path/fusion_cold_start_prior_embedding_summary_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_summary/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_summary/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_summary/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_summary_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_contrastive/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_summary_contrastive/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_summary_contrastive/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_summary_contrastive/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_summary_contrastive_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_pretrain_freeze/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_summary_pretrain_freeze/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_summary_pretrain_freeze/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_summary_pretrain_freeze/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_summary_pretrain_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_path_freeze/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_summary_path_freeze/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_summary_path_freeze/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_summary_path_freeze/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_summary_path_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_trajectory/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_summary_trajectory/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_summary_trajectory/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_summary_trajectory/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_summary_trajectory_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_sparse_summary_next_window/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_sparse_summary_next_window/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_sparse_summary_next_window/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_sparse_summary_next_window/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_sparse_summary_next_window_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_profile_ranking/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_future_profile_ranking/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_profile_ranking/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_future_profile_ranking/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_future_profile_ranking_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_text_ranking/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_future_text_ranking/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_ranking/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_future_text_ranking/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_future_text_ranking_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_path_freeze/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_future_text_pretrain_path_freeze/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_path_freeze/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_future_text_pretrain_path_freeze/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_future_text_pretrain_path_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/fusion_future_text_pretrain_encoder_freeze_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_embedding_matchup_future_text_encoder_freeze/text_history_embedding_matchup_embeddings.parquet`
- `data/research/corrected_path/text_history_embedding_matchup_future_text_encoder_freeze/text_history_embedding_matchup_features.parquet`
- `data/research/corrected_path/text_history_embedding_matchup_future_text_encoder_freeze/text_history_embedding_matchup_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start/text_history_snapshot_matchup.pt`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start/text_history_snapshot_matchup_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start/text_history_snapshot_matchup_predictions.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start/text_history_snapshot_matchup_rows.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start/text_history_snapshot_matchup_embeddings.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start/text_history_snapshot_player_states.parquet`
- `data/research/corrected_path/fusion_snapshot_set_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential_probe/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential_probe/text_history_star_excluded_potential_probe_scores.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential_probe_context_only/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential_probe_context_only/text_history_star_excluded_potential_probe_scores.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential/text_history_snapshot_matchup.pt`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential/text_history_snapshot_matchup_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential/text_history_snapshot_matchup_predictions.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential/text_history_snapshot_player_states.parquet`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential_probe_trained/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_snapshot_matchup_cold_start_potential_probe_trained/text_history_star_excluded_potential_probe_scores.parquet`
- `data/research/corrected_path/fusion_snapshot_set_potential_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_future_text_encoder_freeze/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_future_text_encoder_freeze/text_history_star_excluded_potential_probe_scores.parquet`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_embedding_only_future_text_encoder_freeze/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_embedding_only_future_text_encoder_freeze/text_history_star_excluded_potential_probe_scores.parquet`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_context_only_future_text_encoder_freeze/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_context_only_future_text_encoder_freeze/text_history_star_excluded_potential_probe_scores.parquet`
- `data/research/corrected_path/text_history_summary_potential_smoke/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential/text_history_contrastive_diagnostics.json`
- `data/research/corrected_path/text_history_embedding_matchup_future_text_encoder_freeze_potential/text_history_embedding_matchup_results.json`
- `data/research/corrected_path/fusion_future_text_pretrain_encoder_freeze_potential_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_future_text_encoder_freeze_potential/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_embedding_only_future_text_encoder_freeze_potential/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_context_only_future_text_encoder_freeze_potential/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_summary_potential_ranking_smoke/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential_ranking/text_history_cross_encoder.pt`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential_ranking/text_history_cross_encoder_results.json`
- `data/research/corrected_path/text_history_future_text_pretrain_encoder_freeze_potential_ranking/text_history_cross_encoder_prediction_manifest.json`
- `data/research/corrected_path/text_history_embedding_matchup_future_text_encoder_freeze_potential_ranking/text_history_embedding_matchup_results.json`
- `data/research/corrected_path/fusion_future_text_pretrain_encoder_freeze_potential_ranking_text_history/fusion_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_future_text_encoder_freeze_potential_ranking/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_embedding_only_future_text_encoder_freeze_potential_ranking/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_probe_context_only_future_text_encoder_freeze_potential_ranking/text_history_star_excluded_potential_probe_results.json`
- `data/research/corrected_path/text_history_star_excluded_encoder_smoke/text_history_star_excluded_encoder_results.json`
- `data/research/corrected_path/text_history_star_excluded_encoder_future_text_fold0/text_history_star_excluded_encoder_results.json`
- `data/research/corrected_path/text_history_star_excluded_encoder_future_text_full/text_history_star_excluded_encoder_results.json`
- `data/research/corrected_path/text_history_star_excluded_encoder_future_text_full/text_history_star_excluded_encoder_feature_ablation.json`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_potential_model_results.json`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_player_potential_scores.parquet`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_latest_player_potential_scores.parquet`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_potential_inspection.json`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_potential_inspection.md`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_player_potential_report.csv`
- `data/research/corrected_path/text_history_star_excluded_potential_model/text_history_player_potential_report.md`

Artifact sizes after the current build:

- `time_safe_match_features.parquet`: 11,594 match rows
- `lm_point_examples.jsonl.gz`: 200,000 decoded point rows from 2000 onward, selected with `timeline_stride` across 2000-2026
- `event_encoder_points.parquet`: 200,000 point rows, 2,762-token vocabulary
- `event_match_embedding_features.parquet`: 11,594 match rows with 128-dimensional point-history difference embeddings
- `qwen_match_summaries.jsonl.gz`: 7,886 match-summary examples from 2000 onward with at least three prior matches for both players
- Qwen chronological splits: 2,249 train rows from 2000-2017, 996 validation rows from 2018-2019, and 4,641 test rows from 2020-2026
- `qwen_lora_run.json`: Qwen3-1.7B primary / Qwen3-0.6B fallback adapter run manifest, pointed at the train split
- `qwen_lora_smoke_adapter`: one-step Qwen3-0.6B LoRA smoke adapter trained on two leakage-safe match-summary examples
- `qwen_lora_pilot_adapter`: 16-step Qwen3-0.6B LoRA pilot adapter trained on 128 train-split examples
- `qwen_lora_pilot_validation_eval.json`: 16-row validation generation report for the pilot adapter
- `qwen_lora_pilot512_adapter`: 64-step Qwen3-0.6B LoRA pilot adapter trained on 512 train-split examples, with train loss 0.553
- `qwen_lora_pilot512_validation_eval.json`: 64-row validation generation report for the larger pilot adapter
- `qwen_lora_fallback_full_adapter`: one-epoch Qwen3-0.6B LoRA adapter trained on all 2,249 train-split examples, with train loss 0.412
- `qwen_lora_fallback_full_validation_eval.json`: full 996-row validation generation report for the fallback full adapter
- `qwen_lora_fallback_full_test_eval.json`: full 4,641-row 2020+ test generation report for the fallback full adapter
- `qwen_prediction_features.parquet`: 5,637 parsed validation/test Qwen prediction rows for fusion
- `text_history_cross_encoder_results.json`: first full decoded point-history cross-attention benchmark with 2,725 train rows, 1,204 validation rows, and 5,178 test rows
- `text_history_cross_encoder_predictions.parquet`: validation/test per-row predictions from the saved cross-attention checkpoint
- `text_history_cross_encoder_slice_results.json`: slice diagnostics for the cross-attention checkpoint by surface, history depth, complexity bucket, their intersections, and named target architecture slices
- `text_history_cross_encoder_prediction_manifest.json`: prediction export manifest with 6,382 validation/test rows and links to prediction, slice, player-embedding, and embedding-diagnostic artifacts
- `text_history_player_embeddings.parquet`: 12,764 time-stamped player-side rows from validation/test prediction, with one 64-dimensional learned embedding per player per matchup side
- `text_history_player_embedding_diagnostics.json`: exploratory star-proximity readout with 2,256 known-star embedding rows from a 45-player known-star roster and 12,753 rows that have a prior-star reference
- `text_history_future_star_diagnostics.json`: leave-star-out-style diagnostic over existing embeddings, testing whether nearest-prior-star similarity ranks known-star rows above controls
- `text_history_heldout_star_diagnostics.json`: 5-fold held-out-star diagnostic with 24 available star players, where each fold withholds some stars from the reference anchor set and scores them against controls
- `text_history_contrastive_diagnostics.json`: time-safe player-identity retrieval diagnostic over existing embeddings, using each query row's latest prior same-player embedding as the positive candidate and latest prior other-player embeddings as negatives
- `text_history_contrastive_weighted/`: full 3-epoch contrastive-weighted text-history run with `--contrastive-weight 0.1 --contrastive-temperature 0.2`, plus prediction, embedding, held-out-star, and contrastive diagnostics
- `fusion_contrastive_text_history/fusion_results.json`: scratch calibrated fusion using the contrastive-weighted text-history predictions
- `text_history_pre_cross_contrastive/`: full 3-epoch contrastive-weighted text-history run where the auxiliary loss is applied to pre-cross player-state embeddings rather than opponent-conditioned matchup embeddings
- `fusion_pre_cross_contrastive_text_history/fusion_results.json`: scratch calibrated fusion using the pre-cross contrastive text-history predictions
- `text_history_grouped_contrastive/`: full 3-epoch contrastive-weighted text-history run with player-grouped batches that deliberately include multiple rows involving the same player
- `fusion_grouped_contrastive_text_history/fusion_results.json`: scratch calibrated fusion using the grouped-batch contrastive text-history predictions
- `text_history_view_pretrain/`: full 3-epoch text-history run with one older-window versus recent-window player-history view-pretraining epoch before supervised matchup fine-tuning
- `fusion_view_pretrain_text_history/fusion_results.json`: scratch calibrated fusion using the view-pretrained text-history predictions
- `text_history_hard_negative_view_pretrain/`: full 3-epoch text-history run with one older-window versus recent-window view-pretraining epoch and hard-negative batches grouped by target surface, tour, player hand, and history-depth bucket
- `fusion_hard_negative_view_pretrain_text_history/fusion_results.json`: scratch calibrated fusion using the hard-negative view-pretrained text-history predictions
- `text_history_sparse_head/`: full 3-epoch text-history run with history-depth embeddings and a sparse-specific winner head gated onto 0-99 and 100-499 prior-point matchups
- `fusion_sparse_head_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-head text-history predictions
- `text_history_sparse_weighted_view_pretrain/`: full 3-epoch text-history run combining the sparse-specific winner head with hard-negative view pretraining and 3x representation-loss weight for 0-99 and 100-499 history-depth rows
- `fusion_sparse_weighted_view_pretrain_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-head plus weighted-view-pretrained text-history predictions
- `text_history_recency_pool/`: full 3-epoch text-history run with learned recency/content pooling instead of masked mean pooling, plus the sparse-specific winner head
- `fusion_recency_pool_text_history/fusion_results.json`: scratch calibrated fusion using the learned-pooling text-history predictions
- `text_history_cold_start_prior/`: full 3-epoch text-history run with learned recency/content pooling, sparse-specific winner head, and a metadata-conditioned cold-start residual prior for 0-499 prior-point player histories
- `fusion_cold_start_prior_text_history/fusion_results.json`: scratch calibrated fusion using the cold-start-prior text-history predictions
- `text_history_target_slice_weighted/`: full 3-epoch text-history run with `--target-slice-weight 2`, upweighting 398 train rows per epoch in the reliable target gates
- `fusion_target_slice_weighted_text_history/fusion_results.json`: scratch calibrated fusion using the target-slice-weighted text-history predictions
- `fusion_cold_start_prior_diagnostic_text_history/fusion_results.json`: scratch calibrated fusion using cold-start-prior text-history predictions plus base/sparse probabilities and cold-start/sparse gate diagnostics as logistic fusion inputs
- `fusion_cold_start_prior_calibrated_text_history/fusion_results.json`: scratch calibrated fusion using cold-start-prior diagnostics plus a validation-fitted Platt calibration of the text-history winner probability
- `fusion_cold_start_prior_embedding_summary_text_history/fusion_results.json`: scratch calibrated fusion using cold-start-prior diagnostics plus compact player-embedding geometry features, including cosine, dot product, distances, norms, and aggregate difference/product summaries
- `text_history_sparse_summary/`: full 3-epoch text-history run adding a sparse-history point-text summary residual with learned summary queries over encoded point histories, gated onto 0-499 prior-point player histories
- `fusion_sparse_summary_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-summary text-history predictions
- `text_history_sparse_summary_contrastive/`: full 3-epoch sparse-summary run adding a sparse-only same-player contrastive loss over learned summary embeddings, with grouped positives
- `fusion_sparse_summary_contrastive_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-summary-contrastive text-history predictions
- `text_history_sparse_summary_pretrain_freeze/`: full 3-epoch run with one sparse-summary representation pretraining epoch, then frozen text/summary encoder during supervised matchup training
- `fusion_sparse_summary_pretrain_freeze_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-summary pretrain/freeze text-history predictions
- `text_history_sparse_summary_path_freeze/`: full 3-epoch run with one sparse-summary representation pretraining epoch, then only the learned summary-query pathway frozen during supervised matchup training
- `fusion_sparse_summary_path_freeze_text_history/fusion_results.json`: scratch calibrated fusion using the selective summary-path-freeze text-history predictions
- `text_history_sparse_summary_trajectory/`: full 3-epoch selective summary-path-freeze run with sparse summary future-outcome auxiliary loss over upcoming winner and normalized total points
- `fusion_sparse_summary_trajectory_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-summary trajectory text-history predictions
- `text_history_sparse_summary_next_window/`: full 3-epoch selective summary-path-freeze run with sparse summary next-window trajectory loss over each player's next three training-period appearances
- `fusion_sparse_summary_next_window_text_history/fusion_results.json`: scratch calibrated fusion using the sparse-summary next-window text-history predictions
- `text_history_future_profile_ranking/`: full 3-epoch selective summary-path-freeze run with sparse summary future-profile ranking loss over each player's next three training-period appearances
- `fusion_future_profile_ranking_text_history/fusion_results.json`: scratch calibrated fusion using the future-profile-ranking text-history predictions
- `text_history_future_text_ranking/`: full 3-epoch selective summary-path-freeze run with sparse summary future-text ranking loss against each player's next three training-period point-description windows
- `fusion_future_text_ranking_text_history/fusion_results.json`: scratch calibrated fusion using the future-text-ranking text-history predictions
- `text_history_future_text_pretrain_path_freeze/`: full 3-epoch run with one future-text retrieval pretraining epoch, then frozen sparse-summary path and no joint future-text auxiliary during supervised matchup training
- `fusion_future_text_pretrain_path_freeze_text_history/fusion_results.json`: scratch calibrated fusion using the decoupled future-text-pretrained text-history predictions
- `text_history_future_text_pretrain_encoder_freeze/`: full 3-epoch run with one future-text retrieval pretraining epoch, then frozen full text/summary encoder and no joint future-text auxiliary during supervised matchup training
- `fusion_future_text_pretrain_encoder_freeze_text_history/fusion_results.json`: scratch calibrated fusion using the full-encoder-frozen future-text-pretrained text-history predictions
- `text_history_embedding_matchup_future_text_encoder_freeze/`: frozen-embedding lightweight matchup probe over the full-encoder-frozen future-text-pretrained checkpoint, with 18,214 player-side embedding rows and 9,107 match-level geometry rows
- `text_history_snapshot_matchup_cold_start/`: trainable snapshot-set matchup model over recent player embedding snapshots exported from the cold-start-prior checkpoint
- `fusion_snapshot_set_text_history/fusion_results.json`: scratch calibrated fusion adding snapshot-set raw and Platt-calibrated probabilities to the existing fusion stack
- `text_history_snapshot_matchup_cold_start_potential_probe/`: star-excluded potential probe over learned snapshot player states, embedding-only
- `text_history_snapshot_matchup_cold_start_potential_probe_context_only/`: context-only control for the snapshot-state potential probe
- `text_history_snapshot_matchup_cold_start_potential/`: snapshot-set model with `--potential-weight 0.05` on early-history known-star labels
- `text_history_snapshot_matchup_cold_start_potential_probe_trained/`: star-excluded potential probe over potential-supervised snapshot player states
- `fusion_snapshot_set_potential_text_history/fusion_results.json`: scratch calibrated fusion using the potential-supervised snapshot predictions
- `text_history_star_excluded_potential_probe_future_text_encoder_freeze/`: star-excluded potential probe over future-text encoder-freeze embeddings, with embedding plus context features
- `text_history_star_excluded_potential_probe_embedding_only_future_text_encoder_freeze/`: same star-excluded potential probe using only learned embedding dimensions
- `text_history_star_excluded_potential_probe_context_only_future_text_encoder_freeze/`: context-only control probe using only surface, player side, and history depth
- `text_history_summary_potential_smoke/`: bounded 256-example command-path smoke run for the in-model summary-potential auxiliary objective
- `text_history_future_text_pretrain_encoder_freeze_potential/`: full future-text encoder-freeze run with early-history summary-potential auxiliary loss
- `fusion_future_text_pretrain_encoder_freeze_potential_text_history/`: scratch calibrated fusion using the potential-auxiliary text-history predictions and embeddings
- `text_history_embedding_matchup_future_text_encoder_freeze_potential/`: lightweight frozen-embedding matchup probe over the potential-auxiliary checkpoint
- `text_history_star_excluded_potential_probe_*_future_text_encoder_freeze_potential/`: star-excluded potential probes over the potential-auxiliary checkpoint embeddings
- `text_history_summary_potential_ranking_smoke/`: bounded 256-example command-path smoke run for the in-model pairwise summary-potential ranking objective
- `text_history_future_text_pretrain_encoder_freeze_potential_ranking/`: full future-text encoder-freeze run with early-history pairwise summary-potential ranking loss
- `fusion_future_text_pretrain_encoder_freeze_potential_ranking_text_history/`: scratch calibrated fusion using the potential-ranking text-history predictions and embeddings
- `text_history_embedding_matchup_future_text_encoder_freeze_potential_ranking/`: lightweight frozen-embedding matchup probe over the potential-ranking checkpoint
- `text_history_star_excluded_potential_probe_*_future_text_encoder_freeze_potential_ranking/`: star-excluded potential probes over the potential-ranking checkpoint embeddings
- `text_history_star_excluded_encoder_smoke/`: bounded one-fold smoke run that trains an encoder with held-out star players removed from supervised train rows, then exports embeddings and runs the fixed potential probe
- `text_history_star_excluded_encoder_future_text_fold0/`: first real one-fold star-excluded encoder run using the future-text encoder-freeze recipe and embedding-only fixed potential probe
- `text_history_star_excluded_encoder_future_text_full/`: full five-fold star-excluded encoder run using the future-text encoder-freeze recipe, plus embedding/context ablations over the fixed held-out potential probe
- `text_history_star_excluded_potential_model/`: reusable fold-local potential-score artifact built from the full star-excluded encoder manifest, with all time-stamped player-side scores, latest per-player scores, decile inspection, top false-positive / false-negative readouts, and a ranked latest-player potential report
- `qwen_lora_fallback_full_validation_scored_pilot64_eval.json`: first 64-row validation pilot with Qwen winner log-probability scoring

First chronological benchmark, using matches before 2020 for training and 2020 onward for testing:

| Feature Set | Winner Accuracy | Winner ROC AUC | Winner Log Loss | Total Points MAE |
| --- | ---: | ---: | ---: | ---: |
| Structured | 0.6387 | 0.6941 | 0.6440 | 45.69 |
| Structured + point aggregates | 0.6427 | 0.6944 | 0.6457 | 44.75 |

The decoded point aggregates show a small gain in accuracy and point-count MAE, but not in log loss yet. That means the next iteration should focus on better point-history features and calibration before declaring the point descriptions decisively useful.

Current point-level event encoder run, trained on the 200,000-row timeline-spread event dataset:

| Split | Rows | Accuracy | ROC AUC | Log Loss | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pre-2020 train / 2020+ holdout | 108,526 | 0.7063 | 0.7994 | 0.4933 | 0.1721 |

This point-level result is now evaluated on a real year split rather than a row-ratio fallback. It is promising as a point-language model, but the learned embeddings still need better aggregation or pretraining before they beat the structured match features directly.

Current fusion/calibration run with event embeddings, Qwen predictions, and metadata-aware text-history predictions, using pre-2018 training, 2018-2019 validation, and 2020 onward testing:

| Model | Accuracy | ROC AUC | Log Loss | Brier |
| --- | ---: | ---: | ---: | ---: |
| Structured | 0.6291 | 0.6865 | 0.6603 | 0.2299 |
| Structured + point aggregates | 0.6315 | 0.6845 | 0.6610 | 0.2308 |
| Structured + point aggregates + event embeddings | 0.6320 | 0.6850 | 0.6674 | 0.2328 |
| Qwen LoRA covered rows | 0.5792 | 0.5641 | 15.1677 | 0.4208 |
| Text-history cross encoder | 0.5933 | 0.6405 | 0.6601 | 0.2340 |
| Average fusion | 0.6326 | 0.6904 | 0.6424 | 0.2253 |
| Logistic calibrated fusion | 0.6423 | 0.6987 | 0.6301 | 0.2201 |

Calibration improves the probability quality substantially. The timeline-spread event embeddings and Qwen hard-label predictions do not yet improve standalone probability quality, but the calibrated fusion can use weak LM-derived signals. Adding metadata-aware text-history predictions improves the calibrated stack beyond the previous fusion result, making it the best winner benchmark so far.

Current full text-history cross-attention benchmark, trained from decoded prior point-token histories with serve/return role embeddings, same-surface history flags, same-surface recency buckets, stable player metadata tokens, match-context tokens, and cross-attention between player histories:

| Model | Accuracy | ROC AUC | Log Loss | Brier | Total Points MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text-history cross encoder | 0.5933 | 0.6405 | 0.6601 | 0.2340 | 44.37 |
| Text-history + cold-start prior | 0.6209 | 0.6669 | 0.6516 | 0.2294 | 44.06 |
| GBM structured floor | 0.6387 | 0.6941 | 0.6440 | 0.2245 | 45.69 |
| GBM structured + point aggregates | 0.6427 | 0.6944 | 0.6457 | 0.2251 | 44.75 |

Adding leakage-safe player metadata and match-context tokens after the same-surface recency update materially improves the text-history model. The later cold-start-prior run narrows the winner gap further and beats both GBM baselines on total-points MAE, but it still does not beat the GBM floor on winner probability quality. The cross-attended point-history path is therefore clearly useful for match complexity and increasingly useful for winner discrimination, while calibration remains the main blocker. The saved checkpoints export time-stamped player embeddings from prior decoded point histories, recorded per player side before the target match outcome is consumed.

Slice diagnostics from `text_history_cross_encoder_slice_results.json`:

- Overall validation/test rows: 6,382, winner accuracy 0.594, ROC AUC 0.640, total-points MAE 43.76.
- Surface slices: grass is strongest for winner prediction, with 0.656 accuracy and 0.701 ROC AUC; clay is weakest by ROC AUC at 0.606.
- History-depth slices: 100-499 prior points is the strongest current bucket by ROC AUC at 0.648; very deep histories, 2,000+ points, recover to 0.637 ROC AUC but remain weaker for total-points MAE.
- Complexity slices: short and medium matches have stronger winner discrimination, while long matches dominate the data and remain harder.
- Intersection slices are now emitted too. The exact planned target `grass + 100-499 + short/medium` has only 74 rows, below the 100-row reliability threshold, so it is inspection-only for now. The broader `grass + 100-499` slice has 273 rows, 0.634 accuracy, 0.666 ROC AUC, 0.6508 log loss, and 48.74 total-points MAE. The broader `short/medium + 100-499` slice has 1,013 rows, 0.609 accuracy, 0.671 ROC AUC, 0.6374 log loss, and 49.53 total-points MAE. The next architecture run should target those broader buckets rather than overfitting the small three-way intersection.

Architecture update after the first benchmark:

- The text-history encoder now stores each historical point token's match date and adds a same-surface recency embedding. Buckets distinguish recent, medium, stale, and old history separately for target-surface and off-surface points.
- This implements the next design note from [[player-text-cross-attention]]: recency and player-state drift are explicit instead of treating the last `max_history_tokens` as a flat memory.
- The text-history encoder now also embeds stable player age, height, and hand buckets, plus season, round, tour, and same-country context. It intentionally excludes Elo, win rates, and engineered performance-history features so it does not simply become the GBM baseline.
- A 64-example smoke run and a full chronological benchmark completed with the metadata-aware architecture, proving the builder, trainer, prediction artifacts, and slice diagnostics still execute end to end.
- The trainer now exposes `--contrastive-weight` and `--contrastive-temperature`. When enabled, it adds an in-batch same-player contrastive auxiliary term over player A/B embeddings while keeping the winner and total-points heads active. A bounded 128-example smoke run with `--contrastive-weight 0.1 --contrastive-temperature 0.2` completed, recording contrastive loss 2.234 and 38 positive contrastive rows in the training result.
- A full 3-epoch contrastive-weighted run completed in `text_history_contrastive_weighted/`. Compared with the current main text-history checkpoint, it improved test winner accuracy from 0.593 to 0.597, ROC AUC from 0.641 to 0.643, and total-points MAE from 44.37 to 43.83, but slightly worsened log loss and Brier. In calibrated fusion it was essentially neutral-to-slightly-worse: accuracy 0.641 versus 0.642 for the main fusion, log loss 0.630116 versus 0.630138, and ROC AUC 0.6984 versus 0.6987.
- The contrastive loss was then moved from post-cross matchup-conditioned embeddings to pre-cross player-state embeddings. A full `text_history_pre_cross_contrastive/` run improved total-points MAE versus the main checkpoint, 43.90 versus 44.37, but regressed winner accuracy to 0.591 and ROC AUC to 0.638. Its calibrated fusion was also worse than the main fusion, with 0.641 accuracy, 0.630680 log loss, and 0.6975 ROC AUC.
- Player-grouped contrastive batches were added so positives are deliberate rather than incidental. A full `text_history_grouped_contrastive/` run increased positive contrastive rows to about 4,100 per epoch, but it damaged standalone winner prediction: test accuracy 0.570 and ROC AUC 0.602. It improved total-points MAE to 43.43, but calibrated fusion only improved accuracy, 0.643, while worsening log loss to 0.631965 and ROC AUC to 0.6964. This is not a better winner model.
- Older-window versus recent-window player-history view pretraining is implemented and benchmarked. It splits each eligible prior player history into two chronological views, encodes both views through the same pre-cross player-state encoder, and applies a multi-positive contrastive loss so same-player rows are positives rather than false negatives. The full run used 5,450 paired-view rows and one view-pretraining epoch before the usual three supervised matchup epochs. It reached 0.595 test accuracy, 0.636 ROC AUC, 0.6639 log loss, and 44.14 total-points MAE. This slightly improves standalone accuracy and MAE versus the main checkpoint, but worsens ROC AUC and log loss.
- Hard-negative batching for the view-pretraining stage is implemented and benchmarked. When `--view-pretrain-hard-negatives` is set, view-pretraining batches are grouped by target surface, tour, player hand, and prior-history depth bucket, preferring different players from the same context so negatives are meaningfully similar. The full run used 5,450 view rows, 5,504 positive rows across augmented hard-negative batches, and 86 hard-negative batches. It reached 0.593 test accuracy, 0.634 ROC AUC, 0.6632 log loss, and 43.99 total-points MAE. It improved MAE versus the main checkpoint and slightly improved log loss versus plain view pretraining, but did not improve winner probability quality enough.
- A sparse-history-aware winner head is now implemented and benchmarked. The model embeds each player's prior-history depth bucket and mixes a sparse-specific winner head only when the matchup has at least one 0-499 prior-point player. Deep-history rows keep the base winner head. The full run reached 0.598 test accuracy, 0.640 ROC AUC, 0.6635 log loss, and 44.02 total-points MAE. Calibrated fusion reached the best accuracy so far, 0.644, but weaker probability quality than the main fusion, with 0.630809 log loss and 0.6977 ROC AUC.
- Sparse-head plus weighted representation pretraining is now implemented and benchmarked. The view-pretraining loss can upweight 0-99 and 100-499 history-depth rows through `--view-pretrain-early-history-weight`; the full run used 3x weight, hard-negative view batches, and the sparse-specific winner head. It recorded 12,354 weighted positive rows from 5,504 raw positive rows. The run reached 0.592 test accuracy, 0.638 ROC AUC, 0.6627 log loss, and 43.88 total-points MAE. It improves MAE and log loss versus sparse-head-only, but loses accuracy and fusion quality.
- Learned recency/content pooling is now implemented and benchmarked. The pooling layer starts equivalent to masked mean pooling because its content and recency-bucket scores are zero-initialized, then learns how much to emphasize historical points by token content and same-surface recency bucket. The full `text_history_recency_pool/` run reached 0.593 test accuracy, 0.636 ROC AUC, 0.6661 log loss, and 43.68 total-points MAE. The validation/test slice export reports 43.09 total-points MAE. Calibrated fusion reached the best accuracy so far, 0.645, but probability quality was weaker than the main fusion, with 0.631175 log loss and 0.6973 ROC AUC.
- A metadata-conditioned cold-start prior is implemented and benchmarked. It applies a gated residual delta to each player's pre-cross and post-cross state when that player has 0-499 prior points. The prior reads player metadata and match context rather than engineered performance-history features, and its delta layer is zero-initialized so a fresh model starts equivalent to the learned-pooling architecture. The full `text_history_cold_start_prior/` run reached 0.621 test accuracy, 0.667 ROC AUC, 0.6516 log loss, 0.2294 Brier, and 44.06 total-points MAE. It is the strongest standalone text-history winner model so far and narrows the GBM accuracy gap to about 0.018 versus the structured floor, while still beating both GBM baselines on total-points MAE.
- Target-slice supervised weighting is implemented and benchmarked. The full `text_history_target_slice_weighted/` run used `--target-slice-weight 2`, upweighting 398 train rows per epoch in `grass + 100-499` or `short/medium + 100-499` gates. Standalone metrics improved versus the main text-history checkpoint to 0.614 test accuracy, 0.665 ROC AUC, 0.6533 log loss, 0.2304 Brier, and 43.23 total-points MAE. It strongly improves the intended gates: `grass + 100-499` rises from 0.666 to 0.707 ROC AUC, and `short/medium + 100-499` rises from 0.671 to 0.738 ROC AUC. Fusion is negative, falling to 0.641 accuracy, 0.6917 ROC AUC, and 0.6356 log loss. Treat this as a slice-specialist result, not the new default text-history signal.

Embedding diagnostics from `text_history_player_embedding_diagnostics.json`:

- The export contains 12,764 validation/test player-side rows with 64 learned embedding dimensions.
- The first star-proximity readout uses only known-star embeddings from rows observed before each candidate row. This keeps the readout chronological, but it is still exploratory because known stars were not excluded from representation learning.
- The stricter `text_history_future_star_diagnostics.json` readout labels known-star rows as positives while excluding each candidate from its own prior-star reference set. On all scored rows, nearest-prior-star similarity has ROC AUC 0.267 and average precision 0.123 against a 0.177 positive rate. On early-history rows with at most 500 prior points, ROC AUC is 0.425 and top-decile lift is approximately 1.00.
- The stricter 5-fold `text_history_heldout_star_diagnostics.json` readout withholds some known stars from the reference anchor set in each fold. Its macro all-row ROC AUC is 0.305, and its early-history ROC AUC is 0.451. This strengthens the negative result: raw cosine proximity in the current supervised matchup embedding space is not a credible star-potential score. The next version needs a representation objective that separates player trajectory/style quality more explicitly, such as contrastive player-history pretraining, future-star labels, or retraining with held-out stars excluded from representation learning.
- The `text_history_contrastive_diagnostics.json` readout asks whether a query embedding retrieves the same player's latest prior embedding above other players' latest prior embeddings. Overall top-1 retrieval is 0.125 and top-5 retrieval is 0.201 across 12,040 scored rows. Deep histories with 2,000+ prior points are much stronger, 0.423 top-1 and 0.559 top-5, while sparse 0-99 prior-point histories are very weak, 0.020 top-1 and 0.061 top-5. This confirms that the current representation learns stable identity/style only when abundant history is available, and motivates explicit contrastive pretraining for sparse histories.
- The first full contrastive-weighted run did not improve this diagnostic: overall top-1 retrieval fell to 0.121 and top-5 to 0.190. Sparse-history top-1 stayed flat at 0.020 while sparse top-5 fell to 0.049. Deep-history similarity margins improved, but top-1 retrieval fell slightly to 0.418. This suggests the naive in-batch auxiliary loss is not enough; the next representation experiment should change sampling or loss shape, not just increase the same objective.
- The pre-cross contrastive variant also did not improve retrieval: overall top-1 was 0.121, sparse-history top-1 was 0.018, and mid-history top-1 was 0.028. Moving the same naive objective to cleaner player-state embeddings is therefore insufficient by itself.
- Grouped contrastive batches recovered deep-history retrieval to roughly the original level, 0.424 top-1 and 0.559 top-5 for 2,000+ prior points, but did not fix sparse or medium histories: sparse top-1 0.019 and mid-history top-1 0.029. Deliberately increasing same-player positives is therefore not enough; the model needs better views of the same history and more informative negatives, not only more repeated-player rows.
- View pretraining did not fix the retrieval geometry either. Overall top-1 same-player retrieval is 0.122 and top-5 is 0.201. Sparse 0-99 histories reach 0.022 top-1 and 0.059 top-5, while 100-499 histories reach 0.028 top-1 and 0.084 top-5. Deep histories remain the only reliable bucket, 0.418 top-1 and 0.552 top-5. Held-out-star macro ROC AUC improves slightly to 0.339 overall and 0.464 for early-history rows, but both remain below a usable potential signal. Calibrated fusion with the view-pretrained text-history probabilities reaches 0.643 accuracy, 0.630550 log loss, 0.220250 Brier, and 0.6982 ROC AUC. That is slightly better than the main fusion on accuracy only, not on probability quality.
- Hard-negative view pretraining improves representation diagnostics but still misses the target gate. Overall same-player retrieval rises to 0.128 top-1 and 0.211 top-5, medium 100-499 histories rise to 0.033 top-1 and 0.089 top-5, and deep 2,000+ histories rise to 0.427 top-1 and 0.558 top-5. Sparse 0-99 histories worsen to 0.019 top-1, so the hardest target slice remains unsolved. Held-out-star macro ROC AUC improves to 0.374 overall and 0.487 for early-history rows, still below a usable potential signal. Calibrated fusion reaches 0.643 accuracy, 0.630511 log loss, 0.220202 Brier, and 0.6981 ROC AUC; this is still below the main text-history fusion ROC AUC of 0.6987.
- Sparse-head diagnostics show the head is active where intended: mean sparse gate is about 0.40 in the 0-99 and 100-499 history buckets and exactly 0.0 for 500+ histories. It improves winner accuracy but does not repair representation geometry. Overall same-player retrieval falls to 0.120 top-1 and 0.190 top-5; sparse 0-99 histories are 0.020 top-1 and 0.048 top-5; medium 100-499 histories are 0.029 top-1 and 0.067 top-5. This suggests the sparse head helps the supervised decision surface more than the player embedding space.
- Weighted sparse-history representation pretraining improves retrieval slightly versus sparse-head-only but remains below the hard-negative view-pretraining run. Overall same-player retrieval is 0.125 top-1 and 0.196 top-5; sparse 0-99 histories are 0.019 top-1 and 0.050 top-5; medium 100-499 histories are 0.029 top-1 and 0.070 top-5. Sparse gate usage rises to about 0.57 in the 0-99 and 100-499 buckets, and remains 0.0 for 500+ histories. Fusion falls to 0.641 accuracy, 0.630891 log loss, 0.220389 Brier, and 0.6975 ROC AUC. This is a negative result for simple upweighting: the model listens harder to sparse rows, but the learned player geometry is still weak.
- Learned recency/content pooling improves match-complexity MAE and raises sparse-gate usage, but it does not repair representation geometry. Overall same-player retrieval is 0.121 top-1 and 0.189 top-5; sparse 0-99 histories are 0.018 top-1 and 0.054 top-5; medium 100-499 histories are 0.028 top-1 and 0.066 top-5; deep 2,000+ histories remain the only strong bucket at 0.424 top-1 and 0.551 top-5. Held-out-star macro ROC AUC is 0.337 overall and 0.458 for early-history rows. The result is a useful negative: smarter pooling helps the complexity head, but sparse-history player identity and potential signals need a richer prior or summary objective.
- The cold-start prior improves the representation gate more than the previous sparse-history variants, but it still does not clear it. Overall same-player retrieval rises to 0.135 top-1 and 0.235 top-5. Sparse 0-99 histories improve to 0.027 top-1 and 0.074 top-5; medium 100-499 histories improve to 0.037 top-1 and 0.098 top-5; deep 2,000+ histories are 0.424 top-1 and 0.580 top-5. Held-out-star macro ROC AUC improves to 0.378 overall and 0.528 for early-history rows. Cold-start gates are active only where intended, averaging about 0.74 in 0-99 rows and 0.56-0.64 in 100-499 rows, with 0.0 in 500+ rows. The tradeoff is calibration/fusion: calibrated fusion reaches 0.645 accuracy but only 0.6960 ROC AUC and 0.6322 log loss, worse probability quality than the main text-history fusion.
- Diagnostic-aware, Platt-calibrated, and embedding-geometry fusion audits are complete. Feeding base/sparse text-history probabilities and sparse/cold-start gates into the scaled logistic fusion stack made fusion worse: 0.641 accuracy, 0.6895 ROC AUC, and 0.6380 log loss. Platt calibration fitted on the validation text-history logits slightly improved the standalone text-history log loss, 0.6507 versus 0.6516, but did not recover fusion quality. Adding compact cold-start player-embedding geometry features also failed, reaching 0.642 accuracy, 0.6873 ROC AUC, and 0.6403 log loss. This is a useful negative result for the current shallow fusion interface. The cold-start representation helps, but downstream use likely needs a dedicated representation model rather than more validation-fitted scalar/geometry features.
- A sparse-history point-text summary residual is implemented and benchmarked. It uses learned summary queries to attend over each encoded point-history sequence, then applies a zero-initialized residual delta only for 0-499 prior-point players. The full `text_history_sparse_summary/` run reached 0.617 test accuracy, 0.664 ROC AUC, 0.6540 log loss, and 43.94 total-points MAE. It is worse than the cold-start-prior model on winner prediction, slightly better on total-points MAE, and worse in fusion at 0.643 accuracy, 0.6923 ROC AUC, and 0.6356 log loss. Retrieval is roughly flat-to-worse versus cold-start: overall 0.135 top-1 and 0.230 top-5, sparse 0-99 top-5 0.071, and medium 100-499 top-1 0.038. Held-out early-star ROC improves to 0.540, which is interesting but still not usable enough to drive a potential score. Summary gates activate where intended, about 0.76 in 0-99 rows and 0.57-0.65 in 100-499 rows, with 0.0 for 500+ histories.
- The sparse-summary module now exposes pre-cross summary embeddings as first-class training outputs and supports `--summary-contrastive-weight` / `--summary-contrastive-temperature`. This adds a sparse-only same-player representation loss over learned summary embeddings, filtering out 500+ history rows so the objective targets the weak 0-499 prior-point buckets. A bounded 192-example smoke run with grouped positives completed with nonzero summary contrastive loss, 3.829, and 16 sparse positive rows, proving the new training path executes.
- The full sparse-summary-contrastive benchmark is complete in `text_history_sparse_summary_contrastive/`. It used `--summary-contrastive-weight 0.1`, temperature 0.2, grouped positives, and three supervised epochs. Summary contrastive loss decreased from 4.545 to 3.825, with about 2,740-2,765 sparse positive rows per epoch. Standalone test metrics are 0.613 accuracy, 0.658 ROC AUC, 0.6669 log loss, 0.2352 Brier, and 43.65 total-points MAE. This is worse than the sparse-summary residual and cold-start-prior runs for winner prediction, but better than both GBM baselines for total-points MAE. Same-player retrieval improves slightly versus the sparse-summary residual in the intended sparse/medium buckets: overall 0.136 top-1 and 0.234 top-5, 0-99 histories 0.0266 top-1 and 0.0739 top-5, and 100-499 histories 0.0434 top-1 and 0.1104 top-5. Held-out early-star ROC rises to 0.546. Fusion is negative: calibrated fusion reaches only 0.638 accuracy, 0.6911 ROC AUC, and 0.6365 log loss. The conclusion is partial-positive for representation geometry, negative for the current coupled prediction model and shallow fusion interface.
- The decoupled sparse-summary representation path is implemented behind `--summary-pretrain-epochs` and `--summary-pretrain-freeze-encoder`. It pretrains the learned summary/text-history encoder on sparse-only same-player positives before supervised matchup training; when freeze is enabled, the pretrained text/summary encoder is locked and only the matchup-side modules and heads continue adapting. A bounded 192-example smoke run with one summary-pretrain epoch and freeze enabled completed with pretrain loss 3.618 and 18 sparse positive rows, proving the optimizer rebuild and command path work.
- The full pretrain/freeze benchmark is complete in `text_history_sparse_summary_pretrain_freeze/`. It used one sparse-summary pretraining epoch, 2,756 sparse positive rows, and then froze the text/summary encoder for three supervised epochs. Standalone test metrics are 0.619 accuracy, 0.657 ROC AUC, 0.6596 log loss, 0.2330 Brier, and 44.16 total-points MAE. This is better calibrated than the coupled sparse-summary-contrastive run, but weaker than the cold-start-prior and sparse-summary residual models. Fusion partially recovers to 0.641 accuracy, 0.6923 ROC AUC, and 0.6354 log loss, still below the main text-history fusion and well below the cold-start standalone gap-closing result. The representation gate regresses: overall same-player retrieval is 0.131 top-1 and 0.224 top-5; sparse 0-99 histories are 0.0208 top-1 and 0.0556 top-5; medium 100-499 histories are 0.0334 top-1 and 0.0848 top-5. Held-out early-star ROC is 0.538. Freezing therefore protects some prediction calibration but gives back the sparse/medium geometry gains that the coupled summary objective had created.
- The less blunt selective-freeze path is implemented behind `--summary-pretrain-freeze-summary-path`. After sparse-summary pretraining, it freezes only the learned summary-query pathway (`summary_queries`, summary attention, summary normalization, summary delta, and summary gate) while leaving the shared token/history encoder, cross-attention, cold-start prior, and prediction heads trainable. A bounded 192-example smoke run with one summary-pretrain epoch and summary-path freeze completed with pretrain loss 3.897 and 18 sparse positive rows, proving the command path and metadata work.
- The full selective summary-path-freeze benchmark is complete in `text_history_sparse_summary_path_freeze/`. It used one sparse-summary pretraining epoch with 2,756 sparse positive rows, then froze only the summary-query pathway while letting the shared history encoder and matchup layers adapt. This is the best sparse-summary decoupling run for standalone winner probability: 0.620 accuracy, 0.670 ROC AUC, 0.6517 log loss, 0.2293 Brier, and 44.32 total-points MAE. It narrows the text-history winner gap to the structured GBM more than the coupled summary-contrastive and full-freeze variants, while still beating both GBM baselines on total-points MAE. Fusion reaches 0.641 accuracy, 0.6935 ROC AUC, and 0.6346 log loss, better than the other sparse-summary decoupling runs but still below the main text-history fusion's 0.6987 ROC AUC and 0.6301 log loss. Representation is mixed: overall same-player retrieval is 0.132 top-1 and 0.227 top-5; sparse 0-99 retrieval improves versus full-freeze to 0.0249 top-1 and 0.0714 top-5, but medium 100-499 retrieval stays weak at 0.0329 top-1 and 0.0895 top-5. Held-out early-star ROC rises to 0.554, the best sparse-summary-family readout so far, though still not a usable potential score.
- A sparse-summary future-outcome objective is implemented behind `--summary-trajectory-weight`. It adds summary-level player-side heads for the upcoming match winner and normalized total points, then applies the auxiliary loss only to 0-499 prior-point player sides. This is the first sparse-summary target that is not pure same-player identity. A bounded 192-example smoke run with selective summary-path pretraining/freeze and `--summary-trajectory-weight 0.1` completed with nonzero trajectory loss 0.847 and 60 sparse player-side rows, proving the command path and metrics work.
- The full sparse-summary trajectory benchmark is complete in `text_history_sparse_summary_trajectory/`. It used selective summary-path freeze plus `--summary-trajectory-weight 0.1`; trajectory loss decreased from 0.760 to 0.745 across three epochs with 2,841 sparse player-side rows per epoch. Standalone winner accuracy improves to 0.628, the best sparse-summary-family accuracy and closer to the structured GBM, while total-points MAE improves strongly to 43.42. ROC AUC and calibration do not improve versus the selective path-freeze baseline: 0.665 ROC AUC, 0.6532 log loss, and 0.2302 Brier. Fusion regresses to 0.640 accuracy, 0.6923 ROC AUC, and 0.6354 log loss. Representation also regresses on the target gates: overall retrieval is 0.132 top-1 and 0.224 top-5; sparse 0-99 top-5 falls to 0.062; 100-499 top-1 falls to 0.031; held-out early-star ROC falls to 0.499. Same-match trajectory supervision therefore helps the supervised prediction surface and complexity head, but it does not create a better sparse-summary player representation.
- The trajectory objective has been corrected to a temporally separated next-window target. When `--summary-trajectory-weight` is enabled, the trainer now adds future labels only after the chronological train split, using each player's next `--summary-trajectory-window-matches` appearances inside the training period. The summary heads predict next-window win rate and mean total points for sparse 0-499 prior-point player sides; rows without a future training-window appearance are masked out. A bounded 192-example smoke run with window size 3 logged trajectory loss 0.780 over 13 sparse future-window player-side rows, proving the no-validation/test-leakage command path works.
- The full next-window sparse-summary benchmark is complete in `text_history_sparse_summary_next_window/`. It used selective summary-path freeze, `--summary-trajectory-weight 0.1`, and `--summary-trajectory-window-matches 3`. The train-only next-window trajectory loss decreased from 0.724 to 0.717 over three epochs with 2,517 sparse future-window player-side rows per epoch. Standalone metrics are 0.628 accuracy, 0.667 ROC AUC, 0.6525 log loss, 0.2300 Brier, and 44.16 total-points MAE. Fusion reaches 0.642 accuracy, 0.6925 ROC AUC, and 0.6352 log loss. This is slightly better calibrated than the same-target trajectory run and improves 100-499 retrieval modestly to 0.0368 top-1 and 0.0904 top-5, but it is still below the selective path-freeze baseline's ROC/log-loss and far below the main text-history fusion. Held-out early-star ROC is only 0.515. The conclusion is that next-window scalar prediction is cleaner and mildly better for the medium-history retrieval gate, but still too weak as the main representation objective.
- The future-profile ranking objective is implemented behind `--summary-future-profile-ranking-weight` and `--summary-future-profile-ranking-temperature`. It reuses the train-only next-window labels, but trains sparse summary heads to retrieve their own future win-rate/complexity profile against other future profiles in the batch. A bounded smoke run logged nonzero ranking loss over 13 sparse future-window rows, proving the command path.
- The full future-profile-ranking benchmark is complete in `text_history_future_profile_ranking/`. It used selective summary-path freeze, `--summary-future-profile-ranking-weight 0.1`, temperature 0.2, and a three-match future window. Ranking loss decreased from 5.248 to 5.167 over three epochs with 2,517 sparse future-window rows per epoch. Standalone metrics are 0.620 accuracy, 0.663 ROC AUC, 0.6546 log loss, 0.2307 Brier, and 45.83 total-points MAE. Fusion reaches 0.641 accuracy, 0.6944 ROC AUC, and 0.6345 log loss. This is a small fusion probability-quality improvement versus the scalar next-window run, but a worse standalone winner and complexity model. Representation improves slightly for 0-99 histories, 0.0257 top-1 and 0.0689 top-5, and held-out early-star ROC rises to 0.529, but medium 100-499 retrieval remains weak at 0.0368 top-1 and 0.0926 top-5. The ranking formulation is therefore directionally interesting but still too low-capacity: next, use actual future point-window summaries or surface-form buckets rather than a two-number future profile.
- The future-text ranking objective is implemented behind `--summary-future-text-ranking-weight`, `--summary-future-text-ranking-temperature`, and `--summary-future-text-max-tokens`. The text-history builder now stores each target match's player-side point-token window; after the train split, the trainer constructs each player's next-k actual future point-description window and asks the current sparse summary to retrieve that encoded future text window against in-batch negatives. A bounded smoke run logged nonzero future-text ranking loss over 13 sparse future-window rows, proving the target construction, collation, and training path.
- The full future-text-ranking benchmark is complete in `text_history_future_text_ranking/`. It used selective summary-path freeze, `--summary-future-text-ranking-weight 0.1`, temperature 0.2, max 128 future tokens, and a three-match future window. Future-text ranking loss decreased from 4.067 to 4.043 over three epochs with 2,517 sparse future-window rows per epoch. Standalone metrics are 0.605 accuracy, 0.658 ROC AUC, 0.6626 log loss, 0.2345 Brier, and 43.55 total-points MAE. Fusion falls to 0.636 accuracy, 0.6910 ROC AUC, and 0.6367 log loss. Same-player retrieval does not improve: overall top-1 is 0.132, 0-99 top-1 is 0.0199, and 100-499 top-1 is 0.0361. The notable signal is potential-style: held-out early-star ROC rises to 0.559, the strongest recent early-star readout. Future point text is therefore a better representation target for potential-like geometry than for coupled winner calibration; the next version should decouple this representation objective from the matchup head or train a separate future-text summary encoder before feeding a lighter calibrated matchup model.
- The decoupled future-text pretraining path is implemented behind `--summary-future-text-pretrain-epochs`. It uses the same train-only future point-window target as the joint ranking run, but applies it before supervised matchup training; the existing `--summary-pretrain-freeze-summary-path` or `--summary-pretrain-freeze-encoder` switches can then freeze the pretrained representation pathway before the supervised phase. A bounded smoke run with one future-text pretrain epoch and summary-path freeze recorded nonzero pretrain loss over 13 sparse future-window rows and no joint future-text auxiliary during supervised training.
- The full decoupled benchmark is complete in `text_history_future_text_pretrain_path_freeze/`. It used one future-text pretraining epoch, `--summary-pretrain-freeze-summary-path`, max 128 future tokens, and no supervised future-text ranking loss. Future-text pretrain loss was 4.059 over 2,517 sparse future-window rows. Standalone metrics recover versus the joint future-text run: 0.624 accuracy, 0.664 ROC AUC, 0.6527 log loss, 0.2302 Brier, and 44.18 total-points MAE. Fusion also recovers to 0.641 accuracy, 0.6932 ROC AUC, and 0.6349 log loss. However, the potential-style gain mostly disappears: held-out early-star ROC falls to 0.534, and medium 100-499 same-player retrieval remains weak at 0.035 top-1 and 0.084 top-5. Decoupling protects prediction quality but does not preserve the strongest future-text potential signal; the next branch should try full encoder freeze or distillation of the future-text-pretrained embeddings, rather than only freezing the summary-query path.
- The full encoder-freeze benchmark is complete in `text_history_future_text_pretrain_encoder_freeze/`. It used one future-text pretraining epoch, `--summary-pretrain-freeze-encoder`, max 128 future tokens, and no supervised future-text ranking loss. Future-text pretrain loss was 4.044 over 2,517 sparse future-window rows. This is the best future-text-family winner model: 0.626 accuracy, 0.670 ROC AUC, 0.6520 log loss, 0.2295 Brier, and 43.90 total-points MAE. Fusion also improves versus summary-path freeze to 0.643 accuracy, 0.6942 ROC AUC, and 0.6341 log loss, though it still trails the older main text-history fusion on ROC/log loss. Representation remains unsolved: held-out early-star ROC falls to 0.521, 0-99 top-1 retrieval is 0.0199, and 100-499 top-1 retrieval is 0.035. Full encoder freeze therefore protects prediction best, but it does not preserve potential-style geometry. The next branch should distill future-text-pretrained sparse embeddings into a separate lightweight matchup model or introduce an explicit early-star/future-potential target, rather than expecting freeze choices alone to organize the embedding space.
- The lightweight embedding-matchup probe is implemented in `src.text_history_embedding_matchup` and benchmarked in `text_history_embedding_matchup_future_text_encoder_freeze/`. It exports the frozen full-encoder future-text embeddings, builds pairwise geometry features between player A and player B, then trains a chronological GBM probe with validation Platt calibration. This is a clear diagnostic negative result: calibrated test metrics are 0.612 accuracy, 0.647 ROC AUC, 0.6608 log loss, 0.2341 Brier, and 49.72 total-points MAE. The probe is weaker than the end-to-end future-text encoder-freeze model, weaker than calibrated fusion, and weaker than the GBM floor. The useful conclusion is that shallow geometry over frozen embeddings does not recover the missing matchup or potential signal; the next representation branch should use explicit star-excluded/future-potential supervision or a trainable set/sequence model over player-history embeddings, not another scalar geometry probe.
- The first trainable snapshot-set matchup model is implemented in `src.text_history_snapshot_matchup` and benchmarked in `text_history_snapshot_matchup_cold_start/`. It exports train/validation/test player-side embeddings from the cold-start-prior checkpoint, builds each player's recent pre-match embedding snapshots, withholds same-day snapshots from the prior set, trains a small neural set model over the two player histories plus surface/history context, and exports learned snapshot player states for potential probes. This is a partial positive versus shallow geometry: Platt-calibrated test metrics are 0.630 accuracy, 0.676 ROC AUC, 0.6460 log loss, and 0.2269 Brier. It is better calibrated than the standalone cold-start-prior text-history model and strongest on the 100-499 history slice, 0.700 ROC AUC, but it gives back the text-history complexity advantage with 44.87 total-points MAE. Adding raw and Platt-calibrated snapshot probabilities to the existing fusion stack reaches 0.644 accuracy, 0.6973 ROC AUC, 0.6320 log loss, and 0.2208 Brier: useful for accuracy, but still below the older main fusion on ROC/log loss. The snapshot-state potential probe is positive but not best-in-family: embedding-only early-history macro ROC AUC is 0.752, average precision 0.444, and top-decile lift 4.25, versus context-only 0.610 / 0.124 / 1.92 and the older future-text encoder-freeze embedding-only 0.810 / 0.496 / 4.82.
- A potential-supervised snapshot-set follow-up is complete in `text_history_snapshot_matchup_cold_start_potential/`. It adds `--potential-weight 0.05`, restricted to <=500 prior-point player sides. The auxiliary trains cleanly, with potential loss dropping from 0.532 to 0.323 over 20 epochs on 2,842 player-side rows and 475 positives per epoch. It mildly improves raw winner ROC AUC to 0.677 but worsens Platt-calibrated log loss to 0.6485 and total-points MAE to 45.06. Fusion with the potential-supervised snapshot probabilities improves accuracy to 0.646, but ROC AUC is 0.6968 and log loss is 0.6331, still below the main fusion. The star-excluded potential probe also improves only slightly: embedding-only early-history macro ROC AUC rises from 0.752 to 0.762, while average precision is flat-to-down at 0.443 and top-decile lift drops to 4.05. This repeats the earlier lesson: same-roster potential labels are useful as a smoke path, but the real potential objective should use true star-excluded folds or held-out-player supervision rather than another in-model same-roster auxiliary.
- The first explicit star-excluded potential probe is implemented in `src.text_history_potential` and benchmarked on the future-text encoder-freeze embeddings. Each fold withholds known-star players and a disjoint set of control players from probe training, then asks whether the learned pre-match embedding can rank the held-out stars above held-out controls. This is the first positive result for the [[AYYLMAO]] potential idea. With embedding plus context features, early-history rows reach 0.810 ROC AUC, 0.503 average precision, and 4.79 top-decile lift. More importantly, embedding-only features are almost identical on early-history rows: 0.809 ROC AUC, 0.500 average precision, and 4.78 top-decile lift. The context-only control is much weaker early, 0.608 ROC AUC and 0.120 average precision. This suggests the learned point-history representation carries future-star signal that raw context/history depth alone does not. Caveat: this is still a supervised probe over an existing encoder, not a retrained star-excluded encoder; the next model step should turn this probe into a training objective or evaluation fold for representation learning.
- The in-model potential objective is now implemented behind `--summary-potential-weight`. It adds summary-level player-side potential logits and a BCE auxiliary loss against known future-star labels; by default the loss is restricted to 0-499 prior-point histories, matching the early-potential slice where the probe separated embeddings from context. `--summary-potential-all-histories` broadens it for smoke tests or ablations. A bounded 256-example smoke run in `text_history_summary_potential_smoke/` completed with nonzero potential loss 0.696 over 154 player-side rows and 63 positive rows, proving the command path. This is not yet a research benchmark. The next full run should combine the future-text encoder-freeze setup with a modest potential weight, then evaluate winner/complexity metrics plus the star-excluded potential probe to see whether the positive potential signal can be improved without damaging calibration.
- The full potential-auxiliary benchmark is complete in `text_history_future_text_pretrain_encoder_freeze_potential/`. It used the best future-text encoder-freeze recipe plus `--summary-potential-weight 0.05`, restricted to 0-499 prior-point histories. The potential loss trained cleanly, dropping from 0.593 to 0.442 over three epochs on 2,841 player-side rows per epoch with 475 positive rows. The supervised tradeoff is mixed: standalone accuracy edges up to 0.627 and log loss to 0.6515, total-points MAE improves to 43.55, but ROC AUC falls to 0.667 versus 0.670 for the no-potential future-text encoder-freeze run. Fusion also slips to 0.640 accuracy, 0.6935 ROC AUC, and 0.6350 log loss, below the no-potential future-text encoder-freeze fusion. Most importantly, the star-excluded potential probe does not improve: embedding-only early-history ROC falls from 0.809 to 0.802, average precision from 0.500 to 0.486, and top-decile lift from 4.78 to 4.62. The naive BCE potential head is therefore a useful implementation path but not the right representation objective.
- The pairwise/listwise-style potential-ranking benchmark is also complete in `text_history_future_text_pretrain_encoder_freeze_potential_ranking/`. It used the same future-text encoder-freeze recipe plus `--summary-potential-ranking-weight 0.05`, restricted to 0-499 prior-point histories. The ranking loss trained cleanly, dropping from 0.671 to 0.638 over three epochs on 2,841 player-side rows per epoch with 475 positive rows. This is a cleaner negative than the BCE auxiliary: standalone test metrics fall to 0.612 accuracy, 0.663 ROC AUC, 0.6531 log loss, 0.2304 Brier, and 43.56 total-points MAE. Fusion also falls to 0.637 accuracy, 0.6915 ROC AUC, and 0.6361 log loss. The explicit star-excluded potential probe remains below the original no-potential probe: embedding-only early-history ROC is 0.806, average precision is 0.493, and top-decile lift is 4.65. Same-roster star labels appear to distort the representation whether trained as BCE or in-batch ranking. The next version should use true star-excluded encoder folds or a separate potential encoder trained in the same held-out-star shape as the evaluation.
- The true star-excluded encoder wrapper is implemented in `src.text_history_star_excluded` behind `train-text-history-star-excluded`. It trains each encoder fold after removing that fold's held-out star players from supervised train rows, exports all split embeddings, and runs a fixed held-out potential probe on those same held-out stars against disjoint controls. A 256-example one-fold smoke run completed end to end, followed by the full five-fold future-text encoder-freeze run in `text_history_star_excluded_encoder_future_text_full/`. The fold train rows confirm real exclusion, dropping from 2,725 to 2,508 / 2,345 / 2,169 / 2,020 / 2,270 depending on held-out stars. Mean standalone fold metrics are 0.622 accuracy, 0.662 ROC AUC, 0.6539 log loss, 0.2306 Brier, and 44.00 total-points MAE. The fixed held-out potential probe preserves most of the original potential signal: embedding-only early-history macro ROC AUC is 0.802, average precision is 0.482, and top-decile lift is 4.35, versus the earlier non-excluded probe's 0.809 / 0.500 / 4.78. The feature ablation confirms this is learned-representation signal rather than metadata leakage: context-only early-history ROC AUC is only 0.610 and average precision is 0.124, while embedding-plus-context is essentially unchanged at 0.802 ROC AUC and 0.481 average precision. This validates the [[AYYLMAO]] potential idea under true star-excluded encoder training, but it is still a probe, not yet a deployable potential head.
- A separate reusable potential-score artifact is now implemented in `src.text_history_potential` via `run-text-history-potential-probe --star-excluded-results`. It consumes the full star-excluded encoder fold manifest, trains fold-local logistic potential heads, and writes time-stamped out-of-fold player-side scores plus latest per-player scores. In `text_history_star_excluded_potential_model/`, the all-row early-history score reaches 0.799 ROC AUC, 0.486 average precision, and 4.49 top-decile lift; macro early-history is 0.802 ROC AUC, 0.482 average precision, and 4.35 top-decile lift. The latest-player slice reaches 0.865 ROC AUC, 0.418 average precision, and 5.54 top-decile lift. Raw probabilities saturate, so `potential_percentile` and `latest_potential_percentile` are the practical potential metrics until a proper calibration layer is added.
- The potential-score inspection report is also generated in the same directory. It writes decile tables plus top latest players, top latest false positives, and lowest latest false negatives. The latest-player top decile has a 0.211 star rate against a 0.038 base rate. The early-history top decile has a 0.359 star rate against a 0.080 base rate. The highest latest false positives include Botic Van De Zandschulp, Hubert Hurkacz, Leylah Fernandez, Adrian Mannarino, and Martina Trevisan; the lowest latest false negatives include Simona Halep, Stan Wawrinka, Lindsay Davenport, Serena Williams, and Kim Clijsters. This is an inspection/calibration artifact, not a new winner-model input.
- A ranked latest-player potential report now sits beside the inspection files as CSV and Markdown. It has 892 player rows and labels percentile buckets only: 90 `top_decile`, 134 `high`, 223 `watchlist`, and 445 `baseline`. This is the current human-facing answer to the [[AYYLMAO]] potential question: a sortable player ranking from `latest_potential_percentile`, not a calibrated star probability.
- The minimal calibration audit is now part of `text_history_potential_inspection.*`. It confirms why the percentile framing is necessary: latest-player rows have a 0.038 base star rate but a 0.178 mean raw score, with Brier 0.057, log loss 0.236, and quantile ECE 0.140. Early-history rows have a 0.080 base rate, 0.163 mean raw score, Brier 0.062, log loss 0.247, and ECE 0.083. The ranking is useful; the raw score is overconfident as a probability.

Qwen log-probability scoring status:

- `evaluate-qwen-lora` now supports local/offline adapter loading, `--existing-report` reuse, `--start-offset`, length-sorted scoring batches, and `--score-winner-logprobs`.
- Scored chunk reports can be merged into a full report with `--merge-scored-chunks`; `--merge-scored-chunk-dir` merges every scored JSON chunk in a directory while ignoring `chunk_manifest.json`. Merged reports include `score_coverage` metadata.
- `evaluate-qwen-lora` also supports `--score-chunk-dir`, `--chunk-size`, and `--max-chunks`, which loads the adapter once, writes each scored chunk as a reusable JSON artifact, and skips already-written chunks.
- Fusion now requires at least 95% Qwen probability coverage among Qwen-covered rows before using `qwen_winner_probability`. Below that threshold it falls back to generated hard-label predictions, preventing partial pilot chunks from becoming a misleading headline fusion signal while not penalizing rows that were never eligible for Qwen summaries.
- Fusion also chooses the Qwen signal source consistently across validation and test. It only calibrates on Qwen probabilities if both validation and test meet the coverage threshold; otherwise both sides use generated hard-label predictions.
- A 64-row validation pilot completed. Generated hard-label accuracy was 0.578, while the probability-like next-token signal reached 0.594 accuracy, 0.670 log loss, 0.239 Brier, and 0.667 ROC AUC.
- The full validation scored report now covers 996 of 996 rows, 100% validation coverage, by merging the original 64-row pilot with all reusable validation chunk files through `qwen_scored_chunks_validation`.
- On the fully scored validation split, the probability-like Qwen signal has 0.557 accuracy, 0.698 log loss, 0.252 Brier, and 0.629 ROC AUC. This is weaker than the generated hard-label validation accuracy, so the current adapter's next-token probability should not be treated as a calibrated winner probability yet.
- `qwen_prediction_features_validation_scored.parquet` confirms full validation scoring but 0 scored test rows. A scratch fusion run with this table correctly falls back to hard-label Qwen on both validation and test because test probability coverage is still below the 95% guard.
- Test split scoring is complete in `qwen_scored_chunks_test`: 4,641 of 4,641 Qwen-covered rows are scored, 100.0% coverage. On the full Qwen-covered test split, the probability-like Qwen signal has 0.499 accuracy, 0.735 log loss, 0.269 Brier, and 0.618 ROC AUC.
- `qwen_prediction_features_validation_test_scored.parquet` combines the full validation scored report with the full test scored report. A scratch fusion run with this table uses `qwen_winner_probability`: the calibrated fusion result is 0.637 accuracy, 0.631 log loss, 0.220 Brier, and 0.698 ROC AUC. This is slightly worse than the hard-label Qwen fusion result, 0.642 accuracy, 0.630 log loss, 0.220 Brier, and 0.699 ROC AUC, so the main fusion artifact should keep Qwen as generated hard labels rather than replacing it with next-token probabilities.

First ablation report, using the same 2020+ test split and minimum 100 rows per slice:

- Surface: point aggregates help on hard courts, while structured-only remains stronger on clay. Calibrated fusion is best on grass by log loss and Brier score.
- Tour: structured-only is stronger for the men's tour, while point aggregates help more for the women's tour.
- Round bucket: the fused models work best in early rounds; finals and semifinals remain noisier and harder.
- History depth: point aggregates help most when both players have 3-9 prior charted matches; calibrated fusion has the best probability quality for most history-depth buckets.

Qwen LoRA status:

- The project has a `qwen` optional dependency extra containing `transformers`, `peft`, `accelerate`, and `datasets`.
- `prepare-qwen-lora check` verifies that those optional packages are available.
- Qwen supervised data is now split chronologically before adapter training: train before 2018, validation in 2018-2019, and test from 2020 onward.
- `prepare-qwen-lora train --manifest data/research/corrected_path/qwen_lora_run.json` is the full local training entry point and currently reads only `qwen_match_summaries_train.jsonl.gz`.
- A bounded smoke run has completed with `Qwen/Qwen3-0.6B`, `--max-examples 2`, and `--max-steps 1`, producing `data/research/corrected_path/qwen_lora_smoke_adapter`.
- A bounded pilot run has completed with `Qwen/Qwen3-0.6B`, `--max-examples 128`, and `--max-steps 16`, producing `data/research/corrected_path/qwen_lora_pilot_adapter`.
- The pilot adapter has a bounded validation generation report on 16 examples: parse rate 1.000, winner accuracy 0.375, and total-points MAE 41.19.
- A larger bounded pilot run has completed with `Qwen/Qwen3-0.6B`, `--max-examples 512`, and `--max-steps 64`, producing `data/research/corrected_path/qwen_lora_pilot512_adapter`.
- The larger pilot has a bounded validation generation report on 64 examples: parse rate 1.000, winner accuracy 0.484, and total-points MAE 46.19.
- A full fallback adapter run has completed with `Qwen/Qwen3-0.6B` over all 2,249 train-split examples for one epoch, producing `data/research/corrected_path/qwen_lora_fallback_full_adapter`.
- The full fallback adapter has a full validation generation report on 996 examples: parse rate 1.000, winner accuracy 0.564, and total-points MAE 48.66.
- The full fallback adapter has a full 2020+ test generation report on 4,641 Qwen-covered examples: parse rate 1.000, winner accuracy 0.579, and total-points MAE 47.78.
- Parsed Qwen predictions are now included in calibrated fusion. The fallback LM is measurable but still weaker than the structured pipeline; its useful role is currently as a calibrated weak signal rather than a standalone predictor.

## Next Execution Steps

1. Keep `qwen_prediction_features.parquet` and the main fusion artifact on generated Qwen hard labels; the full next-token probability audit is complete and did not improve calibrated fusion.
2. Target-slice supervised weighting is complete. It improves the intended `grass + 100-499` and `short/medium + 100-499` gates but hurts calibrated fusion, so do not keep increasing row weights as the main path. The exact `grass + 100-499 + short/medium` intersection still has only 74 rows and should stay inspection-only until more data is available.
3. Treat the cold-start prior as the new standalone text-history winner baseline, but keep the main fusion artifact on the older text-history signal until a better fusion interface is found.
4. Shallow fusion features are now a negative result: base/sparse probabilities, cold-start gates, Platt-calibrated text-history probability, and compact embedding geometry all failed to improve fusion quality. Do not keep stacking validation-fitted scalar or geometry diagnostics into the same logistic fusion layer.
5. The lightweight frozen-embedding matchup probe is complete and negative, and the first trainable snapshot-set model is a partial positive. Feeding snapshot probabilities into calibrated fusion is complete, evaluating learned snapshot states against the star-excluded potential probe is complete, and the same-roster potential-supervised snapshot run is complete. Do not keep probing shallow cosine/difference/product geometry or same-roster potential auxiliaries. The next evidence-producing step is true held-out-star or out-of-fold potential supervision for the snapshot/set branch.
6. The first star-excluded potential probe remains positive under true star-excluded encoder folds, while both cheap in-model potential auxiliaries are negative. Stop adding same-roster star-label losses to the matchup model. The separate potential-score artifact, inspection report, ranked latest-player potential report, and calibration audit now exist. Keep using percentiles for exploration; only fit a real calibration layer if a downstream UI or decision needs probabilities.

## Open Design Notes

- `point_description` is currently compact notation, not prose. The dataset builder emits `point_code` and deterministic decoded `point_text` while keeping `point_description` as a backward-compatible compact-code alias. The checked-in dataset artifact has now been regenerated with that schema: `points.parquet` has 1,853,115 rows and includes `point_code`, `point_text`, and `point_description`; `lm_point_examples.jsonl.gz` was regenerated with 200,000 timeline-spread decoded point examples and restored in the manifest.
- The exact match linked from [[example]] was not present in the current raw charting CSV snapshot. Future builds may need direct page scraping for such examples.
- For Qwen training, keep target leakage checks strict: no target-match points in pre-match inputs.
- [[AYYLMAO]] Ideas asks whether learned player embeddings can estimate player "potential" or star likelihood. The current metadata-aware text-history model now emits time-stamped player embeddings, an exploratory nearest-prior-star diagnostic, a leave-star-out-style future-star diagnostic, a 5-fold held-out-star diagnostic, a time-safe player-identity contrastive diagnostic over existing embeddings, a frozen-embedding matchup probe, an explicit star-excluded supervised potential probe, and a reusable star-excluded potential-score export. Raw cosine proximity and shallow matchup geometry are negative, but the supervised star-excluded potential probe is positive, including the embedding-only early-history ablation. The BCE and pairwise-ranking in-model auxiliaries did not improve that probe, so future-potential is currently best treated as a separately scored percentile signal, not as another same-roster auxiliary inside the matchup model.
