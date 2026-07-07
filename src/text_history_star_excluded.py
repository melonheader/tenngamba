from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.text_history_cross_encoder import (
    DEFAULT_STAR_PLAYER_NAMES,
    build_text_history_examples,
    train_text_history_cross_encoder,
)
from src.text_history_embedding_matchup import run_text_history_embedding_matchup
from src.text_history_potential import evaluate_fixed_star_excluded_potential_fold


def run_star_excluded_encoder_folds(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    vocab_path: Path,
    output_dir: Path,
    folds: int = 5,
    max_folds: int = 0,
    max_history_tokens: int = 256,
    min_history_tokens: int = 8,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    epochs: int = 3,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    max_examples: int | None = None,
    summary_future_text_pretrain_epochs: int = 0,
    summary_pretrain_freeze_encoder: bool = False,
    summary_future_text_ranking_temperature: float = 0.2,
    summary_future_text_max_tokens: int = 128,
    summary_trajectory_window_matches: int = 3,
    contrastive_pairs_per_player: int = 2,
    early_history_points: int = 500,
    feature_set: str = "embedding_only",
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = build_text_history_examples(
        event_data_path,
        matches_path,
        match_features_path,
        max_history_tokens=max_history_tokens,
        min_history_tokens=min_history_tokens,
        start_year=start_year,
    )
    if max_examples is not None and len(examples) > max_examples:
        spread_idx = np.linspace(0, len(examples) - 1, max_examples, dtype=int)
        examples = examples.iloc[spread_idx].reset_index(drop=True)
    fold_specs = build_star_excluded_fold_specs(examples, DEFAULT_STAR_PLAYER_NAMES, folds)
    if max_folds > 0:
        fold_specs = fold_specs[:max_folds]
    fold_results = []
    for fold in fold_specs:
        fold_dir = output_dir / f"fold_{fold['fold']}"
        model_dir = fold_dir / "model"
        matchup_dir = fold_dir / "embedding_matchup"
        model_results = train_text_history_cross_encoder(
            event_data_path,
            matches_path,
            match_features_path,
            vocab_path,
            model_dir,
            max_history_tokens,
            min_history_tokens,
            start_year,
            validation_year,
            test_year,
            epochs,
            batch_size,
            learning_rate,
            max_examples,
            Path("data/research/corrected_path/baseline_results.json"),
            0.0,
            0.1,
            False,
            contrastive_pairs_per_player,
            0,
            4,
            128,
            0.2,
            False,
            1.0,
            0.0,
            0.2,
            0,
            summary_pretrain_freeze_encoder,
            False,
            0.0,
            summary_trajectory_window_matches,
            0.0,
            0.2,
            0.0,
            summary_future_text_ranking_temperature,
            summary_future_text_max_tokens,
            summary_future_text_pretrain_epochs,
            0.0,
            True,
            0.0,
            True,
            fold["heldout_star_player_names"],
        )
        matchup_results = run_text_history_embedding_matchup(
            event_data_path,
            matches_path,
            match_features_path,
            Path(model_results["model_path"]),
            matchup_dir,
            max_history_tokens,
            min_history_tokens,
            start_year,
            validation_year,
            test_year,
            batch_size,
        )
        embeddings = pd.read_parquet(matchup_results["embedding_path"])
        probe_results, probe_scores = evaluate_fixed_star_excluded_potential_fold(
            embeddings,
            set(fold["heldout_star_player_names"]),
            set(fold["eval_control_player_names"]),
            DEFAULT_STAR_PLAYER_NAMES,
            early_history_points,
            feature_set,
        )
        probe_dir = fold_dir / "potential_probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        if not probe_scores.empty:
            probe_scores.to_parquet(
                probe_dir / "text_history_star_excluded_encoder_probe_scores.parquet",
                index=False,
            )
        (probe_dir / "text_history_star_excluded_encoder_probe_results.json").write_text(
            json.dumps(probe_results, indent=2) + "\n"
        )
        fold_results.append(
            {
                **fold,
                "model_path": model_results["model_path"],
                "model_test_metrics": model_results["test_metrics"],
                "embedding_path": matchup_results["embedding_path"],
                "probe_results_path": str(
                    probe_dir / "text_history_star_excluded_encoder_probe_results.json"
                ),
                "probe": probe_results,
            }
        )
    results = {
        "name": "text_history_star_excluded_encoder_folds",
        "folds_requested": int(folds),
        "folds_run": int(len(fold_results)),
        "max_examples": max_examples,
        "feature_set": feature_set,
        "summary_future_text_pretrain_epochs": summary_future_text_pretrain_epochs,
        "summary_pretrain_freeze_encoder": bool(summary_pretrain_freeze_encoder),
        "macro_probe": macro_probe_metrics(fold_results),
        "fold_results": fold_results,
    }
    (output_dir / "text_history_star_excluded_encoder_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    return results


def build_star_excluded_fold_specs(
    examples: pd.DataFrame,
    star_player_names: set[str],
    folds: int,
) -> list[dict[str, object]]:
    players = set(examples["player_a_name"]) | set(examples["player_b_name"])
    available_stars = sorted(players & star_player_names)
    controls = sorted(players - star_player_names)
    fold_count = min(folds, len(available_stars), len(controls))
    if fold_count < 1:
        raise ValueError("No star-excluded folds could be built from the examples")
    specs = []
    for fold_idx in range(fold_count):
        specs.append(
            {
                "fold": fold_idx,
                "heldout_star_player_names": [
                    player
                    for idx, player in enumerate(available_stars)
                    if idx % fold_count == fold_idx
                ],
                "eval_control_player_names": [
                    player for idx, player in enumerate(controls) if idx % fold_count == fold_idx
                ],
            }
        )
    return specs


def macro_probe_metrics(fold_results: list[dict[str, object]]) -> dict[str, object]:
    rows = [
        fold["probe"]["early_history_rows"]
        for fold in fold_results
        if "early_history_rows" in fold["probe"]
    ]
    return {
        metric: float(np.mean([row[metric] for row in rows if row.get(metric) is not None]))
        if any(row.get(metric) is not None for row in rows)
        else None
        for metric in ("roc_auc", "average_precision", "top_decile_lift")
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train text-history encoder folds with held-out star players excluded."
    )
    parser.add_argument(
        "--event-data",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder_points.parquet"),
    )
    parser.add_argument("--matches", type=Path, default=Path("data/datasets/tis_dataset/matches.parquet"))
    parser.add_argument(
        "--match-features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument("--vocab", type=Path, default=Path("data/research/corrected_path/event_vocab.json"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path/text_history_star_excluded_encoder_folds"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--max-history-tokens", type=int, default=256)
    parser.add_argument("--min-history-tokens", type=int, default=8)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--summary-future-text-pretrain-epochs", type=int, default=0)
    parser.add_argument("--summary-pretrain-freeze-encoder", action="store_true")
    parser.add_argument("--summary-future-text-ranking-temperature", type=float, default=0.2)
    parser.add_argument("--summary-future-text-max-tokens", type=int, default=128)
    parser.add_argument("--summary-trajectory-window-matches", type=int, default=3)
    parser.add_argument("--contrastive-pairs-per-player", type=int, default=2)
    parser.add_argument("--early-history-points", type=int, default=500)
    parser.add_argument(
        "--feature-set",
        choices=["embedding_plus_context", "embedding_only", "context_only"],
        default="embedding_only",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    start_year = None if args.start_year <= 0 else args.start_year
    max_examples = None if args.max_examples <= 0 else args.max_examples
    results = run_star_excluded_encoder_folds(
        args.event_data,
        args.matches,
        args.match_features,
        args.vocab,
        args.output_dir,
        args.folds,
        args.max_folds,
        args.max_history_tokens,
        args.min_history_tokens,
        start_year,
        args.validation_year,
        args.test_year,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        max_examples,
        args.summary_future_text_pretrain_epochs,
        args.summary_pretrain_freeze_encoder,
        args.summary_future_text_ranking_temperature,
        args.summary_future_text_max_tokens,
        args.summary_trajectory_window_matches,
        args.contrastive_pairs_per_player,
        args.early_history_points,
        args.feature_set,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
