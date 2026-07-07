from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.research_baselines import POINT_AGGREGATE_FEATURES, STRUCTURED_FEATURES
from src.research_fusion import (
    event_embedding_feature_names,
    fit_probability_model,
    predict_probabilities,
)


PROBABILITY_COLUMNS = {
    "structured": "structured_probability",
    "structured_plus_points": "structured_plus_points_probability",
    "structured_plus_points_plus_event_embeddings": (
        "structured_plus_points_plus_event_embeddings_probability"
    ),
    "average_fusion": "average_fusion_probability",
    "logistic_calibrated_fusion": "logistic_calibrated_fusion_probability",
}


def run_ablation_report(
    features_path: Path,
    output_dir: Path,
    event_features_path: Path | None = None,
    validation_year: int = 2018,
    test_year: int = 2020,
    min_rows: int = 100,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_parquet(features_path)
    if event_features_path is not None and event_features_path.exists():
        features = features.merge(pd.read_parquet(event_features_path), on="match_id", how="left")

    predictions = build_fusion_predictions(features, validation_year, test_year)
    report = {
        "split": {
            "validation_year": validation_year,
            "test_year": test_year,
            "test_rows": int(len(predictions)),
        },
        "min_rows": min_rows,
        "slices": {
            "surface": evaluate_slices(predictions, "surface", min_rows),
            "tour": evaluate_slices(predictions, "tour", min_rows),
            "round_bucket": evaluate_slices(predictions, "round_bucket", min_rows),
            "history_depth_bucket": evaluate_slices(
                predictions, "history_depth_bucket", min_rows
            ),
        },
    }
    (output_dir / "ablation_results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def build_fusion_predictions(
    features: pd.DataFrame, validation_year: int = 2018, test_year: int = 2020
) -> pd.DataFrame:
    frame = features.dropna(subset=["winner_is_a", "match_date"]).copy()
    train = frame[frame["year"] < validation_year]
    validation = frame[(frame["year"] >= validation_year) & (frame["year"] < test_year)]
    test = frame[frame["year"] >= test_year].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological train/validation/test split produced an empty set")

    structured = fit_probability_model(train, STRUCTURED_FEATURES)
    points = fit_probability_model(train, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES)
    event_features = event_embedding_feature_names(train)
    event_model = None
    if event_features:
        event_model = fit_probability_model(
            train, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features
        )

    val_parts = [
        predict_probabilities(structured, validation, STRUCTURED_FEATURES),
        predict_probabilities(
            points, validation, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
        ),
    ]
    test_parts = [
        predict_probabilities(structured, test, STRUCTURED_FEATURES),
        predict_probabilities(
            points, test, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
        ),
    ]

    test[PROBABILITY_COLUMNS["structured"]] = test_parts[0]
    test[PROBABILITY_COLUMNS["structured_plus_points"]] = test_parts[1]
    if event_model is not None:
        val_events = predict_probabilities(
            event_model,
            validation,
            STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features,
        )
        test_events = predict_probabilities(
            event_model,
            test,
            STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features,
        )
        val_parts.append(val_events)
        test_parts.append(test_events)
        test[PROBABILITY_COLUMNS["structured_plus_points_plus_event_embeddings"]] = (
            test_events
        )

    val_probs = np.column_stack(val_parts)
    test_probs = np.column_stack(test_parts)
    calibrator = LogisticRegression(random_state=42)
    calibrator.fit(val_probs, validation["winner_is_a"].astype(int))
    test[PROBABILITY_COLUMNS["average_fusion"]] = test_probs.mean(axis=1)
    test[PROBABILITY_COLUMNS["logistic_calibrated_fusion"]] = calibrator.predict_proba(
        test_probs
    )[:, 1]
    test["round_bucket"] = test["round"].map(round_bucket)
    test["history_depth_bucket"] = history_depth_bucket(test)
    return test


def evaluate_slices(
    predictions: pd.DataFrame, group_column: str, min_rows: int = 100
) -> dict[str, object]:
    result = {}
    for group_value, group in predictions.groupby(group_column, dropna=False):
        if len(group) < min_rows:
            continue
        metrics = {}
        for model_name, probability_column in PROBABILITY_COLUMNS.items():
            if probability_column in group:
                metrics[model_name] = safe_classification_metrics(
                    group["winner_is_a"].astype(int), group[probability_column].to_numpy()
                )
        result[str(group_value)] = {"rows": int(len(group)), "models": metrics}
    return result


def safe_classification_metrics(
    y_true: pd.Series, probabilities: np.ndarray
) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "roc_auc": 0.0,
    }
    if len(set(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return metrics


def round_bucket(value: object) -> str:
    normalized = str(value).strip().upper()
    if normalized in {"F", "SF", "QF"}:
        return normalized
    if normalized.startswith("R"):
        return "early_round"
    if normalized.startswith("Q"):
        return "qualifying"
    return "other"


def history_depth_bucket(frame: pd.DataFrame) -> pd.Series:
    minimum_history = frame[["pre_a_matches", "pre_b_matches"]].min(axis=1)
    return pd.cut(
        minimum_history,
        bins=[-1, 0, 2, 9, 24, float("inf")],
        labels=["none", "1-2", "3-9", "10-24", "25+"],
    ).astype(str)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run corrected-path ablation reports.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--event-features",
        type=Path,
        default=Path("data/research/corrected_path/event_match_embedding_features.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path"),
    )
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    parser.add_argument("--min-rows", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run_ablation_report(
        args.features,
        args.output_dir,
        args.event_features,
        args.validation_year,
        args.test_year,
        args.min_rows,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
