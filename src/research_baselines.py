from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.research_features import write_feature_artifacts


STRUCTURED_FEATURES = [
    "surface_encoded",
    "player_a_age",
    "player_b_age",
    "age_diff",
    "player_a_height",
    "player_b_height",
    "height_diff",
    "player_a_hand",
    "player_b_hand",
    "same_country",
    "pre_a_matches",
    "pre_b_matches",
    "pre_a_win_rate",
    "pre_b_win_rate",
    "pre_a_surface_matches",
    "pre_b_surface_matches",
    "pre_a_surface_win_rate",
    "pre_b_surface_win_rate",
    "pre_a_elo",
    "pre_b_elo",
    "pre_diff_matches",
    "pre_diff_win_rate",
    "pre_diff_surface_win_rate",
    "pre_diff_elo",
]

POINT_AGGREGATE_FEATURES = [
    "pre_a_serve_win_rate",
    "pre_b_serve_win_rate",
    "pre_a_return_win_rate",
    "pre_b_return_win_rate",
    "pre_a_first_serve_in_rate",
    "pre_b_first_serve_in_rate",
    "pre_a_ace_unreturnable_rate",
    "pre_b_ace_unreturnable_rate",
    "pre_a_double_fault_rate",
    "pre_b_double_fault_rate",
    "pre_a_winner_rate",
    "pre_b_winner_rate",
    "pre_a_unforced_error_rate",
    "pre_b_unforced_error_rate",
    "pre_a_forced_error_rate",
    "pre_b_forced_error_rate",
    "pre_a_approach_rate",
    "pre_b_approach_rate",
    "pre_a_avg_return_depth",
    "pre_b_avg_return_depth",
    "pre_a_avg_rally_shots",
    "pre_b_avg_rally_shots",
    "pre_diff_serve_win_rate",
    "pre_diff_return_win_rate",
    "pre_diff_first_serve_in_rate",
    "pre_diff_ace_unreturnable_rate",
    "pre_diff_double_fault_rate",
    "pre_diff_winner_rate",
    "pre_diff_unforced_error_rate",
    "pre_diff_approach_rate",
    "pre_diff_avg_return_depth",
    "pre_diff_avg_rally_shots",
]

CATEGORICAL_FEATURES = ["tour", "round"]


def run_baselines(
    dataset_dir: Path,
    output_dir: Path,
    test_year: int | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / "time_safe_match_features.parquet"
    if not feature_path.exists():
        write_feature_artifacts(dataset_dir, output_dir)
    features = pd.read_parquet(feature_path)
    results = evaluate_feature_sets(features, test_year)
    result_path = output_dir / "baseline_results.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def evaluate_feature_sets(features: pd.DataFrame, test_year: int | None = None) -> dict[str, object]:
    frame = features.dropna(subset=["winner_is_a", "target_total_points", "match_date"]).copy()
    if test_year is None:
        test_year = int(frame["year"].quantile(0.8))
    train = frame[frame["year"] < test_year]
    test = frame[frame["year"] >= test_year]
    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty train or test set")

    evaluations = {
        "structured": evaluate_one_feature_set(train, test, STRUCTURED_FEATURES),
        "structured_plus_points": evaluate_one_feature_set(
            train, test, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
        ),
    }
    return {
        "split": {
            "test_year": test_year,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_max_date": str(train["match_date"].max()),
            "test_min_date": str(test["match_date"].min()),
        },
        "evaluations": evaluations,
    }


def evaluate_one_feature_set(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> dict[str, object]:
    present_features = [feature for feature in features if feature in train.columns]
    categorical = [feature for feature in CATEGORICAL_FEATURES if feature in train.columns]
    model_features = present_features + categorical

    x_train = train[model_features]
    y_train = train["winner_is_a"].astype(int)
    x_test = test[model_features]
    y_test = test["winner_is_a"].astype(int)

    classifier = Pipeline(
        [
            ("prep", _preprocessor(categorical)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    random_state=42,
                ),
            ),
        ]
    )
    classifier.fit(x_train, y_train)
    probabilities = classifier.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    reg_train = train.dropna(subset=["target_total_points"])
    reg_test = test.dropna(subset=["target_total_points"])
    regressor = Pipeline(
        [
            ("prep", _preprocessor(categorical)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    random_state=42,
                ),
            ),
        ]
    )
    regressor.fit(reg_train[model_features], reg_train["target_total_points"])
    point_predictions = regressor.predict(reg_test[model_features])

    return {
        "feature_count": len(model_features),
        "winner": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
            "brier": float(brier_score_loss(y_test, probabilities)),
            "roc_auc": _safe_auc(y_test, probabilities),
        },
        "total_points": {
            "mae": float(mean_absolute_error(reg_test["target_total_points"], point_predictions)),
            "rmse": float(
                mean_squared_error(
                    reg_test["target_total_points"], point_predictions
                )
                ** 0.5
            ),
        },
    }


def _preprocessor(categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
            (
                "numeric",
                SimpleImputer(strategy="median"),
                lambda frame: [column for column in frame.columns if column not in categorical],
            ),
        ],
        verbose_feature_names_out=False,
    )


def _safe_auc(y_true: pd.Series, probabilities: np.ndarray) -> float | None:
    if len(set(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, probabilities))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run corrected-path tennis baselines.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/datasets/tis_dataset"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    parser.add_argument("--test-year", type=int, default=2020)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results = run_baselines(args.dataset_dir, args.output_dir, args.test_year)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
