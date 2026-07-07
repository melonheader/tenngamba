from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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

from src.text_history_cross_encoder import (
    build_text_history_examples,
    chronological_splits,
    load_text_history_cross_encoder,
    predict_text_history_player_embeddings,
)


def run_text_history_embedding_matchup(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    max_history_tokens: int | None = None,
    min_history_tokens: int = 8,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    batch_size: int = 128,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model, _, _, config = load_text_history_cross_encoder(checkpoint_path)
    examples = build_text_history_examples(
        event_data_path,
        matches_path,
        match_features_path,
        max_history_tokens=max_history_tokens or config.max_history_tokens,
        min_history_tokens=min_history_tokens,
        start_year=start_year,
    )
    train, validation, test = chronological_splits(examples, validation_year, test_year)
    embeddings = export_embedding_splits(model, train, validation, test, batch_size)
    embedding_path = output_dir / "text_history_embedding_matchup_embeddings.parquet"
    embeddings.to_parquet(embedding_path, index=False)
    features = build_embedding_matchup_features(embeddings)
    feature_path = output_dir / "text_history_embedding_matchup_features.parquet"
    features.to_parquet(feature_path, index=False)
    results = evaluate_embedding_matchup(features, validation_year, test_year)
    results["embedding_path"] = str(embedding_path)
    results["feature_path"] = str(feature_path)
    results["checkpoint_path"] = str(checkpoint_path)
    result_path = output_dir / "text_history_embedding_matchup_results.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def export_embedding_splits(
    model,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    batch_size: int,
) -> pd.DataFrame:
    frames = []
    for split_name, split_frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        if not split_frame.empty:
            frames.append(
                predict_text_history_player_embeddings(
                    model,
                    split_frame,
                    batch_size,
                    split_name,
                )
            )
    return pd.concat(frames, ignore_index=True)


def build_embedding_matchup_features(embeddings: pd.DataFrame) -> pd.DataFrame:
    embedding_columns = sorted(
        [column for column in embeddings.columns if column.startswith("emb_")],
        key=lambda column: int(column.split("_", 1)[1]),
    )
    if not embedding_columns:
        raise ValueError("No text-history embedding columns were available")
    side_a = (
        embeddings[embeddings["player_side"] == "a"]
        .drop_duplicates("match_id")
        .set_index("match_id")
    )
    side_b = (
        embeddings[embeddings["player_side"] == "b"]
        .drop_duplicates("match_id")
        .set_index("match_id")
    )
    match_ids = side_a.index.intersection(side_b.index)
    side_a = side_a.loc[match_ids].copy()
    side_b = side_b.loc[match_ids].copy()
    a_values = side_a[embedding_columns].to_numpy(dtype=float)
    b_values = side_b[embedding_columns].to_numpy(dtype=float)
    diff = a_values - b_values
    abs_diff = np.abs(diff)
    product = a_values * b_values
    rows = pd.DataFrame(
        {
            "match_id": match_ids.to_numpy(),
            "match_date": side_a["match_date"].to_numpy(),
            "year": side_a["year"].astype(int).to_numpy(),
            "split": side_a["split"].to_numpy(),
            "surface": side_a["surface"].to_numpy(),
            "winner_is_a": side_a["winner_is_a"].astype(int).to_numpy(),
            "target_total_points": side_a["target_total_points"].astype(float).to_numpy(),
            "history_a_points": side_a["history_points"].astype(float).to_numpy(),
            "history_b_points": side_b["history_points"].astype(float).to_numpy(),
        }
    )
    emb_a_norm = np.linalg.norm(a_values, axis=1)
    emb_b_norm = np.linalg.norm(b_values, axis=1)
    emb_dot = np.sum(product, axis=1)
    rows = pd.concat(
        [
            rows,
            pd.DataFrame(
                {
                    "min_history_points": rows[
                        ["history_a_points", "history_b_points"]
                    ].min(axis=1),
                    "history_points_diff": rows["history_a_points"]
                    - rows["history_b_points"],
                    "emb_a_norm": emb_a_norm,
                    "emb_b_norm": emb_b_norm,
                    "emb_dot": emb_dot,
                    "emb_cosine": emb_dot / np.clip(emb_a_norm * emb_b_norm, 1e-12, None),
                    "emb_l1": abs_diff.sum(axis=1),
                    "emb_l2": np.linalg.norm(diff, axis=1),
                },
                index=rows.index,
            ),
        ],
        axis=1,
    )
    embedding_interactions = {}
    for idx in range(a_values.shape[1]):
        embedding_interactions[f"emb_a_{idx}"] = a_values[:, idx]
        embedding_interactions[f"emb_b_{idx}"] = b_values[:, idx]
        embedding_interactions[f"emb_diff_{idx}"] = diff[:, idx]
        embedding_interactions[f"emb_abs_diff_{idx}"] = abs_diff[:, idx]
        embedding_interactions[f"emb_product_{idx}"] = product[:, idx]
    rows = pd.concat(
        [rows, pd.DataFrame(embedding_interactions, index=rows.index)],
        axis=1,
    )
    return rows.sort_values(["match_date", "match_id"]).reset_index(drop=True)


def evaluate_embedding_matchup(
    features: pd.DataFrame,
    validation_year: int = 2018,
    test_year: int = 2020,
) -> dict[str, object]:
    frame = features.dropna(subset=["winner_is_a", "target_total_points", "match_date"]).copy()
    train = frame[frame["year"] < validation_year]
    validation = frame[(frame["year"] >= validation_year) & (frame["year"] < test_year)]
    test = frame[frame["year"] >= test_year]
    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological train/validation/test split produced an empty set")
    feature_columns = embedding_matchup_feature_columns(train)
    classifier = embedding_classifier(train, feature_columns)
    val_probability = classifier.predict_proba(validation[feature_columns])[:, 1]
    test_probability = classifier.predict_proba(test[feature_columns])[:, 1]
    calibrated_val, calibrated_test = calibrate_probabilities(
        val_probability,
        validation["winner_is_a"].astype(int),
        test_probability,
    )
    regressor = embedding_points_regressor(train, feature_columns)
    test_points = regressor.predict(test[feature_columns])
    return {
        "split": {
            "validation_year": int(validation_year),
            "test_year": int(test_year),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_max_date": str(train["match_date"].max()),
            "validation_min_date": str(validation["match_date"].min()),
            "validation_max_date": str(validation["match_date"].max()),
            "test_min_date": str(test["match_date"].min()),
        },
        "feature_count": int(len(feature_columns)),
        "models": {
            "embedding_matchup_raw": classification_metrics(
                test["winner_is_a"].astype(int), test_probability
            ),
            "embedding_matchup_platt_calibrated": classification_metrics(
                test["winner_is_a"].astype(int), calibrated_test
            ),
            "embedding_matchup_validation_raw": classification_metrics(
                validation["winner_is_a"].astype(int), val_probability
            ),
            "embedding_matchup_validation_platt_calibrated": classification_metrics(
                validation["winner_is_a"].astype(int), calibrated_val
            ),
        },
        "total_points": {
            "mae": float(mean_absolute_error(test["target_total_points"], test_points)),
            "rmse": float(mean_squared_error(test["target_total_points"], test_points) ** 0.5),
        },
        "slices": {
            "history_depth_bucket": embedding_matchup_history_slices(test, test_probability),
        },
    }


def embedding_matchup_feature_columns(frame: pd.DataFrame) -> list[str]:
    metadata = [
        "surface",
        "history_a_points",
        "history_b_points",
        "min_history_points",
        "history_points_diff",
        "emb_a_norm",
        "emb_b_norm",
        "emb_dot",
        "emb_cosine",
        "emb_l1",
        "emb_l2",
    ]
    embedding_features = [
        column
        for column in frame.columns
        if column.startswith(("emb_a_", "emb_b_", "emb_diff_", "emb_abs_diff_", "emb_product_"))
        and column not in metadata
    ]
    return [column for column in metadata + embedding_features if column in frame.columns]


def embedding_classifier(train: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    classifier = Pipeline(
        [
            ("prep", _preprocessor(train, feature_columns)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    random_state=42,
                ),
            ),
        ]
    )
    classifier.fit(train[feature_columns], train["winner_is_a"].astype(int))
    return classifier


def embedding_points_regressor(train: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    regressor = Pipeline(
        [
            ("prep", _preprocessor(train, feature_columns)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    random_state=42,
                ),
            ),
        ]
    )
    regressor.fit(train[feature_columns], train["target_total_points"])
    return regressor


def calibrate_probabilities(
    validation_probability: np.ndarray,
    validation_labels: pd.Series,
    test_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    calibrator = LogisticRegression(random_state=42)
    calibrator.fit(_logits(validation_probability).reshape(-1, 1), validation_labels)
    return (
        calibrator.predict_proba(_logits(validation_probability).reshape(-1, 1))[:, 1],
        calibrator.predict_proba(_logits(test_probability).reshape(-1, 1))[:, 1],
    )


def classification_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    probabilities = np.clip(probabilities.astype(float), 1e-6, 1 - 1e-6)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def embedding_matchup_history_slices(
    test: pd.DataFrame,
    probability: np.ndarray,
) -> dict[str, dict[str, float]]:
    frame = test.copy()
    frame["probability"] = probability
    frame["history_depth_bucket"] = pd.cut(
        frame["min_history_points"],
        bins=[-np.inf, 99, 499, 1999, np.inf],
        labels=["0-99", "100-499", "500-1999", "2000+"],
    ).astype(str)
    rows = {}
    for bucket, group in frame.groupby("history_depth_bucket"):
        if len(group) >= 25:
            rows[str(bucket)] = classification_metrics(
                group["winner_is_a"].astype(int),
                group["probability"].to_numpy(dtype=float),
            ) | {"rows": float(len(group))}
    return rows


def _preprocessor(frame: pd.DataFrame, feature_columns: list[str]) -> ColumnTransformer:
    categorical = [column for column in ("surface",) if column in feature_columns]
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
                lambda data: [column for column in data.columns if column not in categorical],
            ),
        ],
        verbose_feature_names_out=False,
    )


def _logits(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability.astype(float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a lightweight matchup model from text-history embeddings.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--event-data",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder_points.parquet"),
    )
    parser.add_argument(
        "--matches",
        type=Path,
        default=Path("data/datasets/tis_dataset/matches.parquet"),
    )
    parser.add_argument(
        "--match-features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/research/corrected_path/text_history_cross_encoder.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path/text_history_embedding_matchup"),
    )
    parser.add_argument("--max-history-tokens", type=int, default=0)
    parser.add_argument("--min-history-tokens", type=int, default=8)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    start_year = None if args.start_year <= 0 else args.start_year
    max_history_tokens = None if args.max_history_tokens <= 0 else args.max_history_tokens
    results = run_text_history_embedding_matchup(
        args.event_data,
        args.matches,
        args.match_features,
        args.checkpoint,
        args.output_dir,
        max_history_tokens,
        args.min_history_tokens,
        start_year,
        args.validation_year,
        args.test_year,
        args.batch_size,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
