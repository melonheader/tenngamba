from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.research_baselines import (
    CATEGORICAL_FEATURES,
    POINT_AGGREGATE_FEATURES,
    STRUCTURED_FEATURES,
)


MIN_QWEN_PROBABILITY_COVERAGE = 0.95

TEXT_HISTORY_MERGE_COLUMNS = {
    "winner_probability": "text_history_winner_probability",
    "base_winner_probability": "text_history_base_winner_probability",
    "sparse_winner_probability": "text_history_sparse_winner_probability",
    "sparse_winner_gate": "text_history_sparse_winner_gate",
    "cold_start_gate_a": "text_history_cold_start_gate_a",
    "cold_start_gate_b": "text_history_cold_start_gate_b",
}

TEXT_HISTORY_PROBABILITY_INPUTS = [
    "text_history_winner_probability",
    "text_history_base_winner_probability",
    "text_history_sparse_winner_probability",
]

TEXT_HISTORY_DIAGNOSTIC_INPUTS = [
    "text_history_sparse_winner_gate",
    "text_history_cold_start_gate_a",
    "text_history_cold_start_gate_b",
]

TEXT_HISTORY_EMBEDDING_PREFIX = "text_history_embedding_"

SNAPSHOT_MERGE_COLUMNS = {
    "winner_probability": "snapshot_winner_probability",
    "calibrated_winner_probability": "snapshot_calibrated_winner_probability",
}


def run_fusion(
    features_path: Path,
    output_dir: Path,
    event_features_path: Path | None = None,
    qwen_features_path: Path | None = None,
    text_history_predictions_path: Path | None = None,
    text_history_embeddings_path: Path | None = None,
    snapshot_predictions_path: Path | None = None,
    validation_year: int = 2018,
    test_year: int = 2020,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_parquet(features_path)
    if event_features_path is not None and event_features_path.exists():
        event_features = pd.read_parquet(event_features_path)
        features = features.merge(event_features, on="match_id", how="left")
    if qwen_features_path is not None and qwen_features_path.exists():
        qwen_features = pd.read_parquet(qwen_features_path)
        features = features.merge(qwen_features, on="match_id", how="left")
    if text_history_predictions_path is not None and text_history_predictions_path.exists():
        text_history = text_history_prediction_features(
            pd.read_parquet(text_history_predictions_path)
        )
        features = features.merge(text_history, on="match_id", how="left")
    if text_history_embeddings_path is not None and text_history_embeddings_path.exists():
        text_history_embeddings = text_history_embedding_features(
            pd.read_parquet(text_history_embeddings_path)
        )
        features = features.merge(text_history_embeddings, on="match_id", how="left")
    if snapshot_predictions_path is not None and snapshot_predictions_path.exists():
        snapshot_predictions = snapshot_prediction_features(
            pd.read_parquet(snapshot_predictions_path)
        )
        features = features.merge(snapshot_predictions, on="match_id", how="left")
    results = evaluate_fusion(features, validation_year, test_year)
    (output_dir / "fusion_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def evaluate_fusion(
    features: pd.DataFrame, validation_year: int = 2018, test_year: int = 2020
) -> dict[str, object]:
    frame = features.dropna(subset=["winner_is_a", "match_date"]).copy()
    train = frame[frame["year"] < validation_year]
    validation = frame[(frame["year"] >= validation_year) & (frame["year"] < test_year)]
    test = frame[frame["year"] >= test_year]
    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological train/validation/test split produced an empty set")

    structured = fit_probability_model(train, STRUCTURED_FEATURES)
    point_model = fit_probability_model(train, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES)
    event_features = event_embedding_feature_names(train)
    event_model = None
    if event_features:
        event_model = fit_probability_model(
            train, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features
        )

    test_structured = predict_probabilities(structured, test, STRUCTURED_FEATURES)
    test_points = predict_probabilities(
        point_model, test, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
    )
    val_probability_parts = [
        predict_probabilities(structured, validation, STRUCTURED_FEATURES),
        predict_probabilities(
            point_model, validation, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
        ),
    ]
    test_probability_parts = [test_structured, test_points]
    val_fusion_parts = list(val_probability_parts)
    test_fusion_parts = list(test_probability_parts)
    input_names = ["structured_probability", "structured_plus_points_probability"]
    model_metrics = {
        "structured": classification_metrics(test["winner_is_a"].astype(int), test_structured),
        "structured_plus_points": classification_metrics(
            test["winner_is_a"].astype(int), test_points
        ),
    }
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
        val_probability_parts.append(val_events)
        test_probability_parts.append(test_events)
        val_fusion_parts.append(val_events)
        test_fusion_parts.append(test_events)
        input_names.append("structured_plus_points_plus_event_embeddings_probability")
        model_metrics["structured_plus_points_plus_event_embeddings"] = classification_metrics(
            test["winner_is_a"].astype(int), test_events
        )
    qwen_validation, qwen_test, qwen_source = qwen_prediction_signals(validation, test)
    if qwen_validation is not None and qwen_test is not None:
        val_probability_parts.append(qwen_validation)
        test_probability_parts.append(qwen_test)
        val_fusion_parts.append(qwen_validation)
        test_fusion_parts.append(qwen_test)
        input_names.append(
            "qwen_winner_probability"
            if qwen_source == "probability"
            else "qwen_predicted_winner_probability"
        )
        qwen_test_mask = qwen_prediction_available(test, qwen_source)
        model_metrics["qwen_lora_covered_rows"] = classification_metrics(
            test.loc[qwen_test_mask, "winner_is_a"].astype(int),
            qwen_test[qwen_test_mask],
        ) | {"rows": float(qwen_test_mask.sum())}
    text_history_validation = text_history_prediction_signal(validation)
    text_history_test = text_history_prediction_signal(test)
    if text_history_validation is not None and text_history_test is not None:
        val_probability_parts.append(text_history_validation)
        test_probability_parts.append(text_history_test)
        val_fusion_parts.append(text_history_validation)
        test_fusion_parts.append(text_history_test)
        input_names.append("text_history_winner_probability")
        text_history_test_mask = text_history_prediction_available(test)
        model_metrics["text_history_cross_encoder"] = classification_metrics(
            test.loc[text_history_test_mask, "winner_is_a"].astype(int),
            text_history_test[text_history_test_mask],
        ) | {"rows": float(text_history_test_mask.sum())}
        text_history_calibrated_validation, text_history_calibrated_test = (
            calibrate_text_history_signal(
                text_history_validation,
                validation["winner_is_a"].astype(int),
                text_history_test,
            )
        )
        val_probability_parts.append(text_history_calibrated_validation)
        test_probability_parts.append(text_history_calibrated_test)
        val_fusion_parts.append(text_history_calibrated_validation)
        test_fusion_parts.append(text_history_calibrated_test)
        input_names.append("text_history_platt_calibrated_probability")
        model_metrics["text_history_platt_calibrated"] = classification_metrics(
            test.loc[text_history_test_mask, "winner_is_a"].astype(int),
            text_history_calibrated_test[text_history_test_mask],
        ) | {"rows": float(text_history_test_mask.sum())}
        text_history_extra_validation, text_history_extra_test, text_history_extra_names = (
            text_history_auxiliary_signals(validation, test)
        )
        val_fusion_parts.extend(text_history_extra_validation)
        test_fusion_parts.extend(text_history_extra_test)
        input_names.extend(text_history_extra_names)
    text_history_embedding_validation, text_history_embedding_test, text_history_embedding_names = (
        text_history_embedding_signals(validation, test)
    )
    val_fusion_parts.extend(text_history_embedding_validation)
    test_fusion_parts.extend(text_history_embedding_test)
    input_names.extend(text_history_embedding_names)
    snapshot_validation = snapshot_prediction_signal(validation)
    snapshot_test = snapshot_prediction_signal(test)
    if snapshot_validation is not None and snapshot_test is not None:
        val_probability_parts.append(snapshot_validation)
        test_probability_parts.append(snapshot_test)
        val_fusion_parts.append(snapshot_validation)
        test_fusion_parts.append(snapshot_test)
        input_names.append("snapshot_winner_probability")
        snapshot_test_mask = snapshot_prediction_available(test)
        model_metrics["snapshot_set_matchup"] = classification_metrics(
            test.loc[snapshot_test_mask, "winner_is_a"].astype(int),
            snapshot_test[snapshot_test_mask],
        ) | {"rows": float(snapshot_test_mask.sum())}
        snapshot_calibrated_validation = snapshot_calibrated_prediction_signal(validation)
        snapshot_calibrated_test = snapshot_calibrated_prediction_signal(test)
        if snapshot_calibrated_validation is None or snapshot_calibrated_test is None:
            snapshot_calibrated_validation, snapshot_calibrated_test = (
                calibrate_text_history_signal(
                    snapshot_validation,
                    validation["winner_is_a"].astype(int),
                    snapshot_test,
                )
            )
        val_fusion_parts.append(snapshot_calibrated_validation)
        test_fusion_parts.append(snapshot_calibrated_test)
        input_names.append("snapshot_platt_calibrated_probability")
        model_metrics["snapshot_set_platt_calibrated"] = classification_metrics(
            test.loc[snapshot_test_mask, "winner_is_a"].astype(int),
            snapshot_calibrated_test[snapshot_test_mask],
        ) | {"rows": float(snapshot_test_mask.sum())}

    val_fusion = np.column_stack(val_fusion_parts)
    test_fusion = np.column_stack(test_fusion_parts)

    calibrator = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    calibrator.fit(val_fusion, validation["winner_is_a"].astype(int))
    fused_probs = calibrator.predict_proba(test_fusion)[:, 1]
    average_probs = np.column_stack(test_probability_parts).mean(axis=1)
    y_test = test["winner_is_a"].astype(int)

    return {
        "split": {
            "validation_year": validation_year,
            "test_year": test_year,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_max_date": str(train["match_date"].max()),
            "validation_min_date": str(validation["match_date"].min()),
            "validation_max_date": str(validation["match_date"].max()),
            "test_min_date": str(test["match_date"].min()),
        },
        "models": model_metrics
        | {
            "average_fusion": classification_metrics(y_test, average_probs),
            "logistic_calibrated_fusion": classification_metrics(y_test, fused_probs),
        },
        "calibrator": {
            "intercept": calibrator.named_steps["model"].intercept_.tolist(),
            "coefficients": calibrator.named_steps["model"].coef_.tolist(),
            "inputs": input_names,
        },
    }


def fit_probability_model(train: pd.DataFrame, features: list[str]) -> Pipeline:
    model_features = _model_features(train, features)
    pipeline = Pipeline(
        [
            ("prep", _preprocessor(_categorical(train))),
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
    pipeline.fit(train[model_features], train["winner_is_a"].astype(int))
    pipeline._tenngamba_features = model_features  # type: ignore[attr-defined]
    return pipeline


def predict_probabilities(model: Pipeline, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    model_features = getattr(model, "_tenngamba_features", _model_features(frame, features))
    return model.predict_proba(frame[model_features])[:, 1]


def classification_metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def event_embedding_feature_names(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column.startswith("event_diff_emb_")
        or column in {"event_a_count", "event_b_count"}
    ]


def qwen_prediction_signal(frame: pd.DataFrame) -> np.ndarray | None:
    if "qwen_winner_probability" in frame.columns:
        signal = pd.to_numeric(frame["qwen_winner_probability"], errors="coerce")
        if _qwen_probability_coverage(frame) >= MIN_QWEN_PROBABILITY_COVERAGE:
            return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)
    if "qwen_pred_winner_is_a" not in frame.columns:
        return None
    signal = pd.to_numeric(frame["qwen_pred_winner_is_a"], errors="coerce")
    if signal.notna().sum() == 0:
        return None
    return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)


def qwen_prediction_signals(
    validation: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    if _qwen_probability_ready(validation) and _qwen_probability_ready(test):
        return (
            _qwen_probability_signal(validation),
            _qwen_probability_signal(test),
            "probability",
        )
    validation_signal = _qwen_hard_label_signal(validation)
    test_signal = _qwen_hard_label_signal(test)
    if validation_signal is None or test_signal is None:
        return None, None, None
    return validation_signal, test_signal, "hard_label"


def qwen_prediction_available(
    frame: pd.DataFrame, source: str | None = None
) -> pd.Series:
    if source == "probability":
        if "qwen_winner_probability" not in frame.columns:
            return pd.Series(False, index=frame.index)
        return pd.to_numeric(frame["qwen_winner_probability"], errors="coerce").notna()
    if source == "hard_label":
        if "qwen_pred_winner_is_a" not in frame.columns:
            return pd.Series(False, index=frame.index)
        return pd.to_numeric(frame["qwen_pred_winner_is_a"], errors="coerce").notna()
    if "qwen_winner_probability" in frame.columns:
        if _qwen_probability_coverage(frame) >= MIN_QWEN_PROBABILITY_COVERAGE:
            probability = pd.to_numeric(frame["qwen_winner_probability"], errors="coerce")
            return probability.notna()
    if "qwen_pred_winner_is_a" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame["qwen_pred_winner_is_a"], errors="coerce").notna()


def _qwen_probability_ready(frame: pd.DataFrame) -> bool:
    if "qwen_winner_probability" not in frame.columns:
        return False
    return _qwen_probability_coverage(frame) >= MIN_QWEN_PROBABILITY_COVERAGE


def _qwen_probability_coverage(frame: pd.DataFrame) -> float:
    probability = pd.to_numeric(frame["qwen_winner_probability"], errors="coerce")
    if "qwen_pred_winner_is_a" not in frame.columns:
        return _coverage(probability)
    qwen_available = pd.to_numeric(frame["qwen_pred_winner_is_a"], errors="coerce").notna()
    if qwen_available.sum() == 0:
        return 0.0
    return float(probability[qwen_available].notna().mean())


def _qwen_probability_signal(frame: pd.DataFrame) -> np.ndarray:
    signal = pd.to_numeric(frame["qwen_winner_probability"], errors="coerce")
    return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)


def _qwen_hard_label_signal(frame: pd.DataFrame) -> np.ndarray | None:
    if "qwen_pred_winner_is_a" not in frame.columns:
        return None
    signal = pd.to_numeric(frame["qwen_pred_winner_is_a"], errors="coerce")
    if signal.notna().sum() == 0:
        return None
    return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)


def text_history_prediction_features(predictions: pd.DataFrame) -> pd.DataFrame:
    columns = ["match_id"] + [
        column for column in TEXT_HISTORY_MERGE_COLUMNS if column in predictions.columns
    ]
    text_history = predictions[columns].copy()
    return text_history.rename(columns=TEXT_HISTORY_MERGE_COLUMNS)


def text_history_prediction_signal(frame: pd.DataFrame) -> np.ndarray | None:
    if "text_history_winner_probability" not in frame.columns:
        return None
    signal = pd.to_numeric(frame["text_history_winner_probability"], errors="coerce")
    if signal.notna().sum() == 0:
        return None
    return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)


def text_history_prediction_available(frame: pd.DataFrame) -> pd.Series:
    if "text_history_winner_probability" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame["text_history_winner_probability"], errors="coerce").notna()


def snapshot_prediction_features(predictions: pd.DataFrame) -> pd.DataFrame:
    columns = ["match_id"] + [
        column for column in SNAPSHOT_MERGE_COLUMNS if column in predictions.columns
    ]
    snapshot = predictions[columns].copy()
    return snapshot.rename(columns=SNAPSHOT_MERGE_COLUMNS)


def snapshot_prediction_signal(frame: pd.DataFrame) -> np.ndarray | None:
    if "snapshot_winner_probability" not in frame.columns:
        return None
    signal = pd.to_numeric(frame["snapshot_winner_probability"], errors="coerce")
    if signal.notna().sum() == 0:
        return None
    return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)


def snapshot_calibrated_prediction_signal(frame: pd.DataFrame) -> np.ndarray | None:
    if "snapshot_calibrated_winner_probability" not in frame.columns:
        return None
    signal = pd.to_numeric(
        frame["snapshot_calibrated_winner_probability"], errors="coerce"
    )
    if signal.notna().sum() == 0:
        return None
    return signal.fillna(0.5).clip(0, 1).to_numpy(dtype=float)


def snapshot_prediction_available(frame: pd.DataFrame) -> pd.Series:
    if "snapshot_winner_probability" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame["snapshot_winner_probability"], errors="coerce").notna()


def calibrate_text_history_signal(
    validation_signal: np.ndarray,
    validation_labels: pd.Series,
    test_signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    calibrator = LogisticRegression(random_state=42)
    validation_logits = _probability_logits(validation_signal).reshape(-1, 1)
    test_logits = _probability_logits(test_signal).reshape(-1, 1)
    calibrator.fit(validation_logits, validation_labels)
    return (
        calibrator.predict_proba(validation_logits)[:, 1],
        calibrator.predict_proba(test_logits)[:, 1],
    )


def _probability_logits(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities.astype(float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def text_history_auxiliary_signals(
    validation: pd.DataFrame, test: pd.DataFrame
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    validation_parts = []
    test_parts = []
    names = []
    for column in TEXT_HISTORY_PROBABILITY_INPUTS[1:]:
        if column in validation.columns and column in test.columns:
            validation_parts.append(_numeric_signal(validation[column], fill_value=0.5))
            test_parts.append(_numeric_signal(test[column], fill_value=0.5))
            names.append(column)
    for column in TEXT_HISTORY_DIAGNOSTIC_INPUTS:
        if column in validation.columns and column in test.columns:
            validation_parts.append(_numeric_signal(validation[column], fill_value=0.0))
            test_parts.append(_numeric_signal(test[column], fill_value=0.0))
            names.append(column)
    return validation_parts, test_parts, names


def text_history_embedding_features(embeddings: pd.DataFrame) -> pd.DataFrame:
    embedding_columns = sorted(
        [column for column in embeddings.columns if column.startswith("emb_")],
        key=lambda column: int(column.split("_", 1)[1]),
    )
    if not embedding_columns:
        return pd.DataFrame({"match_id": embeddings["match_id"].drop_duplicates()})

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
    side_a = side_a.loc[match_ids, embedding_columns].astype(float)
    side_b = side_b.loc[match_ids, embedding_columns].astype(float)
    a_values = side_a.to_numpy(dtype=float)
    b_values = side_b.to_numpy(dtype=float)
    diff = a_values - b_values
    product = a_values * b_values
    a_norm = np.linalg.norm(a_values, axis=1)
    b_norm = np.linalg.norm(b_values, axis=1)
    dot = np.sum(product, axis=1)
    cosine = dot / np.clip(a_norm * b_norm, 1e-12, None)
    rows = {
        "match_id": match_ids.to_numpy(),
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}cosine": cosine,
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}dot": dot,
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}l2": np.linalg.norm(diff, axis=1),
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}l1": np.abs(diff).sum(axis=1),
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}a_norm": a_norm,
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}b_norm": b_norm,
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}diff_mean": diff.mean(axis=1),
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}abs_diff_mean": np.abs(diff).mean(axis=1),
        f"{TEXT_HISTORY_EMBEDDING_PREFIX}product_mean": product.mean(axis=1),
    }
    return pd.DataFrame(rows)


def text_history_embedding_signals(
    validation: pd.DataFrame, test: pd.DataFrame
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    names = [
        column
        for column in validation.columns
        if column.startswith(TEXT_HISTORY_EMBEDDING_PREFIX) and column in test.columns
    ]
    return (
        [_numeric_signal(validation[column], fill_value=0.0, clip=False) for column in names],
        [_numeric_signal(test[column], fill_value=0.0, clip=False) for column in names],
        names,
    )


def _numeric_signal(signal: pd.Series, fill_value: float, clip: bool = True) -> np.ndarray:
    numeric = pd.to_numeric(signal, errors="coerce").fillna(fill_value)
    if clip:
        numeric = numeric.clip(0, 1)
    return numeric.to_numpy(dtype=float)


def _coverage(signal: pd.Series) -> float:
    return float(signal.notna().mean()) if len(signal) else 0.0


def _model_features(frame: pd.DataFrame, features: list[str]) -> list[str]:
    return [feature for feature in features if feature in frame.columns] + _categorical(frame)


def _categorical(frame: pd.DataFrame) -> list[str]:
    return [feature for feature in CATEGORICAL_FEATURES if feature in frame.columns]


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse and calibrate corrected-path baselines.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    parser.add_argument(
        "--event-features",
        type=Path,
        default=Path("data/research/corrected_path/event_match_embedding_features.parquet"),
    )
    parser.add_argument(
        "--qwen-features",
        type=Path,
        default=Path("data/research/corrected_path/qwen_prediction_features.parquet"),
    )
    parser.add_argument(
        "--text-history-predictions",
        type=Path,
        default=Path("data/research/corrected_path/text_history_cross_encoder_predictions.parquet"),
    )
    parser.add_argument(
        "--text-history-embeddings",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--snapshot-predictions",
        type=Path,
        default=None,
    )
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results = run_fusion(
        args.features,
        args.output_dir,
        args.event_features,
        args.qwen_features,
        args.text_history_predictions,
        args.text_history_embeddings,
        args.snapshot_predictions,
        args.validation_year,
        args.test_year,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
