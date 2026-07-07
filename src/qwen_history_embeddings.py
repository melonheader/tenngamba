from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.event_embedding_features import attach_player_names
from src.research_baselines import POINT_AGGREGATE_FEATURES, STRUCTURED_FEATURES
from src.research_fusion import (
    event_embedding_feature_names,
    fit_probability_model,
    predict_probabilities,
    qwen_prediction_signals,
    text_history_prediction_features,
    text_history_prediction_signal,
)
from src.text_history_embedding_matchup import (
    build_embedding_matchup_features,
    calibrate_probabilities,
    classification_metrics,
    embedding_classifier,
    embedding_matchup_feature_columns,
    embedding_points_regressor,
)


DEFAULT_QWEN_HISTORY_MODEL = "Qwen/Qwen3-0.6B"


class HistoryEmbedder(Protocol):
    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, list[int]]:
        ...


class FrozenQwenHistoryEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_QWEN_HISTORY_MODEL,
        max_text_tokens: int = 2048,
        device: str | None = None,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        except ImportError as exc:
            raise RuntimeError(
                "Qwen history embeddings require optional package extra `qwen`."
            ) from exc

        self.torch = torch
        self.max_text_tokens = max_text_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            generation_config=GenerationConfig(),
        ).to(self.device)
        self.model.eval()

    def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, list[int]]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_text_tokens,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.no_grad():
            output = self.model(**encoded, output_hidden_states=True, return_dict=True)
        hidden = output.hidden_states[-1]
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        token_counts = encoded["attention_mask"].sum(dim=1).cpu().numpy().astype(int).tolist()
        return pooled.float().cpu().numpy(), token_counts


def run_qwen_history_embedding_matchup(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    output_dir: Path,
    model_name: str = DEFAULT_QWEN_HISTORY_MODEL,
    max_history_points: int = 256,
    min_history_points: int = 1,
    max_text_tokens: int = 2048,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    batch_size: int = 8,
    max_examples: int | None = None,
    qwen_features_path: Path | None = Path(
        "data/research/corrected_path/qwen_prediction_features.parquet"
    ),
    event_features_path: Path | None = Path(
        "data/research/corrected_path/event_match_embedding_features.parquet"
    ),
    text_history_predictions_path: Path | None = Path(
        "data/research/corrected_path/text_history_cold_start_prior/text_history_cross_encoder_predictions.parquet"
    ),
    embedder: HistoryEmbedder | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    match_features = pd.read_parquet(match_features_path)
    embedding_path = output_dir / "qwen_history_player_embeddings.parquet"
    if embedding_path.exists():
        embeddings = pd.read_parquet(embedding_path)
    else:
        events = pd.read_parquet(event_data_path)
        matches = pd.read_parquet(matches_path)
        history_rows = build_qwen_history_texts(
            events,
            matches,
            match_features,
            max_history_points,
            min_history_points,
            start_year,
            validation_year,
            test_year,
            max_examples,
        )
        embedder = embedder or FrozenQwenHistoryEmbedder(model_name, max_text_tokens)
        embeddings = embed_history_rows(history_rows, embedder, batch_size)
        embeddings.to_parquet(embedding_path, index=False)

    feature_path = output_dir / "qwen_history_matchup_features.parquet"
    if feature_path.exists():
        features = pd.read_parquet(feature_path)
    else:
        features = build_qwen_history_matchup_features(embeddings, match_features)
        features.to_parquet(feature_path, index=False)

    results, predictions = evaluate_qwen_history_matchup(
        features,
        match_features,
        validation_year,
        test_year,
        qwen_features_path,
        event_features_path,
        text_history_predictions_path,
    )
    predictions_path = output_dir / "qwen_history_matchup_predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)
    results |= {
        "embedding_path": str(embedding_path),
        "feature_path": str(feature_path),
        "predictions_path": str(predictions_path),
        "model_name": model_name,
        "max_history_points": int(max_history_points),
        "max_text_tokens": int(max_text_tokens),
    }
    result_path = output_dir / "qwen_history_matchup_results.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def build_qwen_history_texts(
    events: pd.DataFrame,
    matches: pd.DataFrame,
    match_features: pd.DataFrame,
    max_history_points: int = 256,
    min_history_points: int = 1,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    max_examples: int | None = None,
) -> pd.DataFrame:
    events = events.copy()
    events["match_date"] = pd.to_datetime(events["match_date"])
    events = attach_player_names(events, matches)
    events_by_match = {
        match_id: frame for match_id, frame in events.groupby("match_id", sort=False)
    }
    frame = match_features.dropna(subset=["winner_is_a", "target_total_points", "match_date"])
    frame = frame.copy()
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    if start_year is not None:
        frame = frame[frame["year"] >= start_year]
    frame = frame.sort_values(["match_date", "match_id"]).reset_index(drop=True)

    histories: defaultdict[str, deque[str]] = defaultdict(lambda: deque(maxlen=max_history_points))
    history_counts: defaultdict[str, int] = defaultdict(int)
    rows = []
    for _, match in frame.iterrows():
        match_id = match["match_id"]
        player_names = {"a": str(match["player_a_name"]), "b": str(match["player_b_name"])}
        side_rows = []
        for side, player_name in player_names.items():
            history = list(histories[player_name])
            if len(history) < min_history_points:
                continue
            side_rows.append(
                {
                    "match_id": match_id,
                    "match_date": match["match_date"],
                    "year": int(match["year"]),
                    "split": split_name(int(match["year"]), validation_year, test_year),
                    "player_side": side,
                    "player_name": player_name,
                    "surface": match.get("surface"),
                    "winner_is_a": int(match["winner_is_a"]),
                    "target_total_points": float(match["target_total_points"]),
                    "history_points": int(history_counts[player_name]),
                    "history_text": "\n".join(history[-max_history_points:]),
                }
            )
        if len(side_rows) == 2:
            rows.extend(side_rows)
        for _, event in events_by_match.get(match_id, pd.DataFrame()).iterrows():
            append_point_history(histories, history_counts, event)
    result = pd.DataFrame(rows)
    if max_examples is not None and result["match_id"].nunique() > max_examples:
        match_ids = result.drop_duplicates("match_id")["match_id"].tolist()
        positions = np.linspace(0, len(match_ids) - 1, max_examples, dtype=int)
        keep = {match_ids[position] for position in positions}
        result = result[result["match_id"].isin(keep)].reset_index(drop=True)
    return result


def append_point_history(
    histories: dict[str, deque[str]],
    history_counts: dict[str, int],
    event: pd.Series,
) -> None:
    text = str(event.get("decoded_point_text") or "").strip()
    if not text:
        return
    for player_column, role in (("server_name", "served"), ("returner_name", "returned")):
        player_name = str(event.get(player_column) or "")
        if not player_name or player_name == "nan":
            continue
        histories[player_name].append(render_history_line(event, role, text))
        history_counts[player_name] += 1


def render_history_line(event: pd.Series, role: str, text: str | None = None) -> str:
    date = pd.Timestamp(event["match_date"])
    surface = str(event.get("surface") or "unknown").strip().lower()
    point_text = str(text if text is not None else event.get("decoded_point_text") or "").strip()
    return f"{date.year} {surface} {role}: {point_text}"


def embed_history_rows(
    history_rows: pd.DataFrame,
    embedder: HistoryEmbedder,
    batch_size: int = 8,
) -> pd.DataFrame:
    if history_rows.empty:
        return history_rows.drop(columns=["history_text"], errors="ignore")
    metadata = history_rows.drop(columns=["history_text"]).reset_index(drop=True)
    texts = history_rows["history_text"].astype(str).tolist()
    vectors = []
    token_counts = []
    for start in range(0, len(texts), batch_size):
        batch_vectors, batch_counts = embedder.embed_texts(texts[start : start + batch_size])
        vectors.append(np.asarray(batch_vectors, dtype=float))
        token_counts.extend(int(count) for count in batch_counts)
    matrix = np.vstack(vectors)
    embedding_frame = pd.DataFrame(
        {f"emb_{idx}": matrix[:, idx] for idx in range(matrix.shape[1])}
    )
    metadata["text_tokens"] = token_counts
    return pd.concat([metadata, embedding_frame], axis=1)


def build_qwen_history_matchup_features(
    embeddings: pd.DataFrame, match_features: pd.DataFrame
) -> pd.DataFrame:
    features = build_embedding_matchup_features(embeddings)
    metadata_columns = [
        column
        for column in ("match_id", "pre_diff_elo", "pre_a_elo", "pre_b_elo")
        if column in match_features.columns
    ]
    return features.merge(
        match_features[metadata_columns].drop_duplicates("match_id"),
        on="match_id",
        how="left",
    )


def evaluate_qwen_history_matchup(
    features: pd.DataFrame,
    match_features: pd.DataFrame,
    validation_year: int = 2018,
    test_year: int = 2020,
    qwen_features_path: Path | None = None,
    event_features_path: Path | None = None,
    text_history_predictions_path: Path | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    frame = features.dropna(subset=["winner_is_a", "target_total_points", "match_date"]).copy()
    train = frame[frame["year"] < validation_year]
    validation = frame[(frame["year"] >= validation_year) & (frame["year"] < test_year)]
    test = frame[frame["year"] >= test_year].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced empty train/validation/test rows")
    feature_columns = embedding_matchup_feature_columns(train)
    classifier = embedding_classifier(train, feature_columns)
    val_probability = classifier.predict_proba(validation[feature_columns])[:, 1]
    test_raw_probability = classifier.predict_proba(test[feature_columns])[:, 1]
    _, test_probability = calibrate_probabilities(
        val_probability, validation["winner_is_a"].astype(int), test_raw_probability
    )
    regressor = embedding_points_regressor(train, feature_columns)
    test_points = regressor.predict(test[feature_columns])

    predictions = test[
        ["match_id", "match_date", "year", "winner_is_a", "target_total_points", "pre_diff_elo"]
    ].copy()
    predictions["qwen_history_raw_probability"] = test_raw_probability
    predictions["qwen_history_probability"] = test_probability
    predictions["qwen_history_total_points"] = test_points
    predictions = add_structured_probability(
        predictions, match_features, validation_year, test_year
    )
    predictions = add_fusion_probability(
        predictions,
        match_features,
        validation_year,
        test_year,
        qwen_features_path,
        event_features_path,
        text_history_predictions_path,
    )
    predictions = add_optional_comparison_probabilities(
        predictions, qwen_features_path, text_history_predictions_path
    )
    return (
        {
            "split": {
                "validation_year": int(validation_year),
                "test_year": int(test_year),
                "train_rows": int(len(train)),
                "validation_rows": int(len(validation)),
                "test_rows": int(len(test)),
            },
            "feature_count": int(len(feature_columns)),
            "models": {
                "qwen_history_raw": classification_metrics(
                    test["winner_is_a"].astype(int), test_raw_probability
                ),
                "qwen_history_platt_calibrated": classification_metrics(
                    test["winner_is_a"].astype(int), test_probability
                ),
            },
            "total_points": {
                "mae": float(np.mean(np.abs(test["target_total_points"] - test_points))),
            },
            "odds_slices": odds_slice_report(predictions),
        },
        predictions,
    )


def add_structured_probability(
    predictions: pd.DataFrame,
    match_features: pd.DataFrame,
    validation_year: int,
    test_year: int,
) -> pd.DataFrame:
    frame = match_features.dropna(subset=["winner_is_a", "match_date"]).copy()
    train = frame[frame["year"] < validation_year]
    test = frame[frame["year"] >= test_year].copy()
    model = fit_probability_model(train, STRUCTURED_FEATURES)
    test["structured_probability"] = predict_probabilities(model, test, STRUCTURED_FEATURES)
    return predictions.merge(
        test[["match_id", "structured_probability"]], on="match_id", how="left"
    )


def add_fusion_probability(
    predictions: pd.DataFrame,
    match_features: pd.DataFrame,
    validation_year: int,
    test_year: int,
    qwen_features_path: Path | None,
    event_features_path: Path | None,
    text_history_predictions_path: Path | None,
) -> pd.DataFrame:
    features = match_features.copy()
    if event_features_path is not None and event_features_path.exists():
        features = features.merge(pd.read_parquet(event_features_path), on="match_id", how="left")
    if qwen_features_path is not None and qwen_features_path.exists():
        features = features.merge(pd.read_parquet(qwen_features_path), on="match_id", how="left")
    if text_history_predictions_path is not None and text_history_predictions_path.exists():
        text_history = text_history_prediction_features(
            pd.read_parquet(text_history_predictions_path)
        )
        features = features.merge(text_history, on="match_id", how="left")

    frame = features.dropna(subset=["winner_is_a", "match_date"]).copy()
    train = frame[frame["year"] < validation_year]
    validation = frame[(frame["year"] >= validation_year) & (frame["year"] < test_year)]
    test = frame[frame["year"] >= test_year].copy()
    if train.empty or validation.empty or test.empty:
        return predictions

    structured = fit_probability_model(train, STRUCTURED_FEATURES)
    points = fit_probability_model(train, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES)
    val_parts = [
        predict_probabilities(structured, validation, STRUCTURED_FEATURES),
        predict_probabilities(
            points, validation, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
        ),
    ]
    test_parts = [
        predict_probabilities(structured, test, STRUCTURED_FEATURES),
        predict_probabilities(points, test, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES),
    ]

    event_features = event_embedding_feature_names(train)
    if event_features:
        events = fit_probability_model(
            train, STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features
        )
        val_parts.append(
            predict_probabilities(
                events,
                validation,
                STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features,
            )
        )
        test_parts.append(
            predict_probabilities(
                events,
                test,
                STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES + event_features,
            )
        )

    qwen_validation, qwen_test, _ = qwen_prediction_signals(validation, test)
    if qwen_validation is not None and qwen_test is not None:
        val_parts.append(qwen_validation)
        test_parts.append(qwen_test)

    text_history_validation = text_history_prediction_signal(validation)
    text_history_test = text_history_prediction_signal(test)
    if text_history_validation is not None and text_history_test is not None:
        val_parts.append(text_history_validation)
        test_parts.append(text_history_test)

    calibrator = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    calibrator.fit(np.column_stack(val_parts), validation["winner_is_a"].astype(int))
    test["fusion_probability"] = calibrator.predict_proba(np.column_stack(test_parts))[:, 1]
    return predictions.merge(test[["match_id", "fusion_probability"]], on="match_id", how="left")


def add_optional_comparison_probabilities(
    predictions: pd.DataFrame,
    qwen_features_path: Path | None,
    text_history_predictions_path: Path | None,
) -> pd.DataFrame:
    frame = predictions
    if qwen_features_path is not None and qwen_features_path.exists():
        qwen = pd.read_parquet(qwen_features_path)
        if "qwen_pred_winner_is_a" in qwen.columns:
            frame = frame.merge(
                qwen[["match_id", "qwen_pred_winner_is_a"]].rename(
                    columns={"qwen_pred_winner_is_a": "qwen_hard_probability"}
                ),
                on="match_id",
                how="left",
            )
    if text_history_predictions_path is not None and text_history_predictions_path.exists():
        text_history = pd.read_parquet(text_history_predictions_path)
        if "winner_probability" in text_history.columns:
            frame = frame.merge(
                text_history[["match_id", "winner_probability"]].rename(
                    columns={"winner_probability": "scratch_text_history_probability"}
                ),
                on="match_id",
                how="left",
            )
    return frame


def odds_slice_report(predictions: pd.DataFrame) -> dict[str, object]:
    frame = predictions.dropna(subset=["pre_diff_elo"]).copy()
    frame["elo_prob_a"] = 1.0 / (1.0 + 10.0 ** (-frame["pre_diff_elo"].astype(float) / 400.0))
    frame["elo_favorite_is_a"] = frame["elo_prob_a"] >= 0.5
    frame["elo_favorite_prob"] = np.where(
        frame["elo_favorite_is_a"], frame["elo_prob_a"], 1.0 - frame["elo_prob_a"]
    )
    frame["elo_favorite_won"] = frame["elo_favorite_is_a"] == frame["winner_is_a"].astype(bool)
    probability_columns = [
        column
        for column in (
            "structured_probability",
            "qwen_history_probability",
            "qwen_history_raw_probability",
            "qwen_hard_probability",
            "scratch_text_history_probability",
            "fusion_probability",
        )
        if column in frame.columns
    ]
    slices = {
        "all_test": frame,
        "favorite_2_to_1": frame[frame["elo_favorite_prob"] >= 2 / 3],
        "favorite_2_to_1_upsets": frame[
            (frame["elo_favorite_prob"] >= 2 / 3) & ~frame["elo_favorite_won"]
        ],
        "favorite_3_to_1_upsets": frame[
            (frame["elo_favorite_prob"] >= 0.75) & ~frame["elo_favorite_won"]
        ],
    }
    return {
        name: {
            "rows": int(len(group)),
            "upset_rate": float((~group["elo_favorite_won"]).mean()) if len(group) else None,
            "models": {
                column: odds_slice_metrics(group, column) for column in probability_columns
            },
        }
        for name, group in slices.items()
    }


def odds_slice_metrics(group: pd.DataFrame, probability_column: str) -> dict[str, float]:
    scored = group.dropna(subset=[probability_column])
    if scored.empty:
        return {"rows": 0.0}
    probabilities = np.clip(scored[probability_column].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    labels = scored["winner_is_a"].astype(int).to_numpy()
    predictions = (probabilities >= 0.5).astype(int)
    result = {
        "rows": float(len(scored)),
        "hard_accuracy": float((predictions == labels).mean()),
        "mean_probability_on_actual_winner": float(
            np.where(labels == 1, probabilities, 1.0 - probabilities).mean()
        ),
        "brier": float(brier_score_loss(labels, probabilities)),
    }
    if (
        probability_column != "structured_probability"
        and "structured_probability" in scored.columns
    ):
        structured_predictions = (
            scored["structured_probability"].to_numpy(dtype=float) >= 0.5
        ).astype(int)
        result["rescues_vs_structured"] = float(
            ((structured_predictions != labels) & (predictions == labels)).sum()
        )
    return result


def split_name(year: int, validation_year: int, test_year: int) -> str:
    if year < validation_year:
        return "train"
    if year < test_year:
        return "validation"
    return "test"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matchup probe from frozen Qwen history embeddings.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--event-data",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder_points.parquet"),
    )
    parser.add_argument(
        "--matches", type=Path, default=Path("data/datasets/tis_dataset/matches.parquet")
    )
    parser.add_argument(
        "--match-features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path/qwen_history_embeddings"),
    )
    parser.add_argument("--model", default=DEFAULT_QWEN_HISTORY_MODEL)
    parser.add_argument("--max-history-points", type=int, default=256)
    parser.add_argument("--min-history-points", type=int, default=1)
    parser.add_argument("--max-text-tokens", type=int, default=2048)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results = run_qwen_history_embedding_matchup(
        args.event_data,
        args.matches,
        args.match_features,
        args.output_dir,
        args.model,
        args.max_history_points,
        args.min_history_points,
        args.max_text_tokens,
        None if args.start_year <= 0 else args.start_year,
        args.validation_year,
        args.test_year,
        args.batch_size,
        None if args.max_examples <= 0 else args.max_examples,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
