from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.text_history_cross_encoder import DEFAULT_STAR_PLAYER_NAMES


def run_star_excluded_potential_probe(
    embeddings_path: Path,
    output_dir: Path,
    folds: int = 5,
    early_history_points: int = 500,
    feature_set: str = "embedding_plus_context",
    star_player_names: set[str] | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings = pd.read_parquet(embeddings_path)
    results, scores = evaluate_star_excluded_potential_probe(
        embeddings,
        star_player_names=star_player_names,
        folds=folds,
        early_history_points=early_history_points,
        feature_set=feature_set,
    )
    score_path = output_dir / "text_history_star_excluded_potential_probe_scores.parquet"
    result_path = output_dir / "text_history_star_excluded_potential_probe_results.json"
    scores.to_parquet(score_path, index=False)
    results["embedding_path"] = str(embeddings_path)
    results["score_path"] = str(score_path)
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def run_star_excluded_potential_model(
    star_excluded_results_path: Path,
    output_dir: Path,
    early_history_points: int = 500,
    feature_set: str = "embedding_only",
    star_player_names: set[str] | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_manifest = json.loads(star_excluded_results_path.read_text())
    fold_results = []
    score_frames = []
    for fold in fold_manifest["fold_results"]:
        embeddings = pd.read_parquet(fold["embedding_path"])
        results, scores = evaluate_fixed_star_excluded_potential_fold(
            embeddings,
            set(fold["heldout_star_player_names"]),
            set(fold["eval_control_player_names"]),
            star_player_names=star_player_names,
            early_history_points=early_history_points,
            feature_set=feature_set,
        )
        results["fold"] = int(fold["fold"])
        results["encoder_model_path"] = fold["model_path"]
        fold_results.append(results)
        if not scores.empty:
            scores = scores.copy()
            scores["fold"] = int(fold["fold"])
            scores["encoder_model_path"] = fold["model_path"]
            score_frames.append(scores)
    if not score_frames:
        raise ValueError("No star-excluded potential model folds produced scores")
    scores = pd.concat(score_frames, ignore_index=True).sort_values(
        ["fold", "match_date", "match_id", "player_side"]
    )
    scores["potential_percentile"] = scores["potential_probability"].rank(pct=True)
    latest_scores = _latest_player_rows(scores).sort_values(
        "potential_probability", ascending=False
    )
    latest_scores["latest_potential_percentile"] = latest_scores[
        "potential_probability"
    ].rank(pct=True)
    score_path = output_dir / "text_history_player_potential_scores.parquet"
    latest_score_path = output_dir / "text_history_latest_player_potential_scores.parquet"
    scores.to_parquet(score_path, index=False)
    latest_scores.to_parquet(latest_score_path, index=False)
    inspection = write_potential_inspection_report(
        score_path,
        latest_score_path,
        output_dir,
        early_history_points=early_history_points,
    )
    results = {
        "name": "text_history_star_excluded_potential_model",
        "star_excluded_results_path": str(star_excluded_results_path),
        "feature_set": feature_set,
        "folds": int(len(fold_results)),
        "early_history_points": int(early_history_points),
        "score_path": str(score_path),
        "latest_score_path": str(latest_score_path),
        "inspection_path": inspection["inspection_path"],
        "inspection_markdown_path": inspection["inspection_markdown_path"],
        "player_report_path": inspection["player_report_path"],
        "player_report_markdown_path": inspection["player_report_markdown_path"],
        "overall": {
            "all_rows": _potential_metrics(scores),
            "latest_player_rows": _potential_metrics(latest_scores),
            "early_history_rows": _potential_metrics(
                scores[scores["history_points"] <= early_history_points]
            ),
        },
        "macro_average": _macro_fold_metrics(fold_results),
        "top_latest_players": _potential_top_rows(latest_scores, 20),
        "fold_results": fold_results,
        "description": (
            "Out-of-fold player potential scores from separate logistic heads "
            "trained on star-excluded text-history encoder embeddings. Raw "
            "probabilities are best treated as ranking scores; percentile columns "
            "are included for a stable potential metric."
        ),
    }
    result_path = output_dir / "text_history_potential_model_results.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def write_potential_inspection_report(
    score_path: Path,
    latest_score_path: Path,
    output_dir: Path,
    early_history_points: int = 500,
    top_n: int = 20,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.read_parquet(score_path)
    latest_scores = pd.read_parquet(latest_score_path)
    if "potential_percentile" not in scores:
        scores = scores.copy()
        scores["potential_percentile"] = scores["potential_probability"].rank(pct=True)
    if "latest_potential_percentile" not in latest_scores:
        latest_scores = latest_scores.copy()
        latest_scores["latest_potential_percentile"] = latest_scores[
            "potential_probability"
        ].rank(pct=True)
    early_scores = scores[scores["history_points"] <= early_history_points]
    report = {
        "score_path": str(score_path),
        "latest_score_path": str(latest_score_path),
        "early_history_points": int(early_history_points),
        "all_score_deciles": _potential_decile_table(scores, "potential_percentile"),
        "early_history_deciles": _potential_decile_table(
            early_scores, "potential_percentile"
        ),
        "latest_player_deciles": _potential_decile_table(
            latest_scores, "latest_potential_percentile"
        ),
        "calibration": {
            "all_rows": _potential_calibration_summary(scores),
            "early_history_rows": _potential_calibration_summary(early_scores),
            "latest_player_rows": _potential_calibration_summary(latest_scores),
        },
        "top_latest_players": _potential_report_rows(
            latest_scores.nlargest(top_n, "latest_potential_percentile"), top_n
        ),
        "top_latest_false_positives": _potential_report_rows(
            latest_scores[latest_scores["future_star_label"] == 0].nlargest(
                top_n, "latest_potential_percentile"
            ),
            top_n,
        ),
        "lowest_latest_false_negatives": _potential_report_rows(
            latest_scores[latest_scores["future_star_label"] == 1].nsmallest(
                top_n, "latest_potential_percentile"
            ),
            top_n,
        ),
        "description": (
            "Inspection-only readout for the star-excluded potential score. "
            "Use percentiles as the stable ranking metric; raw probabilities "
            "are not calibrated."
        ),
    }
    inspection_path = output_dir / "text_history_potential_inspection.json"
    markdown_path = output_dir / "text_history_potential_inspection.md"
    player_report_path = output_dir / "text_history_player_potential_report.csv"
    player_markdown_path = output_dir / "text_history_player_potential_report.md"
    report["inspection_path"] = str(inspection_path)
    report["inspection_markdown_path"] = str(markdown_path)
    report["player_report_path"] = str(player_report_path)
    report["player_report_markdown_path"] = str(player_markdown_path)
    inspection_path.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path.write_text(_potential_inspection_markdown(report) + "\n")
    player_report = _latest_player_potential_report(latest_scores)
    player_report.to_csv(player_report_path, index=False)
    player_markdown_path.write_text(_player_potential_markdown(player_report) + "\n")
    return report


def evaluate_star_excluded_potential_probe(
    embeddings: pd.DataFrame,
    star_player_names: set[str] | None = None,
    folds: int = 5,
    early_history_points: int = 500,
    feature_set: str = "embedding_plus_context",
) -> tuple[dict[str, object], pd.DataFrame]:
    star_names = star_player_names or DEFAULT_STAR_PLAYER_NAMES
    frame = _prepare_potential_frame(embeddings, star_names)
    embedding_columns = [column for column in frame.columns if column.startswith("emb_")]
    if not embedding_columns:
        return (
            {
                "rows": int(len(embeddings)),
                "star_player_names": sorted(star_names),
                "reason": "No embedding columns were available.",
            },
            pd.DataFrame(),
        )
    available_stars = sorted(set(frame["player_name"]) & star_names)
    control_players = sorted(set(frame["player_name"]) - star_names)
    fold_count = min(folds, len(available_stars), len(control_players))
    if fold_count < 2:
        return (
            {
                "rows": int(len(frame)),
                "star_player_names": sorted(star_names),
                "available_star_player_names": available_stars,
                "available_control_players": len(control_players),
                "reason": (
                    "At least two available stars and two available control players "
                    "are required for star-excluded folds."
                ),
            },
            pd.DataFrame(),
        )
    feature_columns = _potential_feature_columns(frame, feature_set)
    fold_results = []
    score_frames = []
    for fold_idx in range(fold_count):
        heldout_stars = {
            player
            for idx, player in enumerate(available_stars)
            if idx % fold_count == fold_idx
        }
        eval_controls = {
            player
            for idx, player in enumerate(control_players)
            if idx % fold_count == fold_idx
        }
        reference_stars = set(available_stars) - heldout_stars
        train_controls = set(control_players) - eval_controls
        train = frame[
            frame["player_name"].isin(reference_stars)
            | frame["player_name"].isin(train_controls)
        ].copy()
        evaluation = frame[
            frame["player_name"].isin(heldout_stars)
            | frame["player_name"].isin(eval_controls)
        ].copy()
        if train["future_star_label"].nunique() < 2 or evaluation[
            "future_star_label"
        ].nunique() < 2:
            continue
        model = _potential_probe_model(frame, feature_columns)
        model.fit(train[feature_columns], train["future_star_label"].astype(int))
        evaluation["potential_probability"] = model.predict_proba(
            evaluation[feature_columns]
        )[:, 1]
        evaluation["fold"] = fold_idx
        score_frames.append(evaluation)
        latest_rows = _latest_player_rows(evaluation)
        early_rows = evaluation[evaluation["history_points"] <= early_history_points]
        fold_results.append(
            {
                "fold": fold_idx,
                "heldout_star_player_names": sorted(heldout_stars),
                "reference_star_player_names": sorted(reference_stars),
                "eval_control_player_count": len(eval_controls),
                "train_rows": int(len(train)),
                "evaluation_rows": int(len(evaluation)),
                "all_rows": _potential_metrics(evaluation),
                "latest_player_rows": _potential_metrics(latest_rows),
                "early_history_rows": _potential_metrics(early_rows),
                "top_scored_rows": _potential_top_rows(evaluation, 10),
            }
        )
    if not score_frames:
        return (
            {
                "rows": int(len(frame)),
                "star_player_names": sorted(star_names),
                "available_star_player_names": available_stars,
                "available_control_players": len(control_players),
                "reason": "No folds had both positive and negative train/evaluation rows.",
            },
            pd.DataFrame(),
        )
    scores = pd.concat(score_frames, ignore_index=True).sort_values(
        ["fold", "match_date", "match_id", "player_side"]
    )
    results = {
        "rows": int(len(frame)),
        "scored_rows": int(len(scores)),
        "folds": int(len(fold_results)),
        "feature_count": int(len(feature_columns)),
        "feature_set": feature_set,
        "star_player_names": sorted(star_names),
        "available_star_player_names": available_stars,
        "available_control_players": int(len(control_players)),
        "early_history_points": int(early_history_points),
        "time_safe_note": (
            "Each row's embedding is produced from pre-match point history only. "
            "Each fold withholds some star players and a disjoint set of control "
            "players from probe training before scoring them as future-star "
            "candidates. This evaluates a supervised potential label over the "
            "existing representation; it is not a retrained star-excluded encoder."
        ),
        "overall": {
            "all_rows": _potential_metrics(scores),
            "latest_player_rows": _potential_metrics(_latest_player_rows(scores)),
            "early_history_rows": _potential_metrics(
                scores[scores["history_points"] <= early_history_points]
            ),
        },
        "macro_average": _macro_fold_metrics(fold_results),
        "fold_results": fold_results,
    }
    return results, scores.reset_index(drop=True)


def evaluate_fixed_star_excluded_potential_fold(
    embeddings: pd.DataFrame,
    heldout_star_names: set[str],
    eval_control_names: set[str],
    star_player_names: set[str] | None = None,
    early_history_points: int = 500,
    feature_set: str = "embedding_plus_context",
) -> tuple[dict[str, object], pd.DataFrame]:
    star_names = star_player_names or DEFAULT_STAR_PLAYER_NAMES
    heldout_stars = {name for name in heldout_star_names if name in star_names}
    eval_controls = {name for name in eval_control_names if name not in star_names}
    frame = _prepare_potential_frame(embeddings, star_names)
    available_stars = set(frame["player_name"]) & star_names
    reference_stars = available_stars - heldout_stars
    control_players = set(frame["player_name"]) - star_names
    train_controls = control_players - eval_controls
    feature_columns = _potential_feature_columns(frame, feature_set)
    train = frame[
        frame["player_name"].isin(reference_stars)
        | frame["player_name"].isin(train_controls)
    ].copy()
    evaluation = frame[
        frame["player_name"].isin(heldout_stars)
        | frame["player_name"].isin(eval_controls)
    ].copy()
    if (
        train.empty
        or evaluation.empty
        or train["future_star_label"].nunique() < 2
        or evaluation["future_star_label"].nunique() < 2
    ):
        return (
            {
                "rows": int(len(frame)),
                "heldout_star_player_names": sorted(heldout_stars),
                "eval_control_player_count": len(eval_controls),
                "feature_set": feature_set,
                "reason": "Fixed star-excluded fold lacked both classes.",
            },
            pd.DataFrame(),
        )
    model = _potential_probe_model(frame, feature_columns)
    model.fit(train[feature_columns], train["future_star_label"].astype(int))
    evaluation["potential_probability"] = model.predict_proba(
        evaluation[feature_columns]
    )[:, 1]
    early_rows = evaluation[evaluation["history_points"] <= early_history_points]
    results = {
        "rows": int(len(frame)),
        "scored_rows": int(len(evaluation)),
        "feature_count": int(len(feature_columns)),
        "feature_set": feature_set,
        "heldout_star_player_names": sorted(heldout_stars),
        "reference_star_player_names": sorted(reference_stars),
        "eval_control_player_count": len(eval_controls),
        "train_rows": int(len(train)),
        "evaluation_rows": int(len(evaluation)),
        "early_history_points": int(early_history_points),
        "time_safe_note": (
            "The encoder checkpoint for this fold is trained after excluding "
            "the held-out star players from supervised train rows."
        ),
        "all_rows": _potential_metrics(evaluation),
        "latest_player_rows": _potential_metrics(_latest_player_rows(evaluation)),
        "early_history_rows": _potential_metrics(early_rows),
        "top_scored_rows": _potential_top_rows(evaluation, 10),
    }
    return results, evaluation.reset_index(drop=True)


def _prepare_potential_frame(
    embeddings: pd.DataFrame, star_player_names: set[str]
) -> pd.DataFrame:
    frame = embeddings.copy()
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    frame["player_name"] = frame["player_name"].astype(str)
    if "surface" not in frame.columns:
        frame["surface"] = "Unknown"
    if "history_points" not in frame.columns:
        frame["history_points"] = 0.0
    if "player_side" not in frame.columns:
        frame["player_side"] = "unknown"
    frame["future_star_label"] = frame["player_name"].isin(star_player_names).astype(int)
    return frame.sort_values(["match_date", "match_id", "player_side"]).reset_index(
        drop=True
    )


def _potential_feature_columns(frame: pd.DataFrame, feature_set: str) -> list[str]:
    embedding_columns = [column for column in frame.columns if column.startswith("emb_")]
    metadata_columns = [
        column for column in ("surface", "history_points", "player_side") if column in frame
    ]
    if feature_set == "embedding_only":
        return embedding_columns
    if feature_set == "context_only":
        return metadata_columns
    if feature_set == "embedding_plus_context":
        return metadata_columns + embedding_columns
    raise ValueError(
        "feature_set must be one of embedding_plus_context, embedding_only, context_only"
    )


def _potential_probe_model(
    frame: pd.DataFrame, feature_columns: list[str]
) -> Pipeline:
    categorical = [
        column for column in ("surface", "player_side") if column in feature_columns
    ]
    numeric = [column for column in feature_columns if column not in categorical]
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "categorical",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            categorical,
                        ),
                        (
                            "numeric",
                            Pipeline(
                                [
                                    ("impute", SimpleImputer(strategy="median")),
                                    ("scale", StandardScaler()),
                                ]
                            ),
                            numeric,
                        ),
                    ],
                    verbose_feature_names_out=False,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def _latest_player_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    return (
        frame.sort_values(["match_date", "match_id", "player_side"])
        .groupby("player_name", as_index=False)
        .tail(1)
    )


def _potential_metrics(frame: pd.DataFrame) -> dict[str, float | int | None]:
    if frame.empty:
        return {
            "rows": 0,
            "positive_rows": 0,
            "negative_rows": 0,
            "positive_rate": None,
            "roc_auc": None,
            "average_precision": None,
            "top_decile_positive_rate": None,
            "top_decile_lift": None,
        }
    labels = frame["future_star_label"].astype(int)
    scores = frame["potential_probability"].astype(float)
    positive_rows = int(labels.sum())
    negative_rows = int((1 - labels).sum())
    positive_rate = float(labels.mean())
    roc_auc = float(roc_auc_score(labels, scores)) if positive_rows and negative_rows else None
    average_precision = (
        float(average_precision_score(labels, scores)) if positive_rows else None
    )
    top_n = max(1, int(np.ceil(len(frame) * 0.1)))
    top_positive_rate = float(
        frame.nlargest(top_n, "potential_probability")["future_star_label"].mean()
    )
    return {
        "rows": int(len(frame)),
        "positive_rows": positive_rows,
        "negative_rows": negative_rows,
        "positive_rate": positive_rate,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "top_decile_positive_rate": top_positive_rate,
        "top_decile_lift": top_positive_rate / positive_rate if positive_rate else None,
    }


def _potential_decile_table(
    frame: pd.DataFrame, percentile_column: str
) -> list[dict[str, object]]:
    if frame.empty:
        return []
    decile_frame = frame.copy()
    decile_frame["_decile_percentile"] = decile_frame["potential_probability"].rank(
        pct=True
    )
    decile_frame["potential_decile"] = np.ceil(
        decile_frame["_decile_percentile"].astype(float).clip(0.0, 1.0) * 10
    ).astype(int)
    decile_frame["potential_decile"] = decile_frame["potential_decile"].clip(1, 10)
    rows = []
    for decile, group in decile_frame.groupby("potential_decile", sort=True):
        labels = group["future_star_label"].astype(int)
        rows.append(
            {
                "decile": int(decile),
                "rows": int(len(group)),
                "positive_rows": int(labels.sum()),
                "positive_rate": float(labels.mean()),
                "min_percentile": float(group["_decile_percentile"].min()),
                "max_percentile": float(group["_decile_percentile"].max()),
                "mean_probability": float(group["potential_probability"].mean()),
            }
        )
    return rows


def _potential_calibration_summary(
    frame: pd.DataFrame,
) -> dict[str, float | int | None]:
    if frame.empty:
        return {
            "rows": 0,
            "positive_rate": None,
            "mean_probability": None,
            "brier_score": None,
            "log_loss": None,
            "quantile_ece": None,
        }
    labels = frame["future_star_label"].astype(int)
    probabilities = frame["potential_probability"].astype(float).clip(1e-6, 1 - 1e-6)
    deciles = _potential_decile_table(frame, "potential_probability")
    quantile_ece = sum(
        abs(row["mean_probability"] - row["positive_rate"]) * row["rows"]
        for row in deciles
    ) / len(frame)
    return {
        "rows": int(len(frame)),
        "positive_rate": float(labels.mean()),
        "mean_probability": float(probabilities.mean()),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "quantile_ece": float(quantile_ece),
    }


def _potential_report_rows(frame: pd.DataFrame, limit: int) -> list[dict[str, object]]:
    if frame.empty:
        return []
    columns = [
        "player_name",
        "opponent_name",
        "match_date",
        "split",
        "surface",
        "history_points",
        "future_star_label",
        "potential_probability",
        "potential_percentile",
        "latest_potential_percentile",
        "fold",
    ]
    available_columns = [column for column in columns if column in frame.columns]
    rows = frame.head(limit)[available_columns].copy()
    if "match_date" in rows:
        rows["match_date"] = rows["match_date"].astype(str)
    return rows.to_dict(orient="records")


def _latest_player_potential_report(latest_scores: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "potential_rank",
        "player_name",
        "potential_band",
        "latest_potential_percentile",
        "potential_probability",
        "future_star_label",
        "surface",
        "history_points",
        "match_date",
        "split",
        "opponent_name",
        "fold",
    ]
    if latest_scores.empty:
        return pd.DataFrame(columns=columns)
    report = latest_scores.sort_values(
        ["latest_potential_percentile", "potential_probability"],
        ascending=False,
    ).copy()
    report.insert(0, "potential_rank", np.arange(1, len(report) + 1))
    report.insert(
        1,
        "potential_band",
        report["latest_potential_percentile"].apply(_potential_band),
    )
    if "match_date" in report:
        report["match_date"] = report["match_date"].astype(str)
    available_columns = [column for column in columns if column in report.columns]
    return report[available_columns]


def _potential_band(percentile: float) -> str:
    if percentile >= 0.9:
        return "top_decile"
    if percentile >= 0.75:
        return "high"
    if percentile >= 0.5:
        return "watchlist"
    return "baseline"


def _player_potential_markdown(report: pd.DataFrame, limit: int = 50) -> str:
    rows = report.head(limit).to_dict(orient="records")
    lines = [
        "# Text-History Player Potential Report",
        "",
        "Bands are percentile buckets from the latest player-side potential score. Raw probabilities are not calibrated.",
        "",
        "| Rank | Player | Band | Percentile | Score | Surface | History points | Star |",
        "| ---: | --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {potential_rank} | {player_name} | {potential_band} | {latest_potential_percentile:.3f} | {potential_probability:.3f} | {surface} | {history_points:.0f} | {future_star_label} |".format(
                **row
            )
        )
    return "\n".join(lines)


def _potential_inspection_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Text-History Potential Inspection",
        "",
        "Use percentile columns as ranking scores. Raw probabilities are not calibrated.",
        "",
        "## Calibration Audit",
        "",
        _markdown_calibration_table(report["calibration"]),
        "",
        "## Latest Player Deciles",
        "",
        _markdown_decile_table(report["latest_player_deciles"]),
        "",
        "## Early-History Deciles",
        "",
        _markdown_decile_table(report["early_history_deciles"]),
        "",
        "## Top Latest Players",
        "",
        _markdown_player_table(report["top_latest_players"]),
        "",
        "## Top Latest False Positives",
        "",
        _markdown_player_table(report["top_latest_false_positives"]),
        "",
        "## Lowest Latest False Negatives",
        "",
        _markdown_player_table(report["lowest_latest_false_negatives"]),
    ]
    return "\n".join(lines)


def _markdown_decile_table(rows: object) -> str:
    table_rows = rows if isinstance(rows, list) else []
    header = "| Decile | Rows | Star rate | Mean score | Percentile range |\n| ---: | ---: | ---: | ---: | --- |"
    body = [
        "| {decile} | {rows} | {positive_rate:.3f} | {mean_probability:.3f} | {min_percentile:.3f}-{max_percentile:.3f} |".format(
            **row
        )
        for row in table_rows
    ]
    return "\n".join([header, *body])


def _markdown_calibration_table(calibration: object) -> str:
    groups = calibration if isinstance(calibration, dict) else {}
    header = "| Slice | Rows | Base rate | Mean score | Brier | Log loss | Quantile ECE |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    body = []
    for name in ("all_rows", "early_history_rows", "latest_player_rows"):
        row = groups.get(name, {})
        body.append(
            "| {name} | {rows} | {positive_rate:.3f} | {mean_probability:.3f} | {brier_score:.3f} | {log_loss:.3f} | {quantile_ece:.3f} |".format(
                name=name,
                **row,
            )
        )
    return "\n".join([header, *body])


def _markdown_player_table(rows: object) -> str:
    table_rows = rows if isinstance(rows, list) else []
    header = "| Player | Surface | History points | Star | Percentile | Score |\n| --- | --- | ---: | ---: | ---: | ---: |"
    body = []
    for row in table_rows:
        percentile = row.get(
            "latest_potential_percentile", row.get("potential_percentile", 0.0)
        )
        body.append(
            "| {player_name} | {surface} | {history_points:.0f} | {future_star_label} | {percentile:.3f} | {potential_probability:.3f} |".format(
                percentile=float(percentile),
                **row,
            )
        )
    return "\n".join([header, *body])


def _potential_top_rows(frame: pd.DataFrame, limit: int) -> list[dict[str, object]]:
    if frame.empty:
        return []
    columns = [
        "fold",
        "player_name",
        "match_date",
        "split",
        "surface",
        "history_points",
        "future_star_label",
        "potential_probability",
    ]
    available_columns = [column for column in columns if column in frame.columns]
    rows = frame.nlargest(limit, "potential_probability")[available_columns].copy()
    rows["match_date"] = rows["match_date"].astype(str)
    return rows.to_dict(orient="records")


def _macro_fold_metrics(
    fold_results: list[dict[str, object]]
) -> dict[str, dict[str, float | int | None]]:
    macro = {}
    for metric_key in ("all_rows", "latest_player_rows", "early_history_rows"):
        metrics = [fold[metric_key] for fold in fold_results]
        metric_names = set().union(*(metric.keys() for metric in metrics))
        macro[metric_key] = {}
        for name in sorted(metric_names):
            values = [metric[name] for metric in metrics if metric.get(name) is not None]
            if not values:
                macro[metric_key][name] = None
            elif name.endswith("_rows") or name == "rows":
                macro[metric_key][name] = int(round(float(np.mean(values))))
            else:
                macro[metric_key][name] = float(np.mean(values))
    return macro


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a star-excluded potential probe over text-history embeddings.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path(
            "data/research/corrected_path/"
            "text_history_embedding_matchup_future_text_encoder_freeze/"
            "text_history_embedding_matchup_embeddings.parquet"
        ),
    )
    parser.add_argument(
        "--star-excluded-results",
        type=Path,
        default=None,
        help="Build reusable potential scores from a star-excluded encoder fold result.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/research/corrected_path/"
            "text_history_star_excluded_potential_probe_future_text_encoder_freeze"
        ),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--early-history-points", type=int, default=500)
    parser.add_argument(
        "--feature-set",
        choices=["embedding_plus_context", "embedding_only", "context_only"],
        default="embedding_plus_context",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.star_excluded_results is not None:
        results = run_star_excluded_potential_model(
            args.star_excluded_results,
            args.output_dir,
            early_history_points=args.early_history_points,
            feature_set=args.feature_set,
        )
    else:
        results = run_star_excluded_potential_probe(
            args.embeddings,
            args.output_dir,
            folds=args.folds,
            early_history_points=args.early_history_points,
            feature_set=args.feature_set,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
