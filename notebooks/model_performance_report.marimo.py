import marimo

__generated_with = "0.19.9"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path

    ROOT = Path.cwd()
    if not (ROOT / "data").exists():
        ROOT = ROOT.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    DATA_DIR = ROOT / "data" / "research" / "corrected_path"

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.pipeline import Pipeline

    import marimo as mo

    from src.research_baselines import (
        CATEGORICAL_FEATURES,
        POINT_AGGREGATE_FEATURES,
        STRUCTURED_FEATURES,
        _preprocessor,
    )
    from src.research_features import SURFACE_MAP

    return (
        CATEGORICAL_FEATURES,
        DATA_DIR,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        PCA,
        POINT_AGGREGATE_FEATURES,
        Pipeline,
        STRUCTURED_FEATURES,
        SURFACE_MAP,
        cosine_similarity,
        json,
        mo,
        np,
        pd,
        plt,
        _preprocessor,
    )


@app.cell
def _(DATA_DIR, json, pd):
    def load_json(name):
        return json.loads((DATA_DIR / name).read_text())

    baseline_results = load_json("baseline_results.json")
    fusion_results = load_json("fusion_results.json")
    event_results = load_json("event_encoder_results.json")
    ablation_results = load_json("ablation_results.json")
    qwen_validation = load_json("qwen_lora_fallback_full_validation_eval.json")
    qwen_test = load_json("qwen_lora_fallback_full_test_eval.json")
    qwen_training = load_json("qwen_lora_fallback_full_adapter/training_result.json")
    load_json("qwen_split_manifest.json")
    text_history_results = load_json("text_history_cross_encoder_results.json")

    match_features = pd.read_parquet(DATA_DIR / "time_safe_match_features.parquet")
    event_features = pd.read_parquet(DATA_DIR / "event_match_embedding_features.parquet")
    pd.read_parquet(DATA_DIR / "qwen_prediction_features.parquet")
    return (
        ablation_results,
        baseline_results,
        event_features,
        event_results,
        fusion_results,
        match_features,
        qwen_test,
        qwen_training,
        qwen_validation,
        text_history_results,
    )


@app.cell
def _(fusion_results, mo, qwen_test):
    mo.md(f"""
    # Tennis Match Model Performance Report

    This notebook summarizes the current corrected-path model stack:

    - leakage-safe chronological match features
    - GBM-style structured and point-aggregate baselines
    - learned point-event embeddings
    - a local Qwen3-0.6B LoRA fallback adapter
    - calibrated fusion over structured, point, event, and LM-derived signals

    **Current headline:** calibrated fusion reaches **{fusion_results["models"]["logistic_calibrated_fusion"]["accuracy"]:.3f}**
    winner accuracy on the 2020+ test split, compared with **{fusion_results["models"]["structured"]["accuracy"]:.3f}**
    for the structured baseline. The Qwen adapter alone reaches **{qwen_test["metrics"]["winner_accuracy"]:.3f}**
    on its covered 2020+ examples, so it is currently a weak but usable fusion signal rather than a standalone predictor.
    """)
    return


@app.cell
def _(
    baseline_results,
    event_results,
    fusion_results,
    pd,
    qwen_test,
    qwen_training,
    qwen_validation,
    text_history_results,
):
    def benchmark_rows():
        rows = []
        for model_name, model_metrics in baseline_results["evaluations"].items():
            rows.append(
                {
                    "family": "GBM baseline",
                    "model": model_name,
                    "rows": baseline_results["split"]["test_rows"],
                    "accuracy": model_metrics["winner"]["accuracy"],
                    "roc_auc": model_metrics["winner"]["roc_auc"],
                    "log_loss": model_metrics["winner"]["log_loss"],
                    "brier": model_metrics["winner"]["brier"],
                    "total_points_mae": model_metrics["total_points"]["mae"],
                }
            )
        for model_name, model_metrics in fusion_results["models"].items():
            rows.append(
                {
                    "family": "Calibrated comparison",
                    "model": model_name,
                    "rows": model_metrics.get("rows", fusion_results["split"]["test_rows"]),
                    "accuracy": model_metrics["accuracy"],
                    "roc_auc": model_metrics["roc_auc"],
                    "log_loss": model_metrics["log_loss"],
                    "brier": model_metrics["brier"],
                    "total_points_mae": None,
                }
            )
        rows.append(
            {
                "family": "Point event encoder",
                "model": "event_encoder_point_server_win",
                "rows": event_results["split"]["test_rows"],
                "accuracy": event_results["metrics"]["accuracy"],
                "roc_auc": event_results["metrics"]["roc_auc"],
                "log_loss": event_results["metrics"]["log_loss"],
                "brier": event_results["metrics"]["brier"],
                "total_points_mae": None,
            }
        )
        rows.append(
            {
                "family": "Qwen LoRA",
                "model": "fallback_full_validation",
                "rows": qwen_validation["rows"],
                "accuracy": qwen_validation["metrics"]["winner_accuracy"],
                "roc_auc": None,
                "log_loss": None,
                "brier": None,
                "total_points_mae": qwen_validation["metrics"]["total_points_mae"],
            }
        )
        rows.append(
            {
                "family": "Qwen LoRA",
                "model": "fallback_full_test",
                "rows": qwen_test["rows"],
                "accuracy": qwen_test["metrics"]["winner_accuracy"],
                "roc_auc": None,
                "log_loss": None,
                "brier": None,
                "total_points_mae": qwen_test["metrics"]["total_points_mae"],
            }
        )
        rows.append(
            {
                "family": "Text-history cross encoder",
                "model": "text_history_cross_encoder",
                "rows": text_history_results["split"]["test_rows"],
                "accuracy": text_history_results["test_metrics"]["winner_accuracy"],
                "roc_auc": text_history_results["test_metrics"]["winner_roc_auc"],
                "log_loss": text_history_results["test_metrics"]["winner_log_loss"],
                "brier": text_history_results["test_metrics"]["winner_brier"],
                "total_points_mae": text_history_results["test_metrics"]["total_points_mae"],
            }
        )
        return rows

    benchmark_table = pd.DataFrame(benchmark_rows())
    qwen_training_summary = pd.DataFrame(
        [
            {
                "model": qwen_training["model"],
                "training_rows": qwen_training["training_rows"],
                "epoch": qwen_training["train_metrics"]["epoch"],
                "train_loss": qwen_training["train_metrics"]["train_loss"],
                "runtime_seconds": qwen_training["train_metrics"]["train_runtime"],
            }
        ]
    )
    benchmark_table
    return benchmark_table, qwen_training_summary


@app.cell
def _(benchmark_table, mo, qwen_training_summary):
    mo.vstack(
        [
            mo.md("## Benchmarks"),
            mo.md("The table combines baseline, fusion, event-encoder, and Qwen adapter metrics from saved artifacts."),
            benchmark_table.round(4),
            mo.md("### Qwen training run"),
            qwen_training_summary.round(4),
        ]
    )
    return


@app.cell
def _(benchmark_table, plt):
    plot_frame = benchmark_table[
        benchmark_table["model"].isin(
            [
                "structured",
                "structured_plus_points",
                "structured_plus_points_plus_event_embeddings",
                "qwen_lora_covered_rows",
                "text_history_cross_encoder",
                "logistic_calibrated_fusion",
            ]
        )
    ].copy()
    plot_frame["label"] = plot_frame["model"].str.replace("_", "\n")

    _fig, _ax = plt.subplots(figsize=(11, 4.8))
    _ax.bar(plot_frame["label"], plot_frame["accuracy"], color="#47759a")
    _ax.set_ylim(0.52, 0.66)
    _ax.set_ylabel("Winner accuracy")
    _ax.set_title("2020+ Winner Accuracy by Model Family")
    _ax.tick_params(axis="x", labelrotation=0)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(fusion_results, mo):
    calibrator = fusion_results["calibrator"]
    weights = "\n".join(
        f"- `{name}`: {coef:.3f}"
        for name, coef in zip(calibrator["inputs"], calibrator["coefficients"][0], strict=True)
    )
    mo.md(
        f"""
        ## Fusion Readout

        The logistic calibrator learns how much to trust each model-family probability-like signal.

        {weights}

        The Qwen signal is a hard-label prediction converted to `0`/`1` and neutral-filled to `0.5` for rows outside the Qwen coverage filter.
        Its standalone log loss is poor because it is not calibrated as a probability. The positive calibrator weight still says it contains
        directional information that is useful after validation calibration.
        """
    )
    return


@app.cell
def _(ablation_results, pd):
    def best_slice_rows():
        rows = []
        for slice_name, slice_data in ablation_results["slices"].items():
            for group_name, group_data in slice_data.items():
                for model_name, metrics in group_data["models"].items():
                    rows.append(
                        {
                            "slice": slice_name,
                            "group": group_name,
                            "model": model_name,
                            "rows": group_data["rows"],
                            "accuracy": metrics["accuracy"],
                            "roc_auc": metrics["roc_auc"],
                            "log_loss": metrics["log_loss"],
                        }
                    )
        return pd.DataFrame(rows)

    ablation_table = best_slice_rows()
    best_by_group = (
        ablation_table.sort_values(["slice", "group", "accuracy"], ascending=[True, True, False])
        .groupby(["slice", "group"])
        .head(1)
        .reset_index(drop=True)
    )
    best_by_group
    return (best_by_group,)


@app.cell
def _(best_by_group, mo):
    mo.vstack(
        [
            mo.md("## Where the Model Helps"),
            mo.md(
                "Best model by accuracy inside each ablation slice. This is useful for deciding where to invest modelling effort next."
            ),
            best_by_group.round(4),
        ]
    )
    return


@app.cell
def _(event_features, match_features, np, pd):
    emb_cols = [col for col in event_features.columns if col.startswith("event_diff_emb_")]
    event_merged = match_features[
        ["match_id", "match_date", "player_a_name", "player_b_name", "surface"]
    ].merge(event_features, on="match_id", how="inner")

    def latest_player_embedding_rows():
        rows = []
        a_cols = [col.replace("event_diff", "event_a") for col in emb_cols]
        b_cols = [col.replace("event_diff", "event_b") for col in emb_cols]
        for _, row in event_merged.sort_values(["match_date", "match_id"]).iterrows():
            a_count = row.get("event_a_count", 0)
            b_count = row.get("event_b_count", 0)
            if a_count > 0:
                rows.append(
                    {
                        "player": row["player_a_name"],
                        "surface": row["surface"],
                        "count": a_count,
                        "match_date": row["match_date"],
                        "embedding": np.array([row[col] for col in a_cols], dtype=float),
                    }
                )
            if b_count > 0:
                rows.append(
                    {
                        "player": row["player_b_name"],
                        "surface": row["surface"],
                        "count": b_count,
                        "match_date": row["match_date"],
                        "embedding": np.array([row[col] for col in b_cols], dtype=float),
                    }
                )
        frame = pd.DataFrame(rows)
        idx = frame.sort_values(["match_date", "count"]).groupby("player").tail(1).index
        return frame.loc[idx].sort_values("count", ascending=False).reset_index(drop=True)

    player_embeddings = latest_player_embedding_rows()
    embedding_matrix = np.vstack(player_embeddings["embedding"].to_numpy())
    player_embeddings[["player", "count", "match_date"]].head()
    return embedding_matrix, player_embeddings


@app.cell
def _(PCA, embedding_matrix, np, player_embeddings, plt):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embedding_matrix)
    embedding_plot_frame = player_embeddings.copy()
    embedding_plot_frame["pc1"] = coords[:, 0]
    embedding_plot_frame["pc2"] = coords[:, 1]
    top_embedding_plot = embedding_plot_frame.head(80)

    _fig, _ax = plt.subplots(figsize=(10, 6))
    scatter = _ax.scatter(
        top_embedding_plot["pc1"],
        top_embedding_plot["pc2"],
        s=np.clip(top_embedding_plot["count"] / 15, 15, 160),
        c=top_embedding_plot["count"],
        cmap="viridis",
        alpha=0.75,
    )
    for _, row in top_embedding_plot.head(20).iterrows():
        _ax.text(row["pc1"], row["pc2"], row["player"], fontsize=8)
    _ax.set_title("Learned Point-History Player Embeddings")
    _ax.set_xlabel("PCA 1")
    _ax.set_ylabel("PCA 2")
    _fig.colorbar(scatter, ax=_ax, label="encoded prior point count")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(cosine_similarity, embedding_matrix, mo, pd, player_embeddings):
    player_options = player_embeddings["player"].head(250).sort_values().tolist()
    embedding_player = mo.ui.dropdown(
        options=player_options,
        value="Roger Federer" if "Roger Federer" in player_options else player_options[0],
        label="Player",
    )

    def nearest_embedding_neighbors(player_name, n=8):
        idx = player_embeddings.index[player_embeddings["player"] == player_name]
        if len(idx) == 0:
            return pd.DataFrame()
        row_idx = int(idx[0])
        sims = cosine_similarity(embedding_matrix[[row_idx]], embedding_matrix)[0]
        frame = player_embeddings[["player", "count", "match_date"]].copy()
        frame["similarity"] = sims
        return frame.sort_values("similarity", ascending=False).iloc[1 : n + 1].reset_index(drop=True)

    return embedding_player, nearest_embedding_neighbors


@app.cell
def _(embedding_player, mo, nearest_embedding_neighbors):
    _neighbors = nearest_embedding_neighbors(embedding_player.value)
    if not _neighbors.empty:
        _neighbors["similarity"] = _neighbors["similarity"].round(4)
    mo.vstack(
        [
            mo.md("## Explore Learned Player Embeddings"),
            mo.md(
                "The embedding is a mean of encoded historical point-event vectors before each match. Similarity here means similar learned point-history representation, not necessarily similar career quality."
            ),
            embedding_player,
            _neighbors,
        ]
    )
    return


@app.cell
def _(
    CATEGORICAL_FEATURES,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    POINT_AGGREGATE_FEATURES,
    Pipeline,
    STRUCTURED_FEATURES,
    match_features,
    _preprocessor,
):
    predictor_features = STRUCTURED_FEATURES + POINT_AGGREGATE_FEATURES
    predictor_categorical = [col for col in CATEGORICAL_FEATURES if col in match_features.columns]
    predictor_model_features = [
        col for col in predictor_features if col in match_features.columns
    ] + predictor_categorical
    predictor_train = match_features[match_features["year"] < 2020].dropna(
        subset=["winner_is_a", "target_total_points"]
    )

    winner_model = Pipeline(
        [
            ("prep", _preprocessor(predictor_categorical)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=42
                ),
            ),
        ]
    )
    points_model = Pipeline(
        [
            ("prep", _preprocessor(predictor_categorical)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=42
                ),
            ),
        ]
    )
    winner_model.fit(predictor_train[predictor_model_features], predictor_train["winner_is_a"].astype(int))
    points_model.fit(predictor_train[predictor_model_features], predictor_train["target_total_points"])
    return (
        points_model,
        predictor_features,
        predictor_model_features,
        winner_model,
    )


@app.cell
def _(SURFACE_MAP, match_features, mo):
    player_names = sorted(
        set(match_features["player_a_name"].dropna()).union(match_features["player_b_name"].dropna())
    )
    default_a = "Roger Federer" if "Roger Federer" in player_names else player_names[0]
    default_b = "Rafael Nadal" if "Rafael Nadal" in player_names else player_names[1]
    demo_player_a = mo.ui.dropdown(options=player_names, value=default_a, label="Player A")
    demo_player_b = mo.ui.dropdown(options=player_names, value=default_b, label="Player B")
    demo_surface = mo.ui.dropdown(options=list(SURFACE_MAP.keys()), value="Hard", label="Court surface")
    demo_age_a = mo.ui.number(value=38, start=14, stop=55, step=1, label="Player A age")
    demo_age_b = mo.ui.number(value=34, start=14, stop=55, step=1, label="Player B age")
    return demo_age_a, demo_age_b, demo_player_a, demo_player_b, demo_surface


@app.cell
def _(SURFACE_MAP, match_features, np, pd, predictor_features):
    def latest_player_profile(player_name):
        rows = []
        for side in ("a", "b"):
            side_frame = match_features[match_features[f"player_{side}_name"] == player_name]
            if not side_frame.empty:
                rows.append((side, side_frame.sort_values("match_date").iloc[-1]))
        if not rows:
            return {}
        side, row = max(rows, key=lambda item: item[1]["match_date"])
        profile = {}
        for feature in predictor_features:
            if feature.startswith("pre_a_"):
                source = f"pre_{side}_{feature.removeprefix('pre_a_')}"
                profile[feature] = row.get(source, np.nan)
            elif feature.startswith("pre_b_"):
                source = f"pre_{side}_{feature.removeprefix('pre_b_')}"
                profile[feature] = row.get(source, np.nan)
            elif feature.startswith("player_a_"):
                source = f"player_{side}_{feature.removeprefix('player_a_')}"
                profile[feature] = row.get(source, np.nan)
            elif feature.startswith("player_b_"):
                source = f"player_{side}_{feature.removeprefix('player_b_')}"
                profile[feature] = row.get(source, np.nan)
            else:
                profile[feature] = row.get(feature, np.nan)
        return profile

    def demo_prediction_frame(player_a, player_b, age_a, age_b, surface):
        a = latest_player_profile(player_a)
        b = latest_player_profile(player_b)
        row = {
            "surface_encoded": SURFACE_MAP.get(surface, np.nan),
            "tour": "m",
            "round": "R32",
            "player_a_age": float(age_a),
            "player_b_age": float(age_b),
            "age_diff": float(age_a) - float(age_b),
            "same_country": 0,
        }
        for feature in predictor_features:
            if feature.startswith("pre_a_") or feature.startswith("player_a_"):
                row[feature] = a.get(feature, np.nan)
            elif feature.startswith("pre_b_") or feature.startswith("player_b_"):
                row[feature] = b.get(feature, np.nan)
        row["player_a_age"] = float(age_a)
        row["player_b_age"] = float(age_b)
        row["age_diff"] = float(age_a) - float(age_b)
        row["height_diff"] = row.get("player_a_height", 0) - row.get("player_b_height", 0)
        diff_names = [
            "matches",
            "win_rate",
            "surface_win_rate",
            "elo",
            "serve_win_rate",
            "return_win_rate",
            "first_serve_in_rate",
            "ace_unreturnable_rate",
            "double_fault_rate",
            "winner_rate",
            "unforced_error_rate",
            "approach_rate",
            "avg_return_depth",
            "avg_rally_shots",
        ]
        for name in diff_names:
            row[f"pre_diff_{name}"] = row.get(f"pre_a_{name}", 0) - row.get(f"pre_b_{name}", 0)
        return pd.DataFrame([row])

    return (demo_prediction_frame,)


@app.cell
def _(
    demo_age_a,
    demo_age_b,
    demo_player_a,
    demo_player_b,
    demo_prediction_frame,
    demo_surface,
    mo,
    points_model,
    predictor_model_features,
    winner_model,
):
    demo_controls = mo.hstack(
        [demo_player_a, demo_player_b, demo_surface, demo_age_a, demo_age_b],
        justify="start",
        gap=1,
    )
    demo_row = demo_prediction_frame(
        demo_player_a.value,
        demo_player_b.value,
        demo_age_a.value,
        demo_age_b.value,
        demo_surface.value,
    )
    demo_probability = float(winner_model.predict_proba(demo_row[predictor_model_features])[:, 1][0])
    demo_total_points = float(points_model.predict(demo_row[predictor_model_features])[0])
    mo.vstack(
        [
            mo.md("## Simple Prediction Case"),
            mo.md(
                "This demo uses the in-notebook structured + point-aggregate GBM, not live Qwen generation. Player histories are taken from the latest available pre-match summaries; ages and surface are supplied here."
            ),
            demo_controls,
            mo.md(
                f"""
                **Prediction:** `{demo_player_a.value}` win probability vs `{demo_player_b.value}` on `{demo_surface.value}`:
                **{demo_probability:.1%}**

                **Expected match complexity:** about **{demo_total_points:.0f} total points**.
                """
            ),
            demo_row[predictor_model_features].round(3),
        ]
    )
    return


@app.cell
def _(mo):
    _discussion = "\n\n".join(
        [
            "## Potential Improvements",
            "1. **Calibrate the LM output as probability, not a hard label.** The current Qwen feature is a parsed `winner_is_player_a` value, so its standalone log loss is terrible even when its direction is sometimes useful. Next step: score both JSON labels with token log-probabilities or train a small calibrator over LM logits.",
            "2. **Use Qwen for representation, not just answer generation.** The full fallback adapter learned enough to parse consistently, but generation collapses total points toward a few values. Hidden-state embeddings over the prompt/history may be a better fusion feature than generated JSON.",
            "3. **Improve event-history aggregation.** Mean pooling of point-event embeddings is blunt. Recency weighting, surface-specific histories, pressure-point splits, and serve/return separate embeddings should help.",
            "4. **Handle coverage explicitly.** Qwen examples require both players to have at least three prior matches. Fusion now neutral-fills missing LM rows, but a production model should expose confidence/coverage.",
            "5. **Expand evaluation beyond global accuracy.** The ablation report shows clay, late rounds, and sparse-history buckets behave differently. Optimization should be slice-aware, not only average-metric driven.",
        ]
    )
    mo.md(_discussion)
    return


if __name__ == "__main__":
    app.run()
