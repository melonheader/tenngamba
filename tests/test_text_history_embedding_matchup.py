import numpy as np
import pandas as pd

from src.text_history_embedding_matchup import (
    build_embedding_matchup_features,
    embedding_matchup_feature_columns,
    evaluate_embedding_matchup,
)


def test_build_embedding_matchup_features_creates_pairwise_interactions():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2"],
            "match_date": pd.to_datetime(["2020-01-01"] * 2 + ["2020-01-02"] * 2),
            "year": [2020, 2020, 2020, 2020],
            "split": ["test", "test", "test", "test"],
            "player_side": ["a", "b", "a", "b"],
            "player_name": ["A", "B", "C", "D"],
            "surface": ["Hard", "Hard", "Clay", "Clay"],
            "history_points": [10, 20, 30, 40],
            "winner_is_a": [1, 1, 0, 0],
            "target_total_points": [100.0, 100.0, 120.0, 120.0],
            "emb_0": [1.0, 0.0, 0.5, 0.25],
            "emb_1": [0.0, 1.0, 0.5, 0.75],
        }
    )

    features = build_embedding_matchup_features(embeddings)

    assert features["match_id"].tolist() == ["m1", "m2"]
    assert features["history_points_diff"].tolist() == [-10.0, -10.0]
    assert features["emb_diff_0"].tolist() == [1.0, 0.25]
    assert features["emb_product_1"].tolist() == [0.0, 0.375]
    assert "emb_cosine" in features.columns


def test_evaluate_embedding_matchup_runs_chronological_models():
    rows = []
    for idx in range(90):
        year = 2017 if idx < 45 else 2019 if idx < 65 else 2021
        label = idx % 2
        signal = 1.0 if label else -1.0
        rows.append(
            {
                "match_id": f"m{idx}",
                "match_date": pd.Timestamp(f"{year}-01-01"),
                "year": year,
                "split": "train" if year < 2018 else "validation" if year < 2020 else "test",
                "surface": "Hard" if idx % 3 else "Clay",
                "winner_is_a": label,
                "target_total_points": 90.0 + float(idx % 20),
                "history_a_points": float(idx + 10),
                "history_b_points": float(idx + 20),
                "min_history_points": float(idx + 10),
                "history_points_diff": -10.0,
                "emb_a_norm": 1.0,
                "emb_b_norm": 1.0,
                "emb_dot": signal,
                "emb_cosine": signal,
                "emb_l1": abs(signal),
                "emb_l2": abs(signal),
                "emb_a_0": signal,
                "emb_b_0": -signal,
                "emb_diff_0": signal * 2.0,
                "emb_abs_diff_0": 2.0,
                "emb_product_0": -1.0,
            }
        )
    features = pd.DataFrame(rows)

    results = evaluate_embedding_matchup(features, validation_year=2018, test_year=2020)

    assert results["split"]["train_rows"] == 45
    assert results["split"]["validation_rows"] == 20
    assert results["split"]["test_rows"] == 25
    assert results["feature_count"] == len(embedding_matchup_feature_columns(features))
    assert "embedding_matchup_raw" in results["models"]
    assert "embedding_matchup_platt_calibrated" in results["models"]
    assert np.isfinite(results["total_points"]["mae"])
