import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.text_history_potential import (
    evaluate_fixed_star_excluded_potential_fold,
    evaluate_star_excluded_potential_probe,
    run_star_excluded_potential_model,
)


def test_star_excluded_potential_probe_withholds_star_and_control_players():
    embeddings = _potential_probe_fixture()

    results, scores = evaluate_star_excluded_potential_probe(
        embeddings,
        star_player_names={"Star A", "Star B", "Star C", "Star D"},
        folds=2,
        early_history_points=80,
    )

    assert results["folds"] == 2
    assert results["overall"]["all_rows"]["positive_rows"] > 0
    assert results["overall"]["all_rows"]["negative_rows"] > 0
    assert np.isfinite(results["overall"]["all_rows"]["average_precision"])
    assert not scores.empty
    assert scores["potential_probability"].between(0.0, 1.0).all()
    for fold in results["fold_results"]:
        heldout = set(fold["heldout_star_player_names"])
        references = set(fold["reference_star_player_names"])
        assert heldout.isdisjoint(references)
        fold_scores = scores[scores["fold"] == fold["fold"]]
        positive_players = set(
            fold_scores[fold_scores["future_star_label"] == 1]["player_name"]
        )
        assert positive_players <= heldout


def test_star_excluded_potential_probe_can_use_embedding_only_features():
    embeddings = _potential_probe_fixture()

    results, scores = evaluate_star_excluded_potential_probe(
        embeddings,
        star_player_names={"Star A", "Star B", "Star C", "Star D"},
        folds=2,
        feature_set="embedding_only",
    )

    assert results["feature_set"] == "embedding_only"
    assert results["feature_count"] == 2
    assert not scores.empty


def test_star_excluded_potential_probe_reports_insufficient_data():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "player_side": ["a", "a"],
            "split": ["test", "test"],
            "player_name": ["Star A", "Control"],
            "surface": ["Hard", "Hard"],
            "history_points": [10, 10],
            "emb_0": [1.0, 0.0],
        }
    )

    results, scores = evaluate_star_excluded_potential_probe(
        embeddings,
        star_player_names={"Star A"},
        folds=5,
    )

    assert "reason" in results
    assert scores.empty


def test_fixed_star_excluded_potential_fold_uses_requested_heldout_players():
    embeddings = _potential_probe_fixture()

    results, scores = evaluate_fixed_star_excluded_potential_fold(
        embeddings,
        heldout_star_names={"Star A"},
        eval_control_names={"Control A"},
        star_player_names={"Star A", "Star B", "Star C", "Star D"},
        feature_set="embedding_only",
    )

    assert results["heldout_star_player_names"] == ["Star A"]
    assert results["feature_set"] == "embedding_only"
    assert results["all_rows"]["positive_rows"] == 3
    assert results["all_rows"]["negative_rows"] == 3
    assert set(scores["player_name"]) == {"Star A", "Control A"}
    assert scores["potential_probability"].between(0.0, 1.0).all()


def test_run_star_excluded_potential_model_exports_scores(tmp_path):
    embedding_path = tmp_path / "embeddings.parquet"
    _potential_probe_fixture().to_parquet(embedding_path, index=False)
    manifest_path = tmp_path / "star_excluded_results.json"
    manifest_path.write_text(
        """
{
  "fold_results": [
    {
      "fold": 0,
      "heldout_star_player_names": ["Star A"],
      "eval_control_player_names": ["Control A"],
      "embedding_path": "%s",
      "model_path": "fold0.pt"
    },
    {
      "fold": 1,
      "heldout_star_player_names": ["Star B"],
      "eval_control_player_names": ["Control B"],
      "embedding_path": "%s",
      "model_path": "fold1.pt"
    }
  ]
}
"""
        % (embedding_path, embedding_path)
    )

    results = run_star_excluded_potential_model(
        manifest_path,
        tmp_path / "potential_model",
        star_player_names={"Star A", "Star B", "Star C", "Star D"},
        feature_set="embedding_only",
    )

    scores = pd.read_parquet(results["score_path"])
    latest = pd.read_parquet(results["latest_score_path"])
    assert results["folds"] == 2
    assert (tmp_path / "potential_model" / "text_history_potential_inspection.json").exists()
    assert (tmp_path / "potential_model" / "text_history_potential_inspection.md").exists()
    assert (
        tmp_path / "potential_model" / "text_history_player_potential_report.csv"
    ).exists()
    assert (
        tmp_path / "potential_model" / "text_history_player_potential_report.md"
    ).exists()
    assert results["inspection_path"].endswith("text_history_potential_inspection.json")
    assert results["inspection_markdown_path"].endswith(
        "text_history_potential_inspection.md"
    )
    assert results["player_report_path"].endswith(
        "text_history_player_potential_report.csv"
    )
    inspection = json.loads(Path(results["inspection_path"]).read_text())
    player_report = pd.read_csv(results["player_report_path"])
    assert results["overall"]["all_rows"]["positive_rows"] == 6
    assert "calibration" in inspection
    latest_calibration = inspection["calibration"]["latest_player_rows"]
    assert latest_calibration["rows"] == 4
    assert latest_calibration["brier_score"] >= 0.0
    assert latest_calibration["quantile_ece"] >= 0.0
    assert player_report.iloc[0]["potential_rank"] == 1
    assert player_report.iloc[0]["potential_band"] == "top_decile"
    assert player_report["latest_potential_percentile"].is_monotonic_decreasing
    assert set(scores["fold"]) == {0, 1}
    assert set(latest["player_name"]) == {"Star A", "Star B", "Control A", "Control B"}
    assert scores["potential_percentile"].between(0.0, 1.0).all()
    assert latest["latest_potential_percentile"].between(0.0, 1.0).all()
    assert scores["potential_probability"].between(0.0, 1.0).all()


def _potential_probe_fixture() -> pd.DataFrame:
    rows = []
    players = [
        ("Star A", 1, 1.0),
        ("Star B", 1, 0.9),
        ("Star C", 1, 0.8),
        ("Star D", 1, 0.7),
        ("Control A", 0, -1.0),
        ("Control B", 0, -0.9),
        ("Control C", 0, -0.8),
        ("Control D", 0, -0.7),
    ]
    for player_idx, (player, _label, signal) in enumerate(players):
        for row_idx in range(3):
            rows.append(
                {
                    "match_id": f"m{player_idx}_{row_idx}",
                    "match_date": pd.Timestamp("2020-01-01")
                    + pd.Timedelta(days=player_idx * 10 + row_idx),
                    "player_side": "a" if row_idx % 2 == 0 else "b",
                    "split": "test",
                    "player_name": player,
                    "surface": "Hard" if row_idx % 2 == 0 else "Clay",
                    "history_points": 25 + row_idx * 25,
                    "emb_0": signal + row_idx * 0.01,
                    "emb_1": signal * 0.5,
                }
            )
    return pd.DataFrame(rows)
