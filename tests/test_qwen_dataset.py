import gzip
import json

import pandas as pd

from src.qwen_dataset import (
    build_qwen_chronological_splits,
    build_qwen_match_dataset,
    render_match_prompt,
)


def test_render_match_prompt_contains_context_and_time_safe_history():
    row = pd.Series(
        {
            "match_date": pd.Timestamp("2026-01-01"),
            "tournament": "Test",
            "round": "F",
            "surface": "Clay",
            "player_a_name": "A",
            "player_b_name": "B",
            "player_a_age": 25,
            "player_b_age": 27,
            "player_a_height": 180,
            "player_b_height": 190,
            "pre_a_matches": 10,
            "pre_b_matches": 12,
            "pre_a_win_rate": 0.6,
            "pre_b_win_rate": 0.5,
            "pre_a_surface_win_rate": 0.7,
            "pre_b_surface_win_rate": 0.4,
            "pre_a_elo": 1600,
            "pre_b_elo": 1500,
            "pre_a_serve_win_rate": 0.65,
            "pre_b_serve_win_rate": 0.6,
            "pre_a_return_win_rate": 0.35,
            "pre_b_return_win_rate": 0.3,
            "pre_a_first_serve_in_rate": 0.62,
            "pre_b_first_serve_in_rate": 0.61,
            "pre_a_winner_rate": 0.1,
            "pre_b_winner_rate": 0.09,
            "pre_a_unforced_error_rate": 0.08,
            "pre_b_unforced_error_rate": 0.1,
            "pre_a_avg_rally_shots": 4.2,
            "pre_b_avg_rally_shots": 4.8,
        }
    )
    prompt = render_match_prompt(row)
    assert "Context: Test F on Clay" in prompt
    assert "Player A: A" in prompt
    assert "prior_matches=10.0" in prompt


def test_build_qwen_match_dataset_filters_sparse_history(tmp_path):
    features = pd.DataFrame(
        [
            {
                "match_id": "old",
                "match_date": pd.Timestamp("1999-01-01"),
                "year": 1999,
                "winner_is_a": 1,
                "target_total_points": 100,
                "pre_a_matches": 10,
                "pre_b_matches": 10,
            },
            {
                "match_id": "sparse",
                "match_date": pd.Timestamp("2020-01-01"),
                "year": 2020,
                "winner_is_a": 1,
                "target_total_points": 100,
                "pre_a_matches": 1,
                "pre_b_matches": 10,
            },
            {
                "match_id": "kept",
                "match_date": pd.Timestamp("2020-01-02"),
                "year": 2020,
                "winner_is_a": 0,
                "target_total_points": 120,
                "pre_a_matches": 4,
                "pre_b_matches": 5,
            },
        ]
    )
    for column in [
        "tournament",
        "round",
        "surface",
        "player_a_name",
        "player_b_name",
        "player_a_age",
        "player_b_age",
        "player_a_height",
        "player_b_height",
        "pre_a_win_rate",
        "pre_b_win_rate",
        "pre_a_surface_win_rate",
        "pre_b_surface_win_rate",
        "pre_a_elo",
        "pre_b_elo",
        "pre_a_serve_win_rate",
        "pre_b_serve_win_rate",
        "pre_a_return_win_rate",
        "pre_b_return_win_rate",
        "pre_a_first_serve_in_rate",
        "pre_b_first_serve_in_rate",
        "pre_a_winner_rate",
        "pre_b_winner_rate",
        "pre_a_unforced_error_rate",
        "pre_b_unforced_error_rate",
        "pre_a_avg_rally_shots",
        "pre_b_avg_rally_shots",
    ]:
        features[column] = 0
    features_path = tmp_path / "features.parquet"
    output_path = tmp_path / "qwen.jsonl.gz"
    features.to_parquet(features_path, index=False)

    metadata = build_qwen_match_dataset(features_path, output_path)

    assert metadata["rows"] == 1


def test_build_qwen_chronological_splits_keeps_future_matches_out_of_train(tmp_path):
    features = pd.DataFrame(
        [
            _qwen_feature_row("train", 2017),
            _qwen_feature_row("validation", 2018),
            _qwen_feature_row("test", 2020),
        ]
    )
    features_path = tmp_path / "features.parquet"
    features.to_parquet(features_path, index=False)

    metadata = build_qwen_chronological_splits(
        features_path, tmp_path, validation_year=2018, test_year=2020
    )

    assert metadata["artifacts"]["train"]["rows"] == 1
    assert metadata["artifacts"]["validation"]["rows"] == 1
    assert metadata["artifacts"]["test"]["rows"] == 1
    with gzip.open(tmp_path / "qwen_match_summaries_train.jsonl.gz", "rt") as handle:
        train_example = json.loads(handle.readline())
    assert train_example["metadata"]["match_id"] == "train"


def _qwen_feature_row(match_id: str, year: int) -> dict[str, object]:
    row = {
        "match_id": match_id,
        "match_date": pd.Timestamp(f"{year}-01-01"),
        "year": year,
        "winner_is_a": 1,
        "target_total_points": 100,
        "pre_a_matches": 10,
        "pre_b_matches": 10,
    }
    for column in [
        "tournament",
        "round",
        "surface",
        "player_a_name",
        "player_b_name",
        "player_a_age",
        "player_b_age",
        "player_a_height",
        "player_b_height",
        "pre_a_win_rate",
        "pre_b_win_rate",
        "pre_a_surface_win_rate",
        "pre_b_surface_win_rate",
        "pre_a_elo",
        "pre_b_elo",
        "pre_a_serve_win_rate",
        "pre_b_serve_win_rate",
        "pre_a_return_win_rate",
        "pre_b_return_win_rate",
        "pre_a_first_serve_in_rate",
        "pre_b_first_serve_in_rate",
        "pre_a_winner_rate",
        "pre_b_winner_rate",
        "pre_a_unforced_error_rate",
        "pre_b_unforced_error_rate",
        "pre_a_avg_rally_shots",
        "pre_b_avg_rally_shots",
    ]:
        row[column] = 0
    return row
