import pandas as pd

from src.research_features import (
    build_player_meta,
    build_time_safe_features,
    summarize_match_points,
)


def test_summarize_match_points_counts_basic_serve_and_return_stats():
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "player_1_name": ["A", "A"],
            "player_2_name": ["B", "B"],
        }
    )
    points = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "server_player_number": [1, 2],
            "point_winner_player_number": [1, 1],
            "1st": ["5*", "4n"],
            "2nd": ["", "4b27f3s2f+1f2n@"],
        }
    )

    summary = summarize_match_points(matches, points)["m1"]

    assert summary["A"]["serve_points"] == 1
    assert summary["A"]["total_points"] == 2
    assert summary["B"]["total_points"] == 2
    assert summary["A"]["serve_points_won"] == 1
    assert summary["A"]["return_points_won"] == 1
    assert summary["A"]["aces_or_unreturnables"] == 1
    assert summary["B"]["first_serve_faults"] == 1
    assert summary["B"]["unforced_errors"] == 1


def test_build_player_meta_prefers_profile_hand():
    players = pd.DataFrame(
        {
            "player_name": ["A"],
            "profile_hand": ["L"],
            "charting_hand": ["R"],
            "birth_year": [2000],
            "ht": [180],
            "country": ["USA"],
        }
    )
    assert build_player_meta(players)["A"]["hand"] == "L"


def test_build_time_safe_features_does_not_use_current_match_history(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "winner_name": ["A", "B"],
            "loser_name": ["B", "A"],
            "player_1_name": ["A", "A"],
            "player_2_name": ["B", "B"],
            "surface": ["Hard", "Hard"],
            "match_complexity_points": [2, 2],
            "tour": ["m", "m"],
            "tournament": ["T", "T"],
            "round": ["R1", "R2"],
        }
    ).to_parquet(dataset_dir / "matches.parquet", index=False)
    pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2"],
            "server_player_number": [1, 2, 1, 2],
            "point_winner_player_number": [1, 1, 2, 2],
            "1st": ["5*", "4f#", "4n", "5*"],
            "2nd": ["", "", "4f2n@", ""],
        }
    ).to_parquet(dataset_dir / "points.parquet", index=False)
    pd.DataFrame(
        {
            "player_name": ["A", "B"],
            "profile_hand": ["R", "L"],
            "charting_hand": ["R", "L"],
            "birth_year": [2000, 2001],
            "ht": [180, 175],
            "country": ["USA", "FRA"],
        }
    ).to_parquet(dataset_dir / "players.parquet", index=False)

    features = build_time_safe_features(dataset_dir)

    first = features.iloc[0]
    second = features.iloc[1]
    assert first["pre_a_matches"] == 0
    assert first["pre_b_matches"] == 0
    assert second["pre_a_matches"] == 1
    assert second["pre_b_matches"] == 1
    assert second["pre_a_serve_win_rate"] > 0
