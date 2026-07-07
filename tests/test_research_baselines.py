import pandas as pd

from src.research_baselines import evaluate_feature_sets


def test_evaluate_feature_sets_runs_chronological_baselines():
    rows = []
    for idx in range(40):
        year = 2018 if idx < 25 else 2021
        rows.append(
            {
                "match_id": f"m{idx}",
                "match_date": pd.Timestamp(f"{year}-01-01"),
                "year": year,
                "tour": "m",
                "round": "R32",
                "surface_encoded": idx % 3,
                "winner_is_a": idx % 2,
                "target_total_points": 100 + idx,
                "player_a_age": 25,
                "player_b_age": 26,
                "age_diff": -1,
                "player_a_height": 180,
                "player_b_height": 185,
                "height_diff": -5,
                "player_a_hand": 0,
                "player_b_hand": 1,
                "same_country": 0,
                "pre_a_matches": idx,
                "pre_b_matches": idx + 1,
                "pre_a_win_rate": 0.5,
                "pre_b_win_rate": 0.4,
                "pre_a_surface_matches": idx // 2,
                "pre_b_surface_matches": idx // 3,
                "pre_a_surface_win_rate": 0.5,
                "pre_b_surface_win_rate": 0.4,
                "pre_a_elo": 1500 + idx,
                "pre_b_elo": 1500 - idx,
                "pre_diff_matches": -1,
                "pre_diff_win_rate": 0.1,
                "pre_diff_surface_win_rate": 0.1,
                "pre_diff_elo": idx * 2,
                "pre_a_serve_win_rate": 0.6,
                "pre_b_serve_win_rate": 0.5,
                "pre_diff_serve_win_rate": 0.1,
            }
        )

    results = evaluate_feature_sets(pd.DataFrame(rows), test_year=2020)

    assert results["split"]["train_rows"] == 25
    assert results["split"]["test_rows"] == 15
    assert "structured" in results["evaluations"]
    assert "structured_plus_points" in results["evaluations"]
    assert results["evaluations"]["structured"]["winner"]["accuracy"] >= 0
