import pandas as pd

from src.research_ablation import evaluate_slices, history_depth_bucket, round_bucket


def test_round_bucket_groups_late_and_early_rounds():
    assert round_bucket("F") == "F"
    assert round_bucket("SF") == "SF"
    assert round_bucket("QF") == "QF"
    assert round_bucket("R32") == "early_round"
    assert round_bucket("Q1") == "qualifying"


def test_history_depth_bucket_uses_less_experienced_player():
    frame = pd.DataFrame(
        {
            "pre_a_matches": [0, 2, 8, 20, 50],
            "pre_b_matches": [10, 3, 30, 25, 60],
        }
    )

    assert history_depth_bucket(frame).tolist() == ["none", "1-2", "3-9", "10-24", "25+"]


def test_evaluate_slices_reports_metrics_for_probability_columns():
    predictions = pd.DataFrame(
        {
            "surface": ["Hard", "Hard", "Clay", "Clay"],
            "winner_is_a": [1, 0, 1, 0],
            "structured_probability": [0.8, 0.3, 0.6, 0.4],
            "average_fusion_probability": [0.9, 0.2, 0.7, 0.2],
        }
    )

    report = evaluate_slices(predictions, "surface", min_rows=2)

    assert report["Hard"]["rows"] == 2
    assert report["Hard"]["models"]["structured"]["accuracy"] == 1.0
    assert report["Clay"]["models"]["average_fusion"]["accuracy"] == 1.0
