import numpy as np
import pandas as pd

from src.research_fusion import (
    calibrate_text_history_signal,
    evaluate_fusion,
    event_embedding_feature_names,
    qwen_prediction_available,
    qwen_prediction_signal,
    qwen_prediction_signals,
    snapshot_calibrated_prediction_signal,
    snapshot_prediction_available,
    snapshot_prediction_features,
    snapshot_prediction_signal,
    text_history_embedding_features,
    text_history_embedding_signals,
    text_history_auxiliary_signals,
    text_history_prediction_available,
    text_history_prediction_features,
    text_history_prediction_signal,
)


def test_evaluate_fusion_runs_three_way_chronological_split():
    rows = []
    for idx in range(60):
        if idx < 30:
            year = 2017
        elif idx < 45:
            year = 2019
        else:
            year = 2021
        rows.append(
            {
                "match_id": f"m{idx}",
                "match_date": pd.Timestamp(f"{year}-01-01"),
                "year": year,
                "tour": "m",
                "round": "R32",
                "surface_encoded": idx % 3,
                "winner_is_a": idx % 2,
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
                "event_diff_emb_0": float(idx),
                "event_a_count": idx,
                "event_b_count": idx + 1,
                "qwen_pred_winner_is_a": idx % 2,
                "text_history_winner_probability": 0.75 if idx % 2 else 0.25,
                "text_history_base_winner_probability": 0.70 if idx % 2 else 0.30,
                "text_history_sparse_winner_probability": 0.65 if idx % 2 else 0.35,
                "text_history_sparse_winner_gate": 0.4 if idx % 3 == 0 else 0.0,
                "text_history_cold_start_gate_a": 0.6 if idx % 4 == 0 else 0.0,
                "text_history_cold_start_gate_b": 0.5 if idx % 5 == 0 else 0.0,
                "text_history_embedding_cosine": 0.9 if idx % 2 else 0.1,
                "text_history_embedding_diff_0": float(idx % 4),
            }
        )

    results = evaluate_fusion(pd.DataFrame(rows), validation_year=2018, test_year=2020)

    assert results["split"]["train_rows"] == 30
    assert results["split"]["validation_rows"] == 15
    assert results["split"]["test_rows"] == 15
    assert "structured_plus_points_plus_event_embeddings" in results["models"]
    assert "qwen_lora_covered_rows" in results["models"]
    assert "text_history_cross_encoder" in results["models"]
    assert "qwen_predicted_winner_probability" in results["calibrator"]["inputs"]
    assert "text_history_winner_probability" in results["calibrator"]["inputs"]
    assert "text_history_base_winner_probability" in results["calibrator"]["inputs"]
    assert "text_history_platt_calibrated_probability" in results["calibrator"]["inputs"]
    assert "text_history_sparse_winner_gate" in results["calibrator"]["inputs"]
    assert "text_history_cold_start_gate_a" in results["calibrator"]["inputs"]
    assert "text_history_embedding_cosine" in results["calibrator"]["inputs"]
    assert "text_history_embedding_diff_0" in results["calibrator"]["inputs"]
    assert "text_history_platt_calibrated" in results["models"]
    assert "logistic_calibrated_fusion" in results["models"]


def test_event_embedding_feature_names_finds_diff_and_counts_only():
    frame = pd.DataFrame(
        {
            "event_a_emb_0": [1.0],
            "event_b_emb_0": [1.0],
            "event_diff_emb_0": [0.0],
            "event_a_count": [1],
            "event_b_count": [2],
        }
    )
    assert event_embedding_feature_names(frame) == [
        "event_diff_emb_0",
        "event_a_count",
        "event_b_count",
    ]


def test_qwen_prediction_signal_requires_complete_predictions():
    assert qwen_prediction_signal(pd.DataFrame({"other": [1]})) is None
    assert qwen_prediction_signal(pd.DataFrame({"qwen_pred_winner_is_a": [None]})) is None
    signal = qwen_prediction_signal(pd.DataFrame({"qwen_pred_winner_is_a": [0, 1]}))
    assert signal.tolist() == [0.0, 1.0]
    missing_signal = qwen_prediction_signal(
        pd.DataFrame({"qwen_pred_winner_is_a": [1, None]})
    )
    assert missing_signal.tolist() == [1.0, 0.5]
    probability_signal = qwen_prediction_signal(
        pd.DataFrame(
            {
                "qwen_pred_winner_is_a": [0, 1],
                "qwen_winner_probability": [0.25, 0.75],
            }
        )
    )
    assert probability_signal.tolist() == [0.25, 0.75]
    low_coverage_probability_signal = qwen_prediction_signal(
        pd.DataFrame(
            {
                "qwen_pred_winner_is_a": [0, 1],
                "qwen_winner_probability": [0.25, None],
            }
        )
    )
    assert low_coverage_probability_signal.tolist() == [0.0, 1.0]


def test_qwen_prediction_available_marks_non_missing_predictions():
    mask = qwen_prediction_available(pd.DataFrame({"qwen_pred_winner_is_a": [1, None]}))
    assert mask.tolist() == [True, False]
    probability_mask = qwen_prediction_available(
        pd.DataFrame(
            {
                "qwen_pred_winner_is_a": [1, 1],
                "qwen_winner_probability": [0.6, 0.7],
            }
        )
    )
    assert probability_mask.tolist() == [True, True]
    empty_probability_mask = qwen_prediction_available(
        pd.DataFrame(
            {
                "qwen_pred_winner_is_a": [1, None],
                "qwen_winner_probability": [None, None],
            }
        )
    )
    assert empty_probability_mask.tolist() == [True, False]
    low_coverage_probability_mask = qwen_prediction_available(
        pd.DataFrame(
            {
                "qwen_pred_winner_is_a": [1, None],
                "qwen_winner_probability": [0.6, None],
            }
        )
    )
    assert low_coverage_probability_mask.tolist() == [True, False]


def test_qwen_prediction_signals_use_same_source_for_validation_and_test():
    validation = pd.DataFrame(
        {
            "qwen_pred_winner_is_a": [0, 1],
            "qwen_winner_probability": [0.2, 0.8],
        }
    )
    unscored_test = pd.DataFrame(
        {
            "qwen_pred_winner_is_a": [1, 0],
            "qwen_winner_probability": [None, None],
        }
    )
    val_signal, test_signal, source = qwen_prediction_signals(validation, unscored_test)
    assert source == "hard_label"
    assert val_signal.tolist() == [0.0, 1.0]
    assert test_signal.tolist() == [1.0, 0.0]

    scored_test = pd.DataFrame(
        {
            "qwen_pred_winner_is_a": [1, 0],
            "qwen_winner_probability": [0.7, 0.3],
        }
    )
    val_signal, test_signal, source = qwen_prediction_signals(validation, scored_test)
    assert source == "probability"
    assert val_signal.tolist() == [0.2, 0.8]
    assert test_signal.tolist() == [0.7, 0.3]


def test_qwen_probability_coverage_is_measured_within_qwen_available_rows():
    validation = pd.DataFrame(
        {
            "qwen_pred_winner_is_a": [0, 1, None, None],
            "qwen_winner_probability": [0.2, 0.8, None, None],
        }
    )
    mostly_scored_test = pd.DataFrame(
        {
            "qwen_pred_winner_is_a": [1, 0, 1, None, None],
            "qwen_winner_probability": [0.7, 0.3, 0.6, None, None],
        }
    )
    val_signal, test_signal, source = qwen_prediction_signals(
        validation, mostly_scored_test
    )
    assert source == "probability"
    assert val_signal.tolist() == [0.2, 0.8, 0.5, 0.5]
    assert test_signal.tolist() == [0.7, 0.3, 0.6, 0.5, 0.5]

    underscored_test = mostly_scored_test.copy()
    underscored_test.loc[2, "qwen_winner_probability"] = None
    val_signal, test_signal, source = qwen_prediction_signals(validation, underscored_test)
    assert source == "hard_label"
    assert val_signal.tolist() == [0.0, 1.0, 0.5, 0.5]
    assert test_signal.tolist() == [1.0, 0.0, 1.0, 0.5, 0.5]


def test_text_history_prediction_signal_uses_probability_column():
    assert text_history_prediction_signal(pd.DataFrame({"other": [1]})) is None
    assert (
        text_history_prediction_signal(
            pd.DataFrame({"text_history_winner_probability": [None]})
        )
        is None
    )
    signal = text_history_prediction_signal(
        pd.DataFrame({"text_history_winner_probability": [0.2, None, 0.8]})
    )
    assert signal.tolist() == [0.2, 0.5, 0.8]


def test_text_history_prediction_features_preserves_optional_diagnostics():
    features = text_history_prediction_features(
        pd.DataFrame(
            {
                "match_id": ["m1"],
                "winner_probability": [0.6],
                "base_winner_probability": [0.55],
                "sparse_winner_probability": [0.65],
                "sparse_winner_gate": [0.25],
                "cold_start_gate_a": [0.75],
                "cold_start_gate_b": [0.0],
                "ignored": [123],
            }
        )
    )

    assert features.to_dict(orient="records") == [
        {
            "match_id": "m1",
            "text_history_winner_probability": 0.6,
            "text_history_base_winner_probability": 0.55,
            "text_history_sparse_winner_probability": 0.65,
            "text_history_sparse_winner_gate": 0.25,
            "text_history_cold_start_gate_a": 0.75,
            "text_history_cold_start_gate_b": 0.0,
        }
    ]


def test_snapshot_prediction_features_and_signals_use_probability_columns():
    features = snapshot_prediction_features(
        pd.DataFrame(
            {
                "match_id": ["m1", "m2", "m3"],
                "winner_probability": [0.6, None, 0.8],
                "calibrated_winner_probability": [0.55, None, 0.75],
                "ignored": [1, 2, 3],
            }
        )
    )

    assert features.columns.tolist() == [
        "match_id",
        "snapshot_winner_probability",
        "snapshot_calibrated_winner_probability",
    ]
    assert snapshot_prediction_signal(features).tolist() == [0.6, 0.5, 0.8]
    assert snapshot_calibrated_prediction_signal(features).tolist() == [0.55, 0.5, 0.75]
    assert snapshot_prediction_available(features).tolist() == [True, False, True]


def test_text_history_auxiliary_signals_use_optional_probabilities_and_gates():
    validation = pd.DataFrame(
        {
            "text_history_base_winner_probability": [0.2, None],
            "text_history_sparse_winner_probability": [0.3, 0.7],
            "text_history_sparse_winner_gate": [0.0, 0.8],
            "text_history_cold_start_gate_a": [None, 0.4],
        }
    )
    test = pd.DataFrame(
        {
            "text_history_base_winner_probability": [0.6],
            "text_history_sparse_winner_probability": [None],
            "text_history_sparse_winner_gate": [0.5],
            "text_history_cold_start_gate_a": [0.1],
        }
    )

    validation_parts, test_parts, names = text_history_auxiliary_signals(validation, test)

    assert names == [
        "text_history_base_winner_probability",
        "text_history_sparse_winner_probability",
        "text_history_sparse_winner_gate",
        "text_history_cold_start_gate_a",
    ]
    assert [part.tolist() for part in validation_parts] == [
        [0.2, 0.5],
        [0.3, 0.7],
        [0.0, 0.8],
        [0.0, 0.4],
    ]
    assert [part.tolist() for part in test_parts] == [[0.6], [0.5], [0.5], [0.1]]


def test_text_history_embedding_features_builds_match_geometry():
    features = text_history_embedding_features(
        pd.DataFrame(
            {
                "match_id": ["m1", "m1", "m2", "m2"],
                "player_side": ["a", "b", "a", "b"],
                "emb_0": [1.0, 0.0, 1.0, 1.0],
                "emb_1": [0.0, 1.0, 1.0, 1.0],
            }
        )
    ).sort_values("match_id")

    first = features.iloc[0]
    second = features.iloc[1]

    assert first["match_id"] == "m1"
    assert np.isclose(first["text_history_embedding_cosine"], 0.0)
    assert np.isclose(first["text_history_embedding_l2"], np.sqrt(2.0))
    assert np.isclose(first["text_history_embedding_abs_diff_mean"], 1.0)
    assert np.isclose(first["text_history_embedding_product_mean"], 0.0)
    assert second["match_id"] == "m2"
    assert np.isclose(second["text_history_embedding_cosine"], 1.0)
    assert np.isclose(second["text_history_embedding_l2"], 0.0)
    assert np.isclose(second["text_history_embedding_product_mean"], 1.0)


def test_text_history_embedding_signals_use_embedding_prefixed_columns_only():
    validation = pd.DataFrame(
        {
            "text_history_embedding_cosine": [0.1, None],
            "text_history_embedding_diff_0": [-1.0, 2.0],
            "text_history_winner_probability": [0.2, 0.8],
        }
    )
    test = pd.DataFrame(
        {
            "text_history_embedding_cosine": [0.3],
            "text_history_embedding_diff_0": [4.0],
        }
    )

    validation_parts, test_parts, names = text_history_embedding_signals(validation, test)

    assert names == ["text_history_embedding_cosine", "text_history_embedding_diff_0"]
    assert [part.tolist() for part in validation_parts] == [[0.1, 0.0], [-1.0, 2.0]]
    assert [part.tolist() for part in test_parts] == [[0.3], [4.0]]


def test_calibrate_text_history_signal_fits_validation_mapping():
    validation_signal = np.array([0.1, 0.2, 0.8, 0.9])
    test_signal = np.array([0.2, 0.8])
    validation_labels = pd.Series([0, 0, 1, 1])

    calibrated_validation, calibrated_test = calibrate_text_history_signal(
        validation_signal, validation_labels, test_signal
    )

    assert calibrated_validation[0] < calibrated_validation[-1]
    assert calibrated_test[0] < calibrated_test[1]
    assert ((calibrated_test > 0.0) & (calibrated_test < 1.0)).all()


def test_text_history_prediction_available_marks_non_missing_probabilities():
    mask = text_history_prediction_available(
        pd.DataFrame({"text_history_winner_probability": [0.6, None]})
    )
    assert mask.tolist() == [True, False]
