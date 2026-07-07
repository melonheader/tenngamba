import json

from src.qwen_features import build_qwen_prediction_features, eval_to_features


def test_eval_to_features_extracts_predictions(tmp_path):
    report = {
        "predictions": [
            {
                "match_id": "m1",
                "target": {"winner_is_player_a": 1, "total_points": 100},
                "prediction": {"winner_is_player_a": 0, "total_points": 110},
                "winner_logprob_scores": {
                    "logprob_0": -1.2,
                    "logprob_1": -0.4,
                    "margin_1_minus_0": 0.8,
                    "probability_1": 0.69,
                },
            },
            {
                "match_id": "m2",
                "target": {"winner_is_player_a": 0, "total_points": 90},
                "prediction": None,
            },
        ]
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(report))

    frame = eval_to_features(path, "validation")

    assert frame["match_id"].tolist() == ["m1", "m2"]
    assert frame["qwen_split"].tolist() == ["validation", "validation"]
    assert frame["qwen_parse_ok"].tolist() == [True, False]
    assert frame["qwen_pred_winner_is_a"].tolist()[0] == 0.0
    assert frame["qwen_winner_probability"].tolist()[0] == 0.69


def test_build_qwen_prediction_features_writes_parquet_and_manifest(tmp_path):
    report = {
        "predictions": [
            {
                "match_id": "m1",
                "target": {"winner_is_player_a": 1, "total_points": 100},
                "prediction": {"winner_is_player_a": 1, "total_points": 101},
            }
        ]
    }
    validation = tmp_path / "validation.json"
    test = tmp_path / "test.json"
    validation.write_text(json.dumps(report))
    test.write_text(json.dumps(report))
    output = tmp_path / "qwen.parquet"

    metadata = build_qwen_prediction_features(validation, test, output)

    assert metadata["rows"] == 2
    assert output.exists()
    assert (tmp_path / "qwen_prediction_feature_manifest.json").exists()
