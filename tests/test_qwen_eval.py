import json

import pytest

from src.qwen_eval import (
    chunked,
    evaluate_parsed_predictions,
    merge_scored_reports,
    parse_json_prediction,
    scored_chunk_paths_from_dir,
    score_existing_report_chunks,
)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(str(text).split()) or 1))}


def test_parse_json_prediction_extracts_embedded_json():
    parsed = parse_json_prediction(
        'The answer is {"winner_is_player_a": 1, "total_points": 142.0}.'
    )

    assert parsed == {"winner_is_player_a": 1, "total_points": 142.0}


def test_parse_json_prediction_returns_none_without_required_fields():
    assert parse_json_prediction('{"note": "not a prediction"}') is None


def test_evaluate_parsed_predictions_reports_parse_rate_and_metrics():
    rows = [
        {
            "target": {"winner_is_player_a": 1, "total_points": 100},
            "prediction": {"winner_is_player_a": 1, "total_points": 110},
            "winner_logprob_scores": {"probability_1": 0.8},
        },
        {
            "target": {"winner_is_player_a": 0, "total_points": 90},
            "prediction": None,
        },
    ]

    metrics = evaluate_parsed_predictions(rows)

    assert metrics["parse_rate"] == 0.5
    assert metrics["winner_accuracy"] == 1.0
    assert metrics["total_points_mae"] == 10.0
    assert metrics["winner_probability_rows"] == 1.0
    assert metrics["winner_probability_accuracy"] == 1.0


def test_chunked_splits_items_and_rejects_invalid_batch_size():
    assert chunked([{"id": 1}, {"id": 2}, {"id": 3}], 2) == [
        [{"id": 1}, {"id": 2}],
        [{"id": 3}],
    ]
    with pytest.raises(ValueError, match="batch_size"):
        chunked([], 0)


def test_merge_scored_reports_preserves_base_rows_and_reports_coverage(tmp_path):
    base = {
        "predictions": [
            {
                "match_id": "m1",
                "target": {"winner_is_player_a": 1},
                "prediction": {"winner_is_player_a": 1},
            },
            {
                "match_id": "m2",
                "target": {"winner_is_player_a": 0},
                "prediction": {"winner_is_player_a": 1},
            },
        ]
    }
    chunk = {
        "predictions": [
            {
                "match_id": "m2",
                "target": {"winner_is_player_a": 0},
                "prediction": {"winner_is_player_a": 1},
                "winner_logprob_scores": {"probability_1": 0.4},
            }
        ]
    }
    base_path = tmp_path / "base.json"
    chunk_path = tmp_path / "chunk.json"
    output_path = tmp_path / "merged.json"
    base_path.write_text(json.dumps(base))
    chunk_path.write_text(json.dumps(chunk))

    merged = merge_scored_reports(base_path, [chunk_path], output_path)

    assert output_path.exists()
    assert merged["rows"] == 2
    assert merged["score_coverage"]["winner_logprob_scored_rows"] == 1.0
    assert merged["score_coverage"]["winner_logprob_coverage"] == 0.5
    assert merged["predictions"][1]["winner_logprob_scores"]["probability_1"] == 0.4


def test_scored_chunk_paths_from_dir_returns_only_chunk_jsons(tmp_path):
    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir()
    first = chunk_dir / "scored_000000_000064.json"
    second = chunk_dir / "scored_000064_000128.json"
    first.write_text("{}")
    second.write_text("{}")
    (chunk_dir / "chunk_manifest.json").write_text("{}")
    (chunk_dir / "notes.txt").write_text("ignore me")

    assert scored_chunk_paths_from_dir(chunk_dir) == [first, second]


def test_score_existing_report_chunks_writes_and_skips_chunks(tmp_path, monkeypatch):
    examples = [
        {"metadata": {"match_id": f"m{idx}"}, "messages": []}
        for idx in range(3)
    ]
    base = {
        "predictions": [
            {
                "match_id": f"m{idx}",
                "target": {"winner_is_player_a": idx % 2},
                "prediction": {"winner_is_player_a": idx % 2},
            }
            for idx in range(3)
        ]
    }
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base))

    monkeypatch.setattr("src.qwen_eval.read_qwen_examples", lambda path, limit: examples)
    monkeypatch.setattr(
        "src.qwen_eval.load_qwen_adapter", lambda path: (FakeTokenizer(), "model", "cpu")
    )
    monkeypatch.setattr("src.qwen_eval.format_generation_prompt", lambda example, tokenizer: "prompt")
    monkeypatch.setattr(
        "src.qwen_eval.score_winner_options_batch",
        lambda model, tokenizer, prompts, device: [
            {"probability_1": 0.25 + idx * 0.1} for idx, _ in enumerate(prompts)
        ],
    )

    chunk_dir = tmp_path / "chunks"
    manifest = score_existing_report_chunks(
        tmp_path / "adapter",
        tmp_path / "examples.jsonl.gz",
        base_path,
        chunk_dir,
        chunk_size=2,
        batch_size=2,
        max_chunks=1,
    )
    second_manifest = score_existing_report_chunks(
        tmp_path / "adapter",
        tmp_path / "examples.jsonl.gz",
        base_path,
        chunk_dir,
        chunk_size=2,
        batch_size=2,
        max_chunks=1,
    )

    assert len(manifest["written"]) == 1
    assert len(second_manifest["skipped"]) == 1
    chunk = json.loads((chunk_dir / "scored_000000_000002.json").read_text())
    assert chunk["chunk"]["start_offset"] == 0
    assert chunk["score_coverage"]["winner_logprob_coverage"] == 1.0
