import gzip
import json

import pandas as pd

from src.lm_dataset import build_point_examples, select_point_rows


def test_build_point_examples_writes_jsonl_and_manifest(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    pd.DataFrame(
        {
            "match_id": ["m1"],
            "tour": ["m"],
            "point_era": ["2020s"],
            "point_number": [1],
            "player_1_sets": [0],
            "player_2_sets": [0],
            "player_1_games": [0],
            "player_2_games": [0],
            "game_score_before_point": ["0-0"],
            "server_player_number": [1],
            "point_winner_player_number": [1],
            "point_description": ["5*"],
            "1st": ["5*"],
            "2nd": [""],
            "Notes": [""],
        }
    ).to_parquet(dataset_dir / "points.parquet", index=False)
    pd.DataFrame(
        {
            "match_id": ["m1"],
            "match_date": pd.to_datetime(["2026-01-01"]),
            "player_1_name": ["A"],
            "player_2_name": ["B"],
            "tournament": ["Test"],
            "round": ["F"],
            "surface": ["Hard"],
        }
    ).to_parquet(dataset_dir / "matches.parquet", index=False)
    (dataset_dir / "manifest.json").write_text("{}")

    output = dataset_dir / "examples.jsonl.gz"
    rows = build_point_examples(dataset_dir, output, limit=None, start_year=None)

    assert rows == 1
    with gzip.open(output, "rt", encoding="utf-8") as handle:
        example = json.loads(handle.readline())
    assert example["decoded_point_text"]
    assert example["charting_code"]["joined"] == "5*"

    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    assert manifest["auxiliary_artifacts"][0]["name"] == "lm_point_examples"
    assert manifest["auxiliary_artifacts"][0]["selection"] == "chronological"


def test_select_point_rows_timeline_stride_covers_full_sorted_range():
    frame = pd.DataFrame(
        {
            "match_date": pd.date_range("2020-01-01", periods=10),
            "match_id": [f"m{i}" for i in range(10)],
            "point_number": list(range(10)),
        }
    )

    selected = select_point_rows(frame, limit=4, selection="timeline_stride")

    assert selected["point_number"].tolist() == [0, 3, 6, 9]
