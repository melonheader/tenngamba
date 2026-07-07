from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

from src.point_decode import decode_point_fields


def build_point_examples(
    dataset_dir: Path,
    output_path: Path,
    limit: int | None = None,
    start_year: int | None = 2000,
    selection: str = "chronological",
) -> int:
    points = pd.read_parquet(dataset_dir / "points.parquet")
    matches = pd.read_parquet(
        dataset_dir / "matches.parquet",
        columns=[
            "match_id",
            "match_date",
            "player_1_name",
            "player_2_name",
            "tournament",
            "round",
            "surface",
        ],
    )
    frame = points.merge(matches, on="match_id", how="left")
    if start_year is not None:
        frame = frame[frame["match_date"].dt.year >= start_year]
    frame = frame[frame.apply(_has_rich_charting_code, axis=1)]
    frame = frame.sort_values(["match_date", "match_id", "point_number"])
    frame = select_point_rows(frame, limit, selection)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if output_path.suffix == ".gz" else open
    with opener(output_path, "wt", encoding="utf-8") as handle:
        for _, row in frame.iterrows():
            decoded = decode_point_fields(row.get("1st"), row.get("2nd"), row.get("Notes"))
            example = {
                "task": "decode_tennis_point",
                "match_id": row.get("match_id"),
                "match_date": _json_value(row.get("match_date")),
                "tournament": _json_value(row.get("tournament")),
                "round": _json_value(row.get("round")),
                "surface": _json_value(row.get("surface")),
                "player_1_name": _json_value(row.get("player_1_name")),
                "player_2_name": _json_value(row.get("player_2_name")),
                "point_number": _json_value(row.get("point_number")),
                "score_state": {
                    "sets": [
                        _json_value(row.get("player_1_sets")),
                        _json_value(row.get("player_2_sets")),
                    ],
                    "games": [
                        _json_value(row.get("player_1_games")),
                        _json_value(row.get("player_2_games")),
                    ],
                    "point_score": _json_value(row.get("game_score_before_point")),
                },
                "server_player_number": _json_value(row.get("server_player_number")),
                "point_winner_player_number": _json_value(
                    row.get("point_winner_player_number")
                ),
                "charting_code": {
                    "first": _json_value(row.get("1st")),
                    "second": _json_value(row.get("2nd")),
                    "notes": _json_value(row.get("Notes")),
                    "joined": _json_value(row.get("point_code", row.get("point_description"))),
                },
                "decoded_point_text": decoded.text,
                "decoded_events": decoded.events,
            }
            handle.write(json.dumps(example, ensure_ascii=True) + "\n")

    update_manifest(dataset_dir, output_path, len(frame), limit, start_year, selection)
    return len(frame)


def select_point_rows(
    frame: pd.DataFrame, limit: int | None, selection: str = "chronological"
) -> pd.DataFrame:
    if limit is None or len(frame) <= limit:
        return frame
    if selection == "chronological":
        return frame.head(limit)
    if selection == "timeline_stride":
        if limit <= 0:
            return frame.iloc[0:0]
        if limit == 1:
            return frame.head(1)
        positions = sorted(
            {round(idx * (len(frame) - 1) / (limit - 1)) for idx in range(limit)}
        )
        return frame.iloc[positions].sort_values(["match_date", "match_id", "point_number"])
    raise ValueError(f"Unknown point row selection strategy: {selection}")


def update_manifest(
    dataset_dir: Path,
    output_path: Path,
    rows: int,
    limit: int | None,
    start_year: int | None,
    selection: str,
) -> None:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    auxiliary = manifest.setdefault("auxiliary_artifacts", [])
    auxiliary = [item for item in auxiliary if item.get("name") != "lm_point_examples"]
    auxiliary.append(
        {
            "name": "lm_point_examples",
            "path": str(output_path),
            "format": "jsonl.gz" if output_path.suffix == ".gz" else "jsonl",
            "rows": rows,
            "limit": limit,
            "start_year": start_year,
            "selection": selection,
            "description": "LM-ready decoded point examples generated from points.parquet.",
        }
    )
    manifest["auxiliary_artifacts"] = auxiliary
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def _json_value(value: object) -> object:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _has_rich_charting_code(row: pd.Series) -> bool:
    first = "" if pd.isna(row.get("1st")) else str(row.get("1st")).strip()
    second = "" if pd.isna(row.get("2nd")) else str(row.get("2nd")).strip()
    code = first + second
    if not code:
        return False
    return any(char in "0456c" for char in code[:3])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build LM-ready examples from tennis data.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/datasets/tis_dataset"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/datasets/tis_dataset/lm_point_examples.jsonl.gz"),
    )
    parser.add_argument("--limit", type=int, default=25000)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument(
        "--selection",
        choices=["chronological", "timeline_stride"],
        default="chronological",
        help="How to select rows when --limit is smaller than the available point set.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    limit = None if args.limit <= 0 else args.limit
    start_year = None if args.start_year <= 0 else args.start_year
    rows = build_point_examples(
        args.dataset_dir, args.output, limit, start_year, args.selection
    )
    print(json.dumps({"output": str(args.output), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
