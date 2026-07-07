from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd


def build_qwen_match_dataset(
    features_path: Path,
    output_path: Path,
    limit: int | None = None,
    start_year: int | None = 2000,
    min_prior_matches: int = 3,
) -> dict[str, object]:
    features = _eligible_qwen_features(features_path, start_year, min_prior_matches)
    if limit is not None:
        features = features.tail(limit)
    write_qwen_examples(features, output_path)

    metadata = {
        "name": "qwen_match_summaries",
        "path": str(output_path),
        "rows": int(len(features)),
        "format": "jsonl.gz" if output_path.suffix == ".gz" else "jsonl",
        "description": "Qwen chat-format match-summary examples using leakage-safe pre-match features.",
    }
    (output_path.parent / "qwen_dataset_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def build_qwen_chronological_splits(
    features_path: Path,
    output_dir: Path,
    start_year: int | None = 2000,
    min_prior_matches: int = 3,
    validation_year: int = 2018,
    test_year: int = 2020,
) -> dict[str, object]:
    features = _eligible_qwen_features(features_path, start_year, min_prior_matches)
    splits = {
        "train": features[features["year"] < validation_year],
        "validation": features[
            (features["year"] >= validation_year) & (features["year"] < test_year)
        ],
        "test": features[features["year"] >= test_year],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for split_name, split_frame in splits.items():
        path = output_dir / f"qwen_match_summaries_{split_name}.jsonl.gz"
        write_qwen_examples(split_frame, path)
        artifacts[split_name] = {
            "path": str(path),
            "rows": int(len(split_frame)),
            "min_year": int(split_frame["year"].min()) if not split_frame.empty else None,
            "max_year": int(split_frame["year"].max()) if not split_frame.empty else None,
        }

    metadata = {
        "name": "qwen_match_summary_splits",
        "format": "jsonl.gz",
        "validation_year": validation_year,
        "test_year": test_year,
        "start_year": start_year,
        "min_prior_matches": min_prior_matches,
        "artifacts": artifacts,
        "description": "Chronological Qwen match-summary splits using leakage-safe pre-match features.",
    }
    (output_dir / "qwen_split_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def _eligible_qwen_features(
    features_path: Path, start_year: int | None, min_prior_matches: int
) -> pd.DataFrame:
    features = pd.read_parquet(features_path).sort_values(["match_date", "match_id"])
    if start_year is not None:
        features = features[features["year"] >= start_year]
    return features[
        (features["pre_a_matches"] >= min_prior_matches)
        & (features["pre_b_matches"] >= min_prior_matches)
    ]


def write_qwen_examples(features: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if output_path.suffix == ".gz" else open
    with opener(output_path, "wt", encoding="utf-8") as handle:
        for _, row in features.iterrows():
            handle.write(json.dumps(qwen_example(row), ensure_ascii=True) + "\n")


def qwen_example(row: pd.Series) -> dict[str, object]:
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a tennis match prediction model. Use only the "
                    "pre-match player histories and match context provided."
                ),
            },
            {"role": "user", "content": render_match_prompt(row)},
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "winner_is_player_a": int(row["winner_is_a"]),
                        "total_points": _number(row.get("target_total_points")),
                    },
                    sort_keys=True,
                ),
            },
        ],
        "metadata": {
            "match_id": row["match_id"],
            "match_date": _json_value(row["match_date"]),
            "primary_model": "Qwen3-1.7B",
            "fallback_model": "Qwen3-0.6B",
        },
    }


def render_match_prompt(row: pd.Series) -> str:
    return "\n".join(
        [
            f"Match date: {_json_value(row['match_date'])}",
            f"Context: {row.get('tournament')} {row.get('round')} on {row.get('surface')}",
            f"Player A: {row.get('player_a_name')}",
            _player_summary(row, "a"),
            f"Player B: {row.get('player_b_name')}",
            _player_summary(row, "b"),
            "Return a JSON object with winner_is_player_a and total_points.",
        ]
    )


def _player_summary(row: pd.Series, side: str) -> str:
    return (
        f"- age={_number(row.get(f'player_{side}_age'))}, "
        f"height={_number(row.get(f'player_{side}_height'))}, "
        f"prior_matches={_number(row.get(f'pre_{side}_matches'))}, "
        f"prior_win_rate={_number(row.get(f'pre_{side}_win_rate')):.3f}, "
        f"surface_win_rate={_number(row.get(f'pre_{side}_surface_win_rate')):.3f}, "
        f"elo={_number(row.get(f'pre_{side}_elo')):.1f}, "
        f"serve_win_rate={_number(row.get(f'pre_{side}_serve_win_rate')):.3f}, "
        f"return_win_rate={_number(row.get(f'pre_{side}_return_win_rate')):.3f}, "
        f"first_serve_in_rate={_number(row.get(f'pre_{side}_first_serve_in_rate')):.3f}, "
        f"winner_rate={_number(row.get(f'pre_{side}_winner_rate')):.3f}, "
        f"unforced_error_rate={_number(row.get(f'pre_{side}_unforced_error_rate')):.3f}, "
        f"avg_rally_shots={_number(row.get(f'pre_{side}_avg_rally_shots')):.3f}"
    )


def _number(value: object) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return float(value)


def _json_value(value: object) -> object:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Qwen match-summary examples.")
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/research/corrected_path/qwen_match_summaries.jsonl.gz"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--min-prior-matches", type=int, default=3)
    parser.add_argument("--split", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path"),
    )
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    limit = None if args.limit <= 0 else args.limit
    start_year = None if args.start_year <= 0 else args.start_year
    if args.split:
        metadata = build_qwen_chronological_splits(
            args.features,
            args.output_dir,
            start_year,
            args.min_prior_matches,
            args.validation_year,
            args.test_year,
        )
    else:
        metadata = build_qwen_match_dataset(
            args.features, args.output, limit, start_year, args.min_prior_matches
        )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
