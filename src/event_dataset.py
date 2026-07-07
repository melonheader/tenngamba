from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def build_event_dataset(
    lm_examples_path: Path,
    output_dir: Path,
    min_token_count: int = 2,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    token_counts: Counter[str] = Counter()
    for example in _read_jsonl(lm_examples_path):
        tokens = tokenize_events(example.get("decoded_events", []))
        token_counts.update(tokens)
        rows.append(
            {
                "match_id": example["match_id"],
                "match_date": example["match_date"],
                "surface": example["surface"],
                "tokens": tokens,
                "token_count": len(tokens),
                "server_player_number": example["server_player_number"],
                "point_winner_player_number": example["point_winner_player_number"],
                "server_won": int(
                    example["server_player_number"] == example["point_winner_player_number"]
                ),
                "decoded_point_text": example["decoded_point_text"],
            }
        )

    vocab = {
        token: idx + 2
        for idx, (token, count) in enumerate(sorted(token_counts.items()))
        if count >= min_token_count
    }
    vocab["<pad>"] = 0
    vocab["<unk>"] = 1

    frame = pd.DataFrame(rows)
    frame["token_ids"] = frame["tokens"].map(
        lambda tokens: [vocab.get(token, vocab["<unk>"]) for token in tokens]
    )
    data_path = output_dir / "event_encoder_points.parquet"
    vocab_path = output_dir / "event_vocab.json"
    frame.to_parquet(data_path, index=False)
    vocab_path.write_text(json.dumps(vocab, indent=2, sort_keys=True) + "\n")

    metadata = {
        "name": "event_encoder_points",
        "path": str(data_path),
        "vocab_path": str(vocab_path),
        "rows": int(len(frame)),
        "vocab_size": len(vocab),
        "description": "Point-level token sequences for a small local event encoder.",
    }
    (output_dir / "event_dataset_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def tokenize_events(events: list[str]) -> list[str]:
    tokens = []
    for event in events:
        normalized = (
            str(event)
            .lower()
            .replace(":", " ")
            .replace(",", " ")
            .replace(";", " ")
            .replace("/", " ")
        )
        tokens.extend(part for part in normalized.split() if part)
    return tokens


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build event encoder dataset.")
    parser.add_argument(
        "--lm-examples",
        type=Path,
        default=Path("data/datasets/tis_dataset/lm_point_examples.jsonl.gz"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    parser.add_argument("--min-token-count", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metadata = build_event_dataset(args.lm_examples, args.output_dir, args.min_token_count)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
