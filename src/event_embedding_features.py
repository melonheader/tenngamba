from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.event_encoder import EventPointDataset, collate_event_points, load_event_encoder


def build_event_embedding_features(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    encoder_path: Path,
    output_dir: Path,
    batch_size: int = 512,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_parquet(event_data_path)
    event_frame["match_date"] = pd.to_datetime(event_frame["match_date"])
    event_frame = attach_player_names(event_frame, pd.read_parquet(matches_path))
    encoded_events = encode_events(event_frame, encoder_path, batch_size)
    match_features = pd.read_parquet(match_features_path)
    embedding_features = aggregate_pre_match_embeddings(match_features, encoded_events)
    output_path = output_dir / "event_match_embedding_features.parquet"
    embedding_features.to_parquet(output_path, index=False)
    metadata = {
        "name": "event_match_embedding_features",
        "path": str(output_path),
        "rows": int(len(embedding_features)),
        "columns": list(embedding_features.columns),
        "description": "Time-safe pre-match player embedding features aggregated from prior encoded point events.",
    }
    (output_dir / "event_embedding_feature_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def attach_player_names(events: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    names = matches.drop_duplicates("match_id")[
        ["match_id", "player_1_name", "player_2_name"]
    ]
    frame = events.merge(names, on="match_id", how="left")
    frame["server_name"] = np.where(
        frame["server_player_number"] == 1,
        frame["player_1_name"],
        frame["player_2_name"],
    )
    frame["returner_name"] = np.where(
        frame["server_player_number"] == 1,
        frame["player_2_name"],
        frame["player_1_name"],
    )
    frame["point_winner_name"] = np.where(
        frame["point_winner_player_number"] == 1,
        frame["player_1_name"],
        frame["player_2_name"],
    )
    return frame


def encode_events(events: pd.DataFrame, encoder_path: Path, batch_size: int) -> pd.DataFrame:
    model = load_event_encoder(encoder_path)
    loader = DataLoader(
        EventPointDataset(events),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_event_points,
    )
    vectors = []
    with torch.no_grad():
        for batch in loader:
            encoded = model.encode(batch["token_ids"], batch["mask"], batch["surface"])
            vectors.extend(encoded.cpu().numpy().tolist())
    frame = events.copy()
    frame["event_embedding"] = vectors
    return frame


def aggregate_pre_match_embeddings(
    match_features: pd.DataFrame, encoded_events: pd.DataFrame
) -> pd.DataFrame:
    match_features = match_features.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    encoded_events = encoded_events.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    events_by_match = {
        match_id: frame for match_id, frame in encoded_events.groupby("match_id", sort=False)
    }
    embedding_dim = _embedding_dim(encoded_events)
    sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(embedding_dim, dtype=np.float64))
    counts: dict[str, int] = defaultdict(int)
    rows = []

    for _, match in match_features.iterrows():
        player_a = str(match["player_a_name"])
        player_b = str(match["player_b_name"])
        a_mean = _mean_embedding(sums[player_a], counts[player_a])
        b_mean = _mean_embedding(sums[player_b], counts[player_b])
        row = {"match_id": match["match_id"]}
        for idx, value in enumerate(a_mean):
            row[f"event_a_emb_{idx}"] = float(value)
        for idx, value in enumerate(b_mean):
            row[f"event_b_emb_{idx}"] = float(value)
        for idx, value in enumerate(a_mean - b_mean):
            row[f"event_diff_emb_{idx}"] = float(value)
        row["event_a_count"] = counts[player_a]
        row["event_b_count"] = counts[player_b]
        rows.append(row)

        for _, event in events_by_match.get(match["match_id"], pd.DataFrame()).iterrows():
            vector = np.asarray(event["event_embedding"], dtype=np.float64)
            for player in (str(event["server_name"]), str(event["returner_name"])):
                if player and player != "nan":
                    sums[player] += vector
                    counts[player] += 1

    return pd.DataFrame(rows)


def _mean_embedding(total: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        return np.zeros_like(total)
    return total / float(count)


def _embedding_dim(events: pd.DataFrame) -> int:
    for value in events["event_embedding"]:
        if isinstance(value, list):
            return len(value)
    raise ValueError("No event embeddings available")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build event-encoder match features.")
    parser.add_argument(
        "--event-data",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder_points.parquet"),
    )
    parser.add_argument(
        "--matches",
        type=Path,
        default=Path("data/datasets/tis_dataset/matches.parquet"),
    )
    parser.add_argument(
        "--match-features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--encoder",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path"),
    )
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metadata = build_event_embedding_features(
        args.event_data,
        args.matches,
        args.match_features,
        args.encoder,
        args.output_dir,
        args.batch_size,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
