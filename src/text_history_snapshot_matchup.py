from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.text_history_cross_encoder import (
    DEFAULT_STAR_PLAYER_NAMES,
    build_text_history_examples,
    chronological_splits,
    load_text_history_cross_encoder,
)
from src.text_history_embedding_matchup import (
    calibrate_probabilities,
    classification_metrics,
    export_embedding_splits,
)


@dataclass
class SnapshotMatchupConfig:
    embedding_dim: int
    max_snapshots: int = 8
    hidden_dim: int = 64
    surface_count: int = 5


class SnapshotSetMatchup(nn.Module):
    def __init__(self, config: SnapshotMatchupConfig) -> None:
        super().__init__()
        self.config = config
        self.item_encoder = nn.Sequential(
            nn.LayerNorm(config.embedding_dim),
            nn.Linear(config.embedding_dim, config.hidden_dim),
            nn.ReLU(),
        )
        self.player_encoder = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.ReLU(),
        )
        self.surface_embedding = nn.Embedding(config.surface_count, 8)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim * 4 + 12, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 2),
        )
        self.potential_head = nn.Linear(config.hidden_dim, 1)

    def encode_player(self, snapshots: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        encoded = self.item_encoder(snapshots)
        mask = mask.unsqueeze(-1)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        last_index = mask.squeeze(-1).sum(dim=1).long().clamp_min(1) - 1
        last = encoded[torch.arange(encoded.shape[0]), last_index]
        return self.player_encoder(torch.cat([pooled, last], dim=1))

    def forward(
        self,
        snapshots_a: torch.Tensor,
        mask_a: torch.Tensor,
        snapshots_b: torch.Tensor,
        mask_b: torch.Tensor,
        surface: torch.Tensor,
        numeric: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        state_a = self.encode_player(snapshots_a, mask_a)
        state_b = self.encode_player(snapshots_b, mask_b)
        features = torch.cat(
            [
                state_a,
                state_b,
                state_a - state_b,
                state_a * state_b,
                self.surface_embedding(surface),
                numeric,
            ],
            dim=1,
        )
        output = self.head(features)
        return {
            "winner_logit": output[:, 0],
            "total_points": output[:, 1],
            "potential_logit_a": self.potential_head(state_a).squeeze(1),
            "potential_logit_b": self.potential_head(state_b).squeeze(1),
        }


def run_text_history_snapshot_matchup(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    embeddings_path: Path | None = None,
    max_history_tokens: int | None = None,
    min_history_tokens: int = 8,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    batch_size: int = 128,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    max_snapshots: int = 8,
    potential_weight: float = 0.0,
    potential_early_only: bool = True,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings = load_or_export_embeddings(
        event_data_path,
        matches_path,
        match_features_path,
        checkpoint_path,
        output_dir,
        embeddings_path,
        max_history_tokens,
        min_history_tokens,
        start_year,
        validation_year,
        test_year,
        batch_size,
    )
    arrays, metadata = build_snapshot_matchup_arrays(embeddings, max_snapshots)
    metadata_path = output_dir / "text_history_snapshot_matchup_rows.parquet"
    metadata.to_parquet(metadata_path, index=False)
    results, predictions, player_states, model_state = train_snapshot_matchup(
        arrays,
        metadata,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        potential_weight=potential_weight,
        potential_early_only=potential_early_only,
    )
    prediction_path = output_dir / "text_history_snapshot_matchup_predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    player_state_path = output_dir / "text_history_snapshot_player_states.parquet"
    player_states.to_parquet(player_state_path, index=False)
    model_path = output_dir / "text_history_snapshot_matchup.pt"
    torch.save(model_state, model_path)
    results |= {
        "embedding_path": str(output_dir / "text_history_snapshot_matchup_embeddings.parquet"),
        "row_path": str(metadata_path),
        "prediction_path": str(prediction_path),
        "player_state_path": str(player_state_path),
        "model_path": str(model_path),
        "checkpoint_path": str(checkpoint_path),
        "description": (
            "Trainable set model over each player's recent text-history embedding "
            "snapshots, using only pre-match snapshots."
        ),
    }
    result_path = output_dir / "text_history_snapshot_matchup_results.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def load_or_export_embeddings(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    embeddings_path: Path | None,
    max_history_tokens: int | None,
    min_history_tokens: int,
    start_year: int | None,
    validation_year: int,
    test_year: int,
    batch_size: int,
) -> pd.DataFrame:
    if embeddings_path is not None and embeddings_path.exists():
        embeddings = pd.read_parquet(embeddings_path)
        if "train" in set(embeddings["split"]):
            return embeddings
    model, _, _, config = load_text_history_cross_encoder(checkpoint_path)
    examples = build_text_history_examples(
        event_data_path,
        matches_path,
        match_features_path,
        max_history_tokens=max_history_tokens or config.max_history_tokens,
        min_history_tokens=min_history_tokens,
        start_year=start_year,
    )
    train, validation, test = chronological_splits(examples, validation_year, test_year)
    embeddings = export_embedding_splits(model, train, validation, test, batch_size)
    path = output_dir / "text_history_snapshot_matchup_embeddings.parquet"
    embeddings.to_parquet(path, index=False)
    return embeddings


def build_snapshot_matchup_arrays(
    embeddings: pd.DataFrame, max_snapshots: int = 8
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    if max_snapshots < 1:
        raise ValueError("max_snapshots must be positive")
    embedding_columns = embedding_column_names(embeddings)
    embedding_dim = len(embedding_columns)
    histories: dict[str, list[np.ndarray]] = {}
    rows = []
    arrays = {
        "snapshots_a": [],
        "snapshots_b": [],
        "mask_a": [],
        "mask_b": [],
    }
    frame = embeddings.copy()
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    for _, date_frame in frame.sort_values(["match_date", "match_id"]).groupby("match_date"):
        pending_updates: list[tuple[str, np.ndarray]] = []
        for match_id, match_frame in date_frame.groupby("match_id", sort=True):
            sides = match_frame.set_index("player_side")
            if "a" not in sides.index or "b" not in sides.index:
                continue
            row_a = sides.loc["a"]
            row_b = sides.loc["b"]
            current_a = row_a[embedding_columns].to_numpy(dtype=np.float32)
            current_b = row_b[embedding_columns].to_numpy(dtype=np.float32)
            seq_a = histories.get(str(row_a["player_name"]), []) + [current_a]
            seq_b = histories.get(str(row_b["player_name"]), []) + [current_b]
            padded_a, mask_a = pad_snapshots(seq_a, max_snapshots, embedding_dim)
            padded_b, mask_b = pad_snapshots(seq_b, max_snapshots, embedding_dim)
            arrays["snapshots_a"].append(padded_a)
            arrays["snapshots_b"].append(padded_b)
            arrays["mask_a"].append(mask_a)
            arrays["mask_b"].append(mask_b)
            rows.append(
                {
                    "match_id": match_id,
                    "match_date": row_a["match_date"],
                    "year": int(row_a["year"]),
                    "split": row_a["split"],
                    "surface": row_a["surface"],
                    "surface_id": surface_id(row_a["surface"]),
                    "player_a_name": row_a["player_name"],
                    "player_b_name": row_b["player_name"],
                    "future_star_label_a": float(
                        str(row_a["player_name"]) in DEFAULT_STAR_PLAYER_NAMES
                    ),
                    "future_star_label_b": float(
                        str(row_b["player_name"]) in DEFAULT_STAR_PLAYER_NAMES
                    ),
                    "winner_is_a": int(row_a["winner_is_a"]),
                    "target_total_points": float(row_a["target_total_points"]),
                    "history_a_points": float(row_a["history_points"]),
                    "history_b_points": float(row_b["history_points"]),
                    "snapshot_count_a": int(mask_a.sum()),
                    "snapshot_count_b": int(mask_b.sum()),
                }
            )
            pending_updates.append((str(row_a["player_name"]), current_a))
            pending_updates.append((str(row_b["player_name"]), current_b))
        for player_name, vector in pending_updates:
            histories.setdefault(player_name, []).append(vector)
    if not rows:
        raise ValueError("No snapshot matchup rows were built")
    packed = {key: np.stack(value).astype(np.float32) for key, value in arrays.items()}
    metadata = pd.DataFrame(rows).sort_values(["match_date", "match_id"]).reset_index(drop=True)
    for key in packed:
        packed[key] = packed[key][metadata.index.to_numpy()]
    return packed, metadata


def pad_snapshots(
    snapshots: list[np.ndarray], max_snapshots: int, embedding_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    recent = snapshots[-max_snapshots:]
    values = np.zeros((max_snapshots, embedding_dim), dtype=np.float32)
    mask = np.zeros(max_snapshots, dtype=np.float32)
    if recent:
        values[: len(recent)] = np.stack(recent).astype(np.float32)
        mask[: len(recent)] = 1.0
    return values, mask


def train_snapshot_matchup(
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    potential_weight: float = 0.0,
    potential_early_only: bool = True,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, dict[str, object]]:
    torch.manual_seed(42)
    metadata = metadata.copy()
    if potential_weight <= 0.0:
        metadata["potential_mask_a"] = 0.0
        metadata["potential_mask_b"] = 0.0
    elif potential_early_only:
        metadata["potential_mask_a"] = (
            metadata["history_a_points"].astype(float) <= 500.0
        ).astype(float)
        metadata["potential_mask_b"] = (
            metadata["history_b_points"].astype(float) <= 500.0
        ).astype(float)
    else:
        metadata["potential_mask_a"] = 1.0
        metadata["potential_mask_b"] = 1.0
    train_mask = metadata["split"] == "train"
    validation_mask = metadata["split"] == "validation"
    test_mask = metadata["split"] == "test"
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Snapshot matchup requires train, validation, and test rows")
    target_mean = float(metadata.loc[train_mask, "target_total_points"].mean())
    target_std = float(metadata.loc[train_mask, "target_total_points"].std() or 1.0)
    history_scale = float(
        np.log1p(
            metadata.loc[train_mask, ["history_a_points", "history_b_points"]].to_numpy()
        ).std()
        or 1.0
    )
    numeric = numeric_features(metadata, history_scale)
    config = SnapshotMatchupConfig(embedding_dim=arrays["snapshots_a"].shape[-1])
    model = SnapshotSetMatchup(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_dataset = tensor_dataset(arrays, metadata, numeric, train_mask.to_numpy(), target_mean, target_std)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    epoch_losses = []
    epoch_potential_losses = []
    epoch_potential_rows = []
    epoch_potential_positive_rows = []
    for _ in range(epochs):
        model.train()
        losses = []
        potential_losses = []
        potential_rows = []
        potential_positive_rows = []
        for batch in loader:
            optimizer.zero_grad()
            output = model(*batch[:6])
            loss = F.binary_cross_entropy_with_logits(output["winner_logit"], batch[6])
            loss = loss + 0.25 * F.smooth_l1_loss(output["total_points"], batch[7])
            if potential_weight > 0.0:
                potential_loss, rows, positives = snapshot_potential_loss(output, batch)
                if rows:
                    loss = loss + potential_weight * potential_loss
                    potential_losses.append(float(potential_loss.detach()))
                    potential_rows.append(rows)
                    potential_positive_rows.append(positives)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        epoch_losses.append(float(np.mean(losses)))
        epoch_potential_losses.append(
            float(np.mean(potential_losses)) if potential_losses else None
        )
        epoch_potential_rows.append(int(np.sum(potential_rows)) if potential_rows else 0)
        epoch_potential_positive_rows.append(
            int(np.sum(potential_positive_rows)) if potential_positive_rows else 0
        )
    val_predictions = predict_snapshot_matchup(
        model, arrays, metadata, numeric, validation_mask.to_numpy(), target_mean, target_std
    )
    test_predictions = predict_snapshot_matchup(
        model, arrays, metadata, numeric, test_mask.to_numpy(), target_mean, target_std
    )
    calibrated_val, calibrated_test = calibrate_probabilities(
        val_predictions["winner_probability"].to_numpy(dtype=float),
        val_predictions["winner_is_a"].astype(int),
        test_predictions["winner_probability"].to_numpy(dtype=float),
    )
    val_predictions["calibrated_winner_probability"] = calibrated_val
    test_predictions["calibrated_winner_probability"] = calibrated_test
    predictions = pd.concat([val_predictions, test_predictions], ignore_index=True)
    player_states = predict_snapshot_player_states(model, arrays, metadata)
    results = {
        "split": {
            "train_rows": int(train_mask.sum()),
            "validation_rows": int(validation_mask.sum()),
            "test_rows": int(test_mask.sum()),
        },
        "training": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "max_snapshots": int(config.max_snapshots),
            "potential_weight": float(potential_weight),
            "potential_early_only": bool(potential_early_only),
            "epoch_losses": epoch_losses,
            "epoch_potential_losses": epoch_potential_losses,
            "epoch_potential_rows": epoch_potential_rows,
            "epoch_potential_positive_rows": epoch_potential_positive_rows,
        },
        "models": {
            "snapshot_set_raw": classification_metrics(
                test_predictions["winner_is_a"].astype(int),
                test_predictions["winner_probability"].to_numpy(dtype=float),
            ),
            "snapshot_set_platt_calibrated": classification_metrics(
                test_predictions["winner_is_a"].astype(int), calibrated_test
            ),
            "snapshot_set_validation_raw": classification_metrics(
                val_predictions["winner_is_a"].astype(int),
                val_predictions["winner_probability"].to_numpy(dtype=float),
            ),
            "snapshot_set_validation_platt_calibrated": classification_metrics(
                val_predictions["winner_is_a"].astype(int), calibrated_val
            ),
        },
        "total_points": {
            "mae": float(
                mean_absolute_error(
                    test_predictions["target_total_points"],
                    test_predictions["total_points_prediction"],
                )
            ),
            "rmse": float(
                mean_squared_error(
                    test_predictions["target_total_points"],
                    test_predictions["total_points_prediction"],
                )
                ** 0.5
            ),
        },
        "slices": snapshot_history_slices(test_predictions),
    }
    state = {
        "model_state": model.state_dict(),
        "config": asdict(config),
        "target_mean": target_mean,
        "target_std": target_std,
        "history_scale": history_scale,
        "potential_weight": float(potential_weight),
        "potential_early_only": bool(potential_early_only),
    }
    return results, predictions, player_states, state


def tensor_dataset(
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    numeric: np.ndarray,
    mask: np.ndarray,
    target_mean: float,
    target_std: float,
) -> TensorDataset:
    return TensorDataset(
        torch.tensor(arrays["snapshots_a"][mask], dtype=torch.float32),
        torch.tensor(arrays["mask_a"][mask], dtype=torch.float32),
        torch.tensor(arrays["snapshots_b"][mask], dtype=torch.float32),
        torch.tensor(arrays["mask_b"][mask], dtype=torch.float32),
        torch.tensor(metadata.loc[mask, "surface_id"].to_numpy(), dtype=torch.long),
        torch.tensor(numeric[mask], dtype=torch.float32),
        torch.tensor(metadata.loc[mask, "winner_is_a"].to_numpy(), dtype=torch.float32),
        torch.tensor(
            (metadata.loc[mask, "target_total_points"].to_numpy(dtype=float) - target_mean)
            / target_std,
            dtype=torch.float32,
        ),
        torch.tensor(
            metadata.loc[mask, "future_star_label_a"].to_numpy(dtype=float),
            dtype=torch.float32,
        ),
        torch.tensor(
            metadata.loc[mask, "potential_mask_a"].to_numpy(dtype=float),
            dtype=torch.float32,
        ),
        torch.tensor(
            metadata.loc[mask, "future_star_label_b"].to_numpy(dtype=float),
            dtype=torch.float32,
        ),
        torch.tensor(
            metadata.loc[mask, "potential_mask_b"].to_numpy(dtype=float),
            dtype=torch.float32,
        ),
    )


def snapshot_potential_loss(
    output: dict[str, torch.Tensor], batch: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, int, int]:
    logits = torch.cat([output["potential_logit_a"], output["potential_logit_b"]])
    labels = torch.cat([batch[8], batch[10]])
    valid_rows = torch.cat([batch[9], batch[11]]) > 0.0
    if not bool(valid_rows.any()):
        return logits.sum() * 0.0, 0, 0
    return (
        F.binary_cross_entropy_with_logits(logits[valid_rows], labels[valid_rows]),
        int(valid_rows.sum().item()),
        int(labels[valid_rows].sum().item()),
    )


def predict_snapshot_matchup(
    model: SnapshotSetMatchup,
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    numeric: np.ndarray,
    mask: np.ndarray,
    target_mean: float,
    target_std: float,
) -> pd.DataFrame:
    model.eval()
    dataset = tensor_dataset(arrays, metadata, numeric, mask, target_mean, target_std)
    loader = DataLoader(dataset, batch_size=256)
    probabilities = []
    total_points = []
    with torch.no_grad():
        for batch in loader:
            output = model(*batch[:6])
            probabilities.append(torch.sigmoid(output["winner_logit"]).numpy())
            total_points.append((output["total_points"].numpy() * target_std) + target_mean)
    frame = metadata.loc[mask].copy().reset_index(drop=True)
    frame["winner_probability"] = np.concatenate(probabilities)
    frame["winner_prediction"] = (frame["winner_probability"] >= 0.5).astype(int)
    frame["total_points_prediction"] = np.concatenate(total_points)
    frame["total_points_absolute_error"] = (
        frame["target_total_points"] - frame["total_points_prediction"]
    ).abs()
    return frame


def predict_snapshot_player_states(
    model: SnapshotSetMatchup,
    arrays: dict[str, np.ndarray],
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    model.eval()
    states_a = []
    states_b = []
    with torch.no_grad():
        for start in range(0, len(metadata), 256):
            stop = start + 256
            snapshots_a = torch.tensor(arrays["snapshots_a"][start:stop], dtype=torch.float32)
            mask_a = torch.tensor(arrays["mask_a"][start:stop], dtype=torch.float32)
            snapshots_b = torch.tensor(arrays["snapshots_b"][start:stop], dtype=torch.float32)
            mask_b = torch.tensor(arrays["mask_b"][start:stop], dtype=torch.float32)
            states_a.append(model.encode_player(snapshots_a, mask_a).numpy())
            states_b.append(model.encode_player(snapshots_b, mask_b).numpy())
    return snapshot_player_state_frame(
        metadata, np.concatenate(states_a), np.concatenate(states_b)
    )


def snapshot_player_state_frame(
    metadata: pd.DataFrame, states_a: np.ndarray, states_b: np.ndarray
) -> pd.DataFrame:
    rows = []
    for side, states in (("a", states_a), ("b", states_b)):
        frame = metadata[
            [
                "match_id",
                "match_date",
                "year",
                "split",
                "surface",
                "winner_is_a",
                "target_total_points",
            ]
        ].copy()
        frame["player_side"] = side
        frame["player_name"] = metadata[f"player_{side}_name"].to_numpy()
        opponent_side = "b" if side == "a" else "a"
        frame["opponent_name"] = metadata[f"player_{opponent_side}_name"].to_numpy()
        frame["history_points"] = metadata[f"history_{side}_points"].to_numpy()
        frame["player_won"] = (
            frame["winner_is_a"] if side == "a" else 1 - frame["winner_is_a"]
        )
        emb = pd.DataFrame(
            {f"emb_{idx}": states[:, idx] for idx in range(states.shape[1])},
            index=frame.index,
        )
        rows.append(pd.concat([frame, emb], axis=1))
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["match_date", "match_id", "player_side"])
        .reset_index(drop=True)
    )


def numeric_features(metadata: pd.DataFrame, history_scale: float) -> np.ndarray:
    history = np.log1p(
        metadata[["history_a_points", "history_b_points"]].to_numpy(dtype=np.float32)
    )
    counts = metadata[["snapshot_count_a", "snapshot_count_b"]].to_numpy(dtype=np.float32)
    return np.concatenate([history / history_scale, counts / 8.0], axis=1).astype(np.float32)


def snapshot_history_slices(predictions: pd.DataFrame) -> dict[str, dict[str, float]]:
    frame = predictions.copy()
    frame["min_history_points"] = frame[["history_a_points", "history_b_points"]].min(axis=1)
    frame["history_depth_bucket"] = pd.cut(
        frame["min_history_points"],
        bins=[-np.inf, 99, 499, 1999, np.inf],
        labels=["0-99", "100-499", "500-1999", "2000+"],
    ).astype(str)
    rows = {}
    for bucket, group in frame.groupby("history_depth_bucket"):
        if len(group) >= 25:
            rows[str(bucket)] = classification_metrics(
                group["winner_is_a"].astype(int),
                group["winner_probability"].to_numpy(dtype=float),
            ) | {"rows": float(len(group))}
    return {"history_depth_bucket": rows}


def embedding_column_names(embeddings: pd.DataFrame) -> list[str]:
    columns = [column for column in embeddings.columns if column.startswith("emb_")]
    return sorted(columns, key=lambda column: int(column.split("_", 1)[1]))


def surface_id(value: object) -> int:
    return {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}.get(str(value), 4)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a set model over text-history player embedding snapshots.",
        allow_abbrev=False,
    )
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
        "--checkpoint",
        type=Path,
        default=Path("data/research/corrected_path/text_history_cross_encoder.pt"),
    )
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/research/corrected_path/text_history_snapshot_matchup"),
    )
    parser.add_argument("--max-history-tokens", type=int, default=0)
    parser.add_argument("--min-history-tokens", type=int, default=8)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-snapshots", type=int, default=8)
    parser.add_argument("--potential-weight", type=float, default=0.0)
    parser.add_argument(
        "--potential-all-histories",
        action="store_true",
        help="Apply snapshot potential auxiliary loss to all histories instead of only <=500 prior-point rows.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    start_year = None if args.start_year <= 0 else args.start_year
    max_history_tokens = None if args.max_history_tokens <= 0 else args.max_history_tokens
    results = run_text_history_snapshot_matchup(
        args.event_data,
        args.matches,
        args.match_features,
        args.checkpoint,
        args.output_dir,
        args.embeddings,
        max_history_tokens,
        args.min_history_tokens,
        start_year,
        args.validation_year,
        args.test_year,
        args.batch_size,
        args.epochs,
        args.learning_rate,
        args.max_snapshots,
        args.potential_weight,
        not args.potential_all_histories,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
