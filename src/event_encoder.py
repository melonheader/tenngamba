from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class EventEncoderConfig:
    vocab_size: int
    embedding_dim: int = 64
    hidden_dim: int = 64
    dropout: float = 0.1


class EventPointDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.tokens = frame["token_ids"].tolist()
        self.surfaces = frame["surface"].map(_surface_id).astype("int64").to_numpy()
        self.labels = frame["server_won"].astype("float32").to_numpy()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {
            "token_ids": self.tokens[idx],
            "surface": int(self.surfaces[idx]),
            "label": float(self.labels[idx]),
        }


class EventEncoder(nn.Module):
    def __init__(self, config: EventEncoderConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.embedding_dim, padding_idx=0
        )
        self.surface_embedding = nn.Embedding(5, config.embedding_dim)
        self.net = nn.Sequential(
            nn.Linear(config.embedding_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def encode(self, token_ids: torch.Tensor, mask: torch.Tensor, surface: torch.Tensor) -> torch.Tensor:
        token_emb = self.token_embedding(token_ids)
        masked = token_emb * mask.unsqueeze(-1)
        pooled = masked.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        surface_emb = self.surface_embedding(surface)
        return torch.cat([pooled, surface_emb], dim=1)

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor, surface: torch.Tensor) -> torch.Tensor:
        return self.net(self.encode(token_ids, mask, surface)).squeeze(1)


def train_event_encoder(
    event_data_path: Path,
    vocab_path: Path,
    output_dir: Path,
    epochs: int = 4,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    test_year: int = 2020,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(event_data_path).dropna(subset=["match_date", "server_won"])
    frame["match_date"] = pd.to_datetime(frame["match_date"])
    frame["year"] = frame["match_date"].dt.year
    sort_columns = ["match_date"]
    if "match_id" in frame.columns:
        sort_columns.append("match_id")
    frame = frame.sort_values(sort_columns).reset_index(drop=True)
    vocab = json.loads(vocab_path.read_text())
    train, test, split = chronological_split(frame, test_year)

    config = EventEncoderConfig(vocab_size=max(vocab.values()) + 1)
    model = EventEncoder(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(
        EventPointDataset(train),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_event_points,
    )

    model.train()
    epoch_losses = []
    for _ in range(epochs):
        losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["token_ids"], batch["mask"], batch["surface"])
            loss = loss_fn(logits, batch["label"])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        epoch_losses.append(float(np.mean(losses)))

    metrics = evaluate_event_encoder(model, test, batch_size)
    model_path = output_dir / "event_encoder.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.__dict__,
            "vocab_path": str(vocab_path),
        },
        model_path,
    )
    results = {
        "split": {
            "mode": split["mode"],
            "test_year": test_year,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_max_date": str(train["match_date"].max()),
            "test_min_date": str(test["match_date"].min()),
        },
        "training": {"epochs": epochs, "epoch_losses": epoch_losses},
        "metrics": metrics,
        "model_path": str(model_path),
    }
    (output_dir / "event_encoder_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def chronological_split(
    frame: pd.DataFrame, test_year: int, fallback_train_ratio: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    train = frame[frame["year"] < test_year]
    test = frame[frame["year"] >= test_year]
    if not train.empty and not test.empty:
        return train, test, {"mode": "year"}

    split_idx = int(len(frame) * fallback_train_ratio)
    if split_idx <= 0 or split_idx >= len(frame):
        raise ValueError("Chronological split produced an empty train or test set")
    return (
        frame.iloc[:split_idx],
        frame.iloc[split_idx:],
        {"mode": "row_ratio", "fallback_train_ratio": fallback_train_ratio},
    )


def evaluate_event_encoder(
    model: EventEncoder, frame: pd.DataFrame, batch_size: int = 512
) -> dict[str, float]:
    loader = DataLoader(
        EventPointDataset(frame),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_event_points,
    )
    labels = []
    probabilities = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["token_ids"], batch["mask"], batch["surface"])
            probs = torch.sigmoid(logits).cpu().numpy()
            probabilities.extend(probs.tolist())
            labels.extend(batch["label"].cpu().numpy().tolist())
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.asarray(probabilities)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.0,
    }


def collate_event_points(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
    max_len = max(len(item["token_ids"]) for item in batch)
    token_ids = torch.zeros((len(batch), max_len), dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
    surfaces = torch.zeros(len(batch), dtype=torch.long)
    labels = torch.zeros(len(batch), dtype=torch.float32)
    for row_idx, item in enumerate(batch):
        ids = torch.tensor(item["token_ids"], dtype=torch.long)
        token_ids[row_idx, : len(ids)] = ids
        mask[row_idx, : len(ids)] = 1.0
        surfaces[row_idx] = int(item["surface"])
        labels[row_idx] = float(item["label"])
    return {"token_ids": token_ids, "mask": mask, "surface": surfaces, "label": labels}


def _surface_id(value: object) -> int:
    return {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}.get(str(value), 4)


def load_event_encoder(checkpoint_path: Path) -> EventEncoder:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = EventEncoder(EventEncoderConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small local event encoder.")
    parser.add_argument(
        "--event-data",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder_points.parquet"),
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=Path("data/research/corrected_path/event_vocab.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--test-year", type=int, default=2020)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    results = train_event_encoder(
        args.event_data,
        args.vocab,
        args.output_dir,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.test_year,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
