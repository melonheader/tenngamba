import json

import pandas as pd
import torch

from src.event_encoder import (
    EventEncoder,
    EventEncoderConfig,
    chronological_split,
    collate_event_points,
    train_event_encoder,
)


def test_collate_event_points_pads_sequences():
    batch = collate_event_points(
        [
            {"token_ids": [2, 3], "surface": 0, "label": 1.0},
            {"token_ids": [4], "surface": 1, "label": 0.0},
        ]
    )
    assert batch["token_ids"].shape == (2, 2)
    assert batch["mask"].tolist() == [[1.0, 1.0], [1.0, 0.0]]


def test_event_encoder_forward_shape():
    model = EventEncoder(EventEncoderConfig(vocab_size=8, embedding_dim=4, hidden_dim=4))
    batch = collate_event_points(
        [{"token_ids": [2, 3], "surface": 0, "label": 1.0}]
    )
    logits = model(batch["token_ids"], batch["mask"], batch["surface"])
    assert logits.shape == torch.Size([1])


def test_train_event_encoder_writes_results(tmp_path):
    frame = pd.DataFrame(
        {
            "match_date": ["2019-01-01"] * 8 + ["2020-01-01"] * 8,
            "surface": ["Hard"] * 16,
            "token_ids": [[2, 3], [3, 4]] * 8,
            "server_won": [1, 0] * 8,
        }
    )
    event_data = tmp_path / "events.parquet"
    vocab = tmp_path / "vocab.json"
    frame.to_parquet(event_data, index=False)
    vocab.write_text(json.dumps({"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 9}))

    results = train_event_encoder(
        event_data,
        vocab,
        tmp_path,
        epochs=1,
        batch_size=4,
        test_year=2020,
    )

    assert (tmp_path / "event_encoder.pt").exists()
    assert (tmp_path / "event_encoder_results.json").exists()
    assert results["split"]["train_rows"] == 8


def test_chronological_split_falls_back_when_year_split_is_empty():
    frame = pd.DataFrame(
        {
            "year": [2000] * 10,
            "match_date": pd.date_range("2000-01-01", periods=10),
        }
    )
    train, test, split = chronological_split(frame, test_year=2020)

    assert split["mode"] == "row_ratio"
    assert len(train) == 8
    assert len(test) == 2
    assert train["match_date"].max() < test["match_date"].min()
