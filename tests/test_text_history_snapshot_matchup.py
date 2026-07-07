import pandas as pd
import torch

from src.text_history_snapshot_matchup import (
    SnapshotMatchupConfig,
    SnapshotSetMatchup,
    build_snapshot_matchup_arrays,
    snapshot_player_state_frame,
    snapshot_potential_loss,
)


def test_build_snapshot_matchup_arrays_does_not_use_same_day_snapshots_as_prior():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2"],
            "match_date": ["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01"],
            "year": [2020, 2020, 2020, 2020],
            "split": ["train", "train", "train", "train"],
            "player_name": ["A", "B", "A", "C"],
            "player_side": ["a", "b", "a", "b"],
            "surface": ["Hard", "Hard", "Hard", "Hard"],
            "winner_is_a": [1, 1, 0, 0],
            "target_total_points": [100.0, 100.0, 90.0, 90.0],
            "history_points": [10, 20, 30, 40],
            "emb_0": [1.0, 2.0, 3.0, 4.0],
            "emb_1": [0.0, 0.0, 0.0, 0.0],
        }
    )

    arrays, metadata = build_snapshot_matchup_arrays(embeddings, max_snapshots=3)

    assert metadata["snapshot_count_a"].tolist() == [1, 1]
    assert metadata["future_star_label_a"].tolist() == [0.0, 0.0]
    assert arrays["snapshots_a"][1, 0].tolist() == [3.0, 0.0]


def test_snapshot_set_matchup_forward_shapes():
    model = SnapshotSetMatchup(SnapshotMatchupConfig(embedding_dim=2, max_snapshots=3))
    output = model(
        torch.ones(4, 3, 2),
        torch.ones(4, 3),
        torch.ones(4, 3, 2),
        torch.ones(4, 3),
        torch.zeros(4, dtype=torch.long),
        torch.ones(4, 4),
    )

    assert output["winner_logit"].shape == (4,)
    assert output["total_points"].shape == (4,)
    assert output["potential_logit_a"].shape == (4,)
    assert output["potential_logit_b"].shape == (4,)


def test_snapshot_potential_loss_uses_masked_player_sides_only():
    output = {
        "potential_logit_a": torch.tensor([2.0, 0.0]),
        "potential_logit_b": torch.tensor([0.0, -2.0]),
    }
    batch = (
        torch.empty(2, 1, 1),
        torch.empty(2, 1),
        torch.empty(2, 1, 1),
        torch.empty(2, 1),
        torch.empty(2, dtype=torch.long),
        torch.empty(2, 1),
        torch.empty(2),
        torch.empty(2),
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.0, 1.0]),
    )

    loss, rows, positives = snapshot_potential_loss(output, batch)

    assert rows == 2
    assert positives == 2
    assert loss.item() > 0.0


def test_snapshot_player_state_frame_exports_player_side_embeddings():
    metadata = pd.DataFrame(
        {
            "match_id": ["m1"],
            "match_date": ["2020-01-01"],
            "year": [2020],
            "split": ["test"],
            "surface": ["Hard"],
            "winner_is_a": [1],
            "target_total_points": [100.0],
            "player_a_name": ["A"],
            "player_b_name": ["B"],
            "history_a_points": [10.0],
            "history_b_points": [20.0],
        }
    )

    frame = snapshot_player_state_frame(
        metadata,
        states_a=torch.tensor([[1.0, 2.0]]).numpy(),
        states_b=torch.tensor([[3.0, 4.0]]).numpy(),
    )

    assert frame[["player_name", "player_side", "history_points"]].to_dict(
        orient="records"
    ) == [
        {"player_name": "A", "player_side": "a", "history_points": 10.0},
        {"player_name": "B", "player_side": "b", "history_points": 20.0},
    ]
    assert frame[["emb_0", "emb_1"]].values.tolist() == [[1.0, 2.0], [3.0, 4.0]]
