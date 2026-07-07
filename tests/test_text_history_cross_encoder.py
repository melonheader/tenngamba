import pandas as pd
import torch

from src.text_history_cross_encoder import (
    ROLE_RETURNER,
    ROLE_SERVER,
    TextHistoryCrossEncoder,
    TextHistoryCrossEncoderConfig,
    TextHistoryMatchDataset,
    add_future_text_window_targets,
    add_future_trajectory_targets,
    add_star_potential_targets,
    batch_has_hard_negative_context,
    build_hard_negative_view_batch_indices,
    build_player_history_view_pairs,
    build_player_grouped_batch_indices,
    build_text_history_examples,
    collate_player_history_views,
    collate_text_history_matches,
    evaluate_future_star_potential,
    evaluate_heldout_star_potential,
    evaluate_player_embedding_diagnostics,
    evaluate_player_identity_contrastive_diagnostics,
    evaluate_text_history_slices,
    exclude_player_rows,
    freeze_sparse_summary_encoder,
    freeze_sparse_summary_path,
    history_depth_contrastive_weights,
    load_text_history_cross_encoder,
    predict_text_history_cross_encoder,
    predict_text_history_player_embeddings,
    paired_player_view_contrastive_loss,
    pretrain_sparse_summary_embeddings,
    pretrain_sparse_summary_future_text_windows,
    same_player_contrastive_loss,
    sparse_summary_contrastive_loss,
    sparse_summary_future_text_ranking_loss,
    sparse_summary_future_profile_ranking_loss,
    sparse_summary_trajectory_loss,
    summary_potential_loss,
    summary_potential_ranking_loss,
    target_slice_loss_weights,
)


def test_exclude_player_rows_removes_matches_with_excluded_player_on_either_side():
    examples = pd.DataFrame(
        {
            "player_a_name": ["Keep A", "Drop", "Keep C"],
            "player_b_name": ["Keep B", "Keep D", "Drop"],
        }
    )

    filtered = exclude_player_rows(examples, {"Drop"})

    assert filtered["player_a_name"].tolist() == ["Keep A"]
    assert filtered["player_b_name"].tolist() == ["Keep B"]


def test_collate_text_history_matches_pads_both_players():
    batch = collate_text_history_matches(
        [
            {
                "tokens_a": [2, 3],
                "player_a_name": "A",
                "player_b_name": "B",
                "roles_a": [ROLE_SERVER, ROLE_SERVER],
                "tokens_b": [4],
                "roles_b": [ROLE_RETURNER],
                "surface_flags_a": [1, 2],
                "surface_flags_b": [1],
                "recency_surface_flags_a": [1, 5],
                "recency_surface_flags_b": [1],
                "surface": 0,
                "age_bucket_a": 3,
                "age_bucket_b": 4,
                "height_bucket_a": 3,
                "height_bucket_b": 2,
                "hand_a": 0,
                "hand_b": 1,
                "history_depth_bucket_a": 0,
                "history_depth_bucket_b": 1,
                "season": 1,
                "round": 6,
                "tour": 1,
                "same_country": 0,
                "winner": 1.0,
                "total_points": 100.0,
            },
            {
                "tokens_a": [5],
                "player_a_name": "C",
                "player_b_name": "D",
                "roles_a": [ROLE_RETURNER],
                "tokens_b": [6, 7],
                "roles_b": [ROLE_SERVER, ROLE_SERVER],
                "surface_flags_a": [2],
                "surface_flags_b": [1, 1],
                "recency_surface_flags_a": [8],
                "recency_surface_flags_b": [2, 3],
                "surface": 1,
                "age_bucket_a": 2,
                "age_bucket_b": 3,
                "height_bucket_a": 4,
                "height_bucket_b": 4,
                "hand_a": 1,
                "hand_b": 0,
                "history_depth_bucket_a": 2,
                "history_depth_bucket_b": 3,
                "season": 2,
                "round": 8,
                "tour": 2,
                "same_country": 0,
                "winner": 0.0,
                "total_points": 80.0,
            },
        ]
    )

    assert batch["tokens_a"].shape == torch.Size([2, 2])
    assert batch["mask_a"].tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert batch["mask_b"].tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert batch["surface_flags_a"].tolist() == [[1, 2], [2, 0]]
    assert batch["recency_surface_flags_a"].tolist() == [[1, 5], [8, 0]]
    assert batch["age_bucket_a"].tolist() == [3, 2]
    assert batch["history_depth_bucket_a"].tolist() == [0, 2]
    assert batch["round"].tolist() == [6, 8]
    assert batch["future_tokens_a"].shape == torch.Size([2, 1])
    assert batch["future_mask_a"].tolist() == [[0.0], [0.0]]
    assert batch["future_text_mask_a"].tolist() == [0.0, 0.0]
    assert batch["future_star_label_a"].tolist() == [0.0, 0.0]
    assert batch["future_star_label_b"].tolist() == [0.0, 0.0]
    assert batch["player_a_name"] == ["A", "C"]
    assert batch["player_b_name"] == ["B", "D"]


def test_text_history_cross_encoder_forward_shapes():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )
    batch = collate_text_history_matches(
        [
            {
                "tokens_a": [2, 3, 4],
                "roles_a": [ROLE_SERVER, ROLE_SERVER, ROLE_RETURNER],
                "tokens_b": [5, 6],
                "roles_b": [ROLE_RETURNER, ROLE_SERVER],
                "surface_flags_a": [1, 1, 2],
                "surface_flags_b": [2, 1],
                "recency_surface_flags_a": [1, 2, 7],
                "recency_surface_flags_b": [5, 1],
                "surface": 0,
                "age_bucket_a": 3,
                "age_bucket_b": 4,
                "height_bucket_a": 3,
                "height_bucket_b": 2,
                "hand_a": 0,
                "hand_b": 1,
                "history_depth_bucket_a": 0,
                "history_depth_bucket_b": 2,
                "season": 1,
                "round": 6,
                "tour": 1,
                "same_country": 0,
                "winner": 1.0,
                "total_points": 100.0,
            }
        ]
    )

    output = model(
        batch["tokens_a"],
        batch["roles_a"],
        batch["surface_flags_a"],
        batch["recency_surface_flags_a"],
        batch["mask_a"],
        batch["tokens_b"],
        batch["roles_b"],
        batch["surface_flags_b"],
        batch["recency_surface_flags_b"],
        batch["mask_b"],
        batch["surface"],
        batch["age_bucket_a"],
        batch["age_bucket_b"],
        batch["height_bucket_a"],
        batch["height_bucket_b"],
        batch["hand_a"],
        batch["hand_b"],
        batch["history_depth_bucket_a"],
        batch["history_depth_bucket_b"],
        batch["season"],
        batch["round"],
        batch["tour"],
        batch["same_country"],
    )

    assert output["winner_logit"].shape == torch.Size([1])
    assert output["base_winner_logit"].shape == torch.Size([1])
    assert output["sparse_winner_logit"].shape == torch.Size([1])
    assert output["sparse_winner_gate"].shape == torch.Size([1])
    assert output["cold_start_gate_a"].shape == torch.Size([1])
    assert output["cold_start_gate_b"].shape == torch.Size([1])
    assert output["summary_gate_a"].shape == torch.Size([1])
    assert output["summary_gate_b"].shape == torch.Size([1])
    assert 0.0 <= output["sparse_winner_gate"].item() <= 1.0
    assert 0.0 <= output["cold_start_gate_a"].item() <= 1.0
    assert 0.0 <= output["cold_start_gate_b"].item() <= 1.0
    assert 0.0 <= output["summary_gate_a"].item() <= 1.0
    assert 0.0 <= output["summary_gate_b"].item() <= 1.0
    assert output["total_points"].shape == torch.Size([1])
    assert output["player_a_embedding"].shape == torch.Size([1, 8])
    assert output["player_b_embedding"].shape == torch.Size([1, 8])
    assert output["player_a_pre_cross_embedding"].shape == torch.Size([1, 8])
    assert output["player_b_pre_cross_embedding"].shape == torch.Size([1, 8])
    assert output["player_a_summary_embedding"].shape == torch.Size([1, 8])
    assert output["player_b_summary_embedding"].shape == torch.Size([1, 8])
    assert output["summary_winner_logit_a"].shape == torch.Size([1])
    assert output["summary_winner_logit_b"].shape == torch.Size([1])
    assert output["summary_total_points_a"].shape == torch.Size([1])
    assert output["summary_total_points_b"].shape == torch.Size([1])


def test_text_history_cross_encoder_disables_sparse_gate_for_deep_histories():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )
    batch = collate_text_history_matches(
        [
            {
                "tokens_a": [2, 3],
                "roles_a": [ROLE_SERVER, ROLE_RETURNER],
                "tokens_b": [5, 6],
                "roles_b": [ROLE_RETURNER, ROLE_SERVER],
                "surface_flags_a": [1, 1],
                "surface_flags_b": [2, 1],
                "recency_surface_flags_a": [1, 2],
                "recency_surface_flags_b": [5, 1],
                "surface": 0,
                "age_bucket_a": 3,
                "age_bucket_b": 4,
                "height_bucket_a": 3,
                "height_bucket_b": 2,
                "hand_a": 0,
                "hand_b": 1,
                "history_depth_bucket_a": 2,
                "history_depth_bucket_b": 3,
                "season": 1,
                "round": 6,
                "tour": 1,
                "same_country": 0,
                "winner": 1.0,
                "total_points": 100.0,
            }
        ]
    )

    output = model(
        **{
            key: value
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
            and key
            not in {
                "winner",
                "total_points",
                "future_win_rate_a",
                "future_win_rate_b",
                "future_total_points_a",
                "future_total_points_b",
                "future_trajectory_mask_a",
                "future_trajectory_mask_b",
                "future_tokens_a",
                "future_roles_a",
                "future_surface_flags_a",
                "future_recency_surface_flags_a",
                "future_mask_a",
                "future_tokens_b",
                "future_roles_b",
                "future_surface_flags_b",
                "future_recency_surface_flags_b",
                "future_mask_b",
                "future_text_mask_a",
                "future_text_mask_b",
                "future_star_label_a",
                "future_star_label_b",
            }
        }
    )

    assert output["sparse_winner_gate"].tolist() == [0.0]
    assert output["cold_start_gate_a"].tolist() == [0.0]
    assert output["cold_start_gate_b"].tolist() == [0.0]
    assert output["summary_gate_a"].tolist() == [0.0]
    assert output["summary_gate_b"].tolist() == [0.0]
    assert output["summary_potential_logit_a"].shape == torch.Size([1])
    assert output["summary_potential_logit_b"].shape == torch.Size([1])
    assert torch.allclose(output["winner_logit"], output["base_winner_logit"])


def test_cold_start_prior_starts_as_noop_for_sparse_histories():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )
    player_state = torch.randn(2, 8)
    player_context = torch.randn(2, 8)
    history_depth = torch.randn(2, 8)
    context_vec = torch.randn(2, 8)
    history_depth_bucket = torch.tensor([0, 1])

    adjusted, gate = model.apply_cold_start_prior(
        player_state,
        player_context,
        history_depth,
        history_depth_bucket,
        context_vec,
    )

    assert torch.allclose(adjusted, player_state)
    assert gate.shape == torch.Size([2])
    assert torch.all((gate >= 0.0) & (gate <= 1.0))


def test_sparse_summary_starts_as_noop_for_sparse_histories():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )
    player_state = torch.randn(2, 8)
    encoded = torch.randn(2, 3, 8)
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    player_context = torch.randn(2, 8)
    context_vec = torch.randn(2, 8)
    history_depth_bucket = torch.tensor([0, 1])

    adjusted, gate, summary = model.apply_sparse_summary(
        player_state,
        encoded,
        mask,
        player_context,
        context_vec,
        history_depth_bucket,
    )

    assert torch.allclose(adjusted, player_state)
    assert gate.shape == torch.Size([2])
    assert summary.shape == torch.Size([2, 8])
    assert torch.all((gate >= 0.0) & (gate <= 1.0))


def test_recency_pooling_starts_as_masked_mean():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=2, nheads=2, max_history_tokens=4)
    )
    values = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [99.0, 99.0]]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    recency_flags = torch.tensor([[1, 5, 0]])

    pooled = model.pool_history(values, mask, recency_flags)

    assert torch.allclose(pooled, torch.tensor([[2.0, 1.0]]))


def test_recency_pooling_can_learn_bucket_preference():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=2, nheads=2, max_history_tokens=4)
    )
    with torch.no_grad():
        model.recency_pool_embedding.weight[5, 0] = 4.0
    values = torch.tensor([[[1.0, 0.0], [3.0, 2.0]]])
    mask = torch.tensor([[1.0, 1.0]])
    recency_flags = torch.tensor([[1, 5]])

    pooled = model.pool_history(values, mask, recency_flags)

    assert pooled[0, 0] > 2.8
    assert pooled[0, 1] > 1.8


def test_load_text_history_cross_encoder_disables_sparse_path_for_old_checkpoints(tmp_path):
    config = TextHistoryCrossEncoderConfig(
        vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4
    )
    model = TextHistoryCrossEncoder(config)
    state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith(
            ("history_depth_embedding", "sparse_winner_head", "sparse_winner_gate")
        )
    }
    checkpoint_path = tmp_path / "old_checkpoint.pt"
    torch.save(
        {
            "model_state": state,
            "config": {
                "vocab_size": 10,
                "token_dim": 8,
                "nheads": 2,
                "max_history_tokens": 4,
            },
            "target_mean": 100.0,
            "target_std": 20.0,
        },
        checkpoint_path,
    )

    loaded, _, _, _ = load_text_history_cross_encoder(checkpoint_path)

    assert not loaded.sparse_history_enabled
    assert loaded.history_depth_embedding.weight.abs().sum().item() == 0.0


def test_load_text_history_cross_encoder_disables_cold_start_for_old_checkpoints(tmp_path):
    config = TextHistoryCrossEncoderConfig(
        vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4
    )
    model = TextHistoryCrossEncoder(config)
    state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("cold_start_prior")
    }
    checkpoint_path = tmp_path / "old_checkpoint_without_cold_start.pt"
    torch.save(
        {
            "model_state": state,
            "config": {
                "vocab_size": 10,
                "token_dim": 8,
                "nheads": 2,
                "max_history_tokens": 4,
            },
            "target_mean": 100.0,
            "target_std": 20.0,
        },
        checkpoint_path,
    )

    loaded, _, _, _ = load_text_history_cross_encoder(checkpoint_path)
    adjusted, gate = loaded.apply_cold_start_prior(
        torch.ones(1, 8),
        torch.randn(1, 8),
        torch.randn(1, 8),
        torch.tensor([0]),
        torch.randn(1, 8),
    )

    assert not loaded.cold_start_prior_enabled
    assert torch.allclose(adjusted, torch.ones(1, 8))
    assert gate.tolist() == [0.0]


def test_load_text_history_cross_encoder_disables_summary_for_old_checkpoints(tmp_path):
    config = TextHistoryCrossEncoderConfig(
        vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4
    )
    model = TextHistoryCrossEncoder(config)
    state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("summary_")
    }
    checkpoint_path = tmp_path / "old_checkpoint_without_summary.pt"
    torch.save(
        {
            "model_state": state,
            "config": {
                "vocab_size": 10,
                "token_dim": 8,
                "nheads": 2,
                "max_history_tokens": 4,
            },
            "target_mean": 100.0,
            "target_std": 20.0,
        },
        checkpoint_path,
    )

    loaded, _, _, _ = load_text_history_cross_encoder(checkpoint_path)
    adjusted, gate, summary = loaded.apply_sparse_summary(
        torch.ones(1, 8),
        torch.randn(1, 2, 8),
        torch.ones(1, 2),
        torch.randn(1, 8),
        torch.randn(1, 8),
        torch.tensor([0]),
    )

    assert not loaded.sparse_summary_enabled
    assert torch.allclose(adjusted, torch.ones(1, 8))
    assert gate.tolist() == [0.0]
    assert summary.shape == torch.Size([1, 8])


def test_predict_text_history_player_embeddings_exports_both_sides():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )
    examples = pd.DataFrame(
        {
            "match_id": ["m1"],
            "match_date": pd.to_datetime(["2020-01-01"]),
            "year": [2020],
            "player_a_name": ["A"],
            "player_b_name": ["B"],
            "surface": ["Hard"],
            "surface_id": [0],
            "age_bucket_a": [3],
            "age_bucket_b": [4],
            "height_bucket_a": [3],
            "height_bucket_b": [2],
            "hand_a": [0],
            "hand_b": [1],
            "season_id": [1],
            "round_id": [6],
            "tour_id": [1],
            "same_country_flag": [0],
            "tokens_a": [[2, 3]],
            "roles_a": [[ROLE_SERVER, ROLE_RETURNER]],
            "surface_flags_a": [[1, 2]],
            "recency_surface_flags_a": [[1, 5]],
            "tokens_b": [[4]],
            "roles_b": [[ROLE_RETURNER]],
            "surface_flags_b": [[1]],
            "recency_surface_flags_b": [[1]],
            "history_a_tokens": [2],
            "history_b_tokens": [1],
            "history_a_points": [10],
            "history_b_points": [5],
            "winner_is_a": [1],
            "target_total_points": [100.0],
        }
    )

    embeddings = predict_text_history_player_embeddings(
        model, examples, batch_size=2, split_name="test"
    )

    assert embeddings["player_name"].tolist() == ["A", "B"]
    assert embeddings["player_side"].tolist() == ["a", "b"]
    assert embeddings["player_won"].tolist() == [1, 0]
    assert [column for column in embeddings.columns if column.startswith("emb_")] == [
        f"emb_{idx}" for idx in range(8)
    ]


def test_predict_text_history_cross_encoder_exports_sparse_head_diagnostics():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )
    examples = pd.DataFrame(
        {
            "match_id": ["m1"],
            "match_date": pd.to_datetime(["2020-01-01"]),
            "year": [2020],
            "player_a_name": ["A"],
            "player_b_name": ["B"],
            "surface": ["Hard"],
            "surface_id": [0],
            "age_bucket_a": [3],
            "age_bucket_b": [4],
            "height_bucket_a": [3],
            "height_bucket_b": [2],
            "hand_a": [0],
            "hand_b": [1],
            "season_id": [1],
            "round_id": [6],
            "tour_id": [1],
            "same_country_flag": [0],
            "tokens_a": [[2, 3]],
            "roles_a": [[ROLE_SERVER, ROLE_RETURNER]],
            "surface_flags_a": [[1, 2]],
            "recency_surface_flags_a": [[1, 5]],
            "tokens_b": [[4, 5]],
            "roles_b": [[ROLE_RETURNER, ROLE_SERVER]],
            "surface_flags_b": [[1, 1]],
            "recency_surface_flags_b": [[1, 2]],
            "history_a_tokens": [2],
            "history_b_tokens": [2],
            "history_a_points": [10],
            "history_b_points": [600],
            "winner_is_a": [1],
            "target_total_points": [100.0],
        }
    )

    predictions = predict_text_history_cross_encoder(
        model, examples, target_mean=100.0, target_std=20.0, batch_size=2, split_name="test"
    )

    assert predictions["base_winner_probability"].between(0.0, 1.0).all()
    assert predictions["sparse_winner_probability"].between(0.0, 1.0).all()
    assert predictions["sparse_winner_gate"].between(0.0, 1.0).all()
    assert predictions["cold_start_gate_a"].between(0.0, 1.0).all()
    assert predictions["cold_start_gate_b"].between(0.0, 1.0).all()
    assert predictions["summary_gate_a"].between(0.0, 1.0).all()
    assert predictions["summary_gate_b"].between(0.0, 1.0).all()
    assert predictions["sparse_winner_gate"].iloc[0] > 0.0
    assert predictions["cold_start_gate_a"].iloc[0] > 0.0
    assert predictions["cold_start_gate_b"].iloc[0] == 0.0
    assert predictions["summary_gate_a"].iloc[0] > 0.0
    assert predictions["summary_gate_b"].iloc[0] == 0.0


def test_evaluate_player_embedding_diagnostics_uses_prior_star_rows_only():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "split": ["test", "test", "test"],
            "player_name": ["Star", "Prospect", "Other"],
            "surface": ["Hard", "Hard", "Clay"],
            "history_points": [100, 50, 70],
            "emb_0": [1.0, 0.9, -1.0],
            "emb_1": [0.0, 0.1, 0.0],
        }
    )

    diagnostics = evaluate_player_embedding_diagnostics(embeddings, {"Star"})

    assert diagnostics["rows_with_prior_star_reference"] == 2
    assert diagnostics["top_non_star_latest_rows"][0]["player_name"] == "Prospect"
    assert diagnostics["top_non_star_latest_rows"][0]["nearest_prior_star_name"] == "Star"


def test_evaluate_future_star_potential_scores_stars_against_other_prior_stars():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
            "split": ["test", "test", "test"],
            "player_name": ["Star A", "Star B", "Control"],
            "surface": ["Hard", "Hard", "Hard"],
            "history_points": [100, 120, 130],
            "emb_0": [1.0, 0.99, 0.0],
            "emb_1": [0.0, 0.01, 1.0],
        }
    )

    diagnostics = evaluate_future_star_potential(embeddings, {"Star A", "Star B"})

    assert diagnostics["all_rows"]["positive_rows"] == 1
    assert diagnostics["all_rows"]["negative_rows"] == 1
    assert diagnostics["all_rows"]["roc_auc"] == 1.0
    assert diagnostics["top_scored_rows"][0]["player_name"] == "Star B"
    assert diagnostics["top_scored_rows"][0]["nearest_prior_star_name"] == "Star A"


def test_evaluate_heldout_star_potential_excludes_reference_stars_from_candidates():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4"],
            "match_date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "split": ["test", "test", "test", "test"],
            "player_name": ["Anchor A", "Heldout B", "Heldout C", "Control"],
            "surface": ["Hard", "Hard", "Hard", "Hard"],
            "history_points": [100, 120, 130, 140],
            "emb_0": [1.0, 0.99, 0.98, 0.0],
            "emb_1": [0.0, 0.01, 0.02, 1.0],
        }
    )

    diagnostics = evaluate_heldout_star_potential(
        embeddings, {"Anchor A", "Heldout B", "Heldout C"}, folds=2
    )

    assert diagnostics["folds"] == 2
    assert diagnostics["macro_average"]["all_rows"]["positive_rows"] >= 1
    for fold in diagnostics["fold_results"]:
        heldout = set(fold["heldout_star_player_names"])
        for row in fold["top_scored_rows"]:
            if row["future_star_label"] == 1:
                assert row["player_name"] in heldout
            else:
                assert row["player_name"] == "Control"


def test_evaluate_player_identity_contrastive_diagnostics_retrieves_prior_same_player():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4"],
            "match_date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "player_side": ["a", "a", "a", "a"],
            "split": ["test", "test", "test", "test"],
            "player_name": ["A", "B", "A", "B"],
            "surface": ["Hard", "Hard", "Hard", "Hard"],
            "history_points": [10, 10, 20, 20],
            "emb_0": [1.0, 0.0, 0.99, 0.05],
            "emb_1": [0.0, 1.0, 0.01, 0.95],
        }
    )

    diagnostics = evaluate_player_identity_contrastive_diagnostics(
        embeddings, min_prior_players=2
    )

    assert diagnostics["scored_rows"] == 2
    assert diagnostics["overall"]["top1_accuracy"] == 1.0
    assert diagnostics["overall"]["mean_similarity_margin"] > 0.8
    assert diagnostics["best_margins"][0]["same_player_rank"] == 1


def test_same_player_contrastive_loss_uses_only_rows_with_positive_pairs():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )

    loss, positive_rows = same_player_contrastive_loss(
        embeddings, ["A", "A", "B", "C"], temperature=0.2
    )
    empty_loss, empty_rows = same_player_contrastive_loss(
        embeddings, ["A", "B", "C", "D"], temperature=0.2
    )

    assert positive_rows == 2
    assert loss.item() > 0.0
    assert empty_rows == 0
    assert empty_loss.item() == 0.0


def test_sparse_summary_contrastive_loss_uses_only_sparse_positive_rows():
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )

    loss, positive_rows = sparse_summary_contrastive_loss(
        embeddings,
        ["A", "A", "B", "B"],
        torch.tensor([0, 1, 0, 3]),
        temperature=0.2,
    )
    deep_only_loss, deep_only_rows = sparse_summary_contrastive_loss(
        embeddings,
        ["A", "A", "B", "B"],
        torch.tensor([2, 3, 2, 3]),
        temperature=0.2,
    )

    assert positive_rows == 2
    assert loss.item() > 0.0
    assert deep_only_rows == 0
    assert deep_only_loss.item() == 0.0


def test_sparse_summary_trajectory_loss_uses_sparse_player_sides_only():
    output = {
        "summary_winner_logit_a": torch.tensor([0.8, -0.3, 0.2]),
        "summary_winner_logit_b": torch.tensor([-0.7, 0.4, -0.1]),
        "summary_total_points_a": torch.tensor([0.1, -0.2, 0.0]),
        "summary_total_points_b": torch.tensor([0.2, -0.1, 0.3]),
    }
    batch = {
        "winner": torch.tensor([1.0, 0.0, 1.0]),
        "history_depth_bucket_a": torch.tensor([0, 2, 3]),
        "history_depth_bucket_b": torch.tensor([2, 1, 3]),
        "future_win_rate_a": torch.tensor([1.0, 0.0, 0.5]),
        "future_win_rate_b": torch.tensor([0.0, 1.0, 0.5]),
        "future_total_points_a": torch.tensor([100.0, 90.0, 95.0]),
        "future_total_points_b": torch.tensor([80.0, 110.0, 105.0]),
        "future_trajectory_mask_a": torch.tensor([1.0, 1.0, 0.0]),
        "future_trajectory_mask_b": torch.tensor([0.0, 1.0, 0.0]),
    }
    no_sparse_batch = {
        "winner": torch.tensor([1.0, 0.0, 1.0]),
        "history_depth_bucket_a": torch.tensor([2, 2, 3]),
        "history_depth_bucket_b": torch.tensor([2, 3, 3]),
        "future_win_rate_a": torch.tensor([1.0, 0.0, 0.5]),
        "future_win_rate_b": torch.tensor([0.0, 1.0, 0.5]),
        "future_total_points_a": torch.tensor([100.0, 90.0, 95.0]),
        "future_total_points_b": torch.tensor([80.0, 110.0, 105.0]),
        "future_trajectory_mask_a": torch.tensor([1.0, 1.0, 1.0]),
        "future_trajectory_mask_b": torch.tensor([1.0, 1.0, 1.0]),
    }
    winner_loss = torch.nn.BCEWithLogitsLoss()
    points_loss = torch.nn.SmoothL1Loss()

    loss, rows = sparse_summary_trajectory_loss(
        output,
        batch,
        winner_loss,
        points_loss,
        100.0,
        20.0,
    )
    no_sparse_loss, no_sparse_rows = sparse_summary_trajectory_loss(
        output,
        no_sparse_batch,
        winner_loss,
        points_loss,
        100.0,
        20.0,
    )

    assert rows == 2
    assert loss.item() > 0.0
    assert no_sparse_rows == 0
    assert no_sparse_loss.item() == 0.0


def test_add_star_potential_targets_labels_both_player_sides():
    examples = pd.DataFrame(
        {
            "player_a_name": ["Star", "Control"],
            "player_b_name": ["Control", "Star"],
        }
    )

    labelled = add_star_potential_targets(examples, {"Star"})

    assert labelled["future_star_label_a"].tolist() == [1.0, 0.0]
    assert labelled["future_star_label_b"].tolist() == [0.0, 1.0]


def test_summary_potential_loss_can_focus_on_sparse_histories():
    output = {
        "summary_potential_logit_a": torch.tensor([0.5, -0.5]),
        "summary_potential_logit_b": torch.tensor([-0.25, 0.25]),
    }
    batch = {
        "future_star_label_a": torch.tensor([1.0, 1.0]),
        "future_star_label_b": torch.tensor([0.0, 0.0]),
        "history_depth_bucket_a": torch.tensor([0, 2]),
        "history_depth_bucket_b": torch.tensor([1, 3]),
    }

    loss, rows, positive_rows = summary_potential_loss(
        output,
        batch,
        torch.nn.BCEWithLogitsLoss(),
        early_only=True,
    )
    all_loss, all_rows, all_positive_rows = summary_potential_loss(
        output,
        batch,
        torch.nn.BCEWithLogitsLoss(),
        early_only=False,
    )

    assert rows == 2
    assert positive_rows == 1
    assert all_rows == 4
    assert all_positive_rows == 2
    assert torch.isfinite(loss)
    assert torch.isfinite(all_loss)


def test_summary_potential_ranking_loss_requires_positive_and_negative_rows():
    output = {
        "summary_potential_logit_a": torch.tensor([1.0, 0.5, -0.5]),
        "summary_potential_logit_b": torch.tensor([-1.0, 0.25, -0.25]),
    }
    batch = {
        "future_star_label_a": torch.tensor([1.0, 1.0, 1.0]),
        "future_star_label_b": torch.tensor([0.0, 0.0, 0.0]),
        "history_depth_bucket_a": torch.tensor([0, 2, 3]),
        "history_depth_bucket_b": torch.tensor([1, 2, 3]),
    }

    loss, rows, positive_rows = summary_potential_ranking_loss(
        output,
        batch,
        early_only=True,
    )
    all_loss, all_rows, all_positive_rows = summary_potential_ranking_loss(
        output,
        batch,
        early_only=False,
    )
    no_comparison_loss, no_comparison_rows, no_comparison_positive_rows = (
        summary_potential_ranking_loss(
            output,
            {
                **batch,
                "future_star_label_b": torch.tensor([1.0, 1.0, 1.0]),
            },
            early_only=False,
        )
    )

    assert rows == 2
    assert positive_rows == 1
    assert all_rows == 6
    assert all_positive_rows == 3
    assert no_comparison_rows == 0
    assert no_comparison_positive_rows == 6
    assert no_comparison_loss.item() == 0.0
    assert torch.isfinite(loss)
    assert torch.isfinite(all_loss)


def test_sparse_summary_future_profile_ranking_loss_uses_sparse_future_rows():
    output = {
        "summary_winner_logit_a": torch.tensor([1.0, -1.0, 0.0]),
        "summary_winner_logit_b": torch.tensor([-1.0, 1.0, 0.5]),
        "summary_total_points_a": torch.tensor([-0.5, 0.5, 0.0]),
        "summary_total_points_b": torch.tensor([0.5, -0.5, 0.3]),
    }
    batch = {
        "history_depth_bucket_a": torch.tensor([0, 2, 3]),
        "history_depth_bucket_b": torch.tensor([2, 1, 3]),
        "future_win_rate_a": torch.tensor([0.9, 0.1, 0.5]),
        "future_win_rate_b": torch.tensor([0.2, 0.8, 0.6]),
        "future_total_points_a": torch.tensor([90.0, 110.0, 100.0]),
        "future_total_points_b": torch.tensor([110.0, 90.0, 106.0]),
        "future_trajectory_mask_a": torch.tensor([1.0, 1.0, 0.0]),
        "future_trajectory_mask_b": torch.tensor([0.0, 1.0, 1.0]),
    }
    one_valid_batch = {
        **batch,
        "history_depth_bucket_b": torch.tensor([2, 2, 3]),
    }

    loss, rows = sparse_summary_future_profile_ranking_loss(
        output, batch, target_mean=100.0, target_std=20.0, temperature=0.2
    )
    one_valid_loss, one_valid_rows = sparse_summary_future_profile_ranking_loss(
        output, one_valid_batch, target_mean=100.0, target_std=20.0, temperature=0.2
    )

    assert rows == 2
    assert loss.item() > 0.0
    assert one_valid_rows == 0
    assert one_valid_loss.item() == 0.0


def test_sparse_summary_future_text_ranking_loss_uses_sparse_future_text_rows():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=20, token_dim=8, nheads=2, max_history_tokens=4)
    )
    output = {
        "player_a_summary_embedding": torch.randn(3, 8),
        "player_b_summary_embedding": torch.randn(3, 8),
    }
    batch = {
        "history_depth_bucket_a": torch.tensor([0, 2, 3]),
        "history_depth_bucket_b": torch.tensor([2, 1, 3]),
        "future_tokens_a": torch.tensor([[2, 3], [4, 0], [0, 0]]),
        "future_roles_a": torch.tensor([[ROLE_SERVER, ROLE_RETURNER], [ROLE_SERVER, 0], [0, 0]]),
        "future_surface_flags_a": torch.tensor([[1, 1], [1, 0], [0, 0]]),
        "future_recency_surface_flags_a": torch.tensor([[1, 2], [1, 0], [0, 0]]),
        "future_mask_a": torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
        "future_text_mask_a": torch.tensor([1.0, 1.0, 0.0]),
        "future_tokens_b": torch.tensor([[5, 0], [6, 7], [8, 0]]),
        "future_roles_b": torch.tensor([[ROLE_RETURNER, 0], [ROLE_SERVER, ROLE_RETURNER], [ROLE_SERVER, 0]]),
        "future_surface_flags_b": torch.tensor([[1, 0], [2, 1], [1, 0]]),
        "future_recency_surface_flags_b": torch.tensor([[1, 0], [5, 1], [1, 0]]),
        "future_mask_b": torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0]]),
        "future_text_mask_b": torch.tensor([0.0, 1.0, 1.0]),
    }
    one_valid_batch = {
        **batch,
        "history_depth_bucket_b": torch.tensor([2, 2, 3]),
    }

    loss, rows = sparse_summary_future_text_ranking_loss(
        model, output, batch, temperature=0.2
    )
    one_valid_loss, one_valid_rows = sparse_summary_future_text_ranking_loss(
        model, output, one_valid_batch, temperature=0.2
    )

    assert rows == 2
    assert loss.item() > 0.0
    assert one_valid_rows == 0
    assert one_valid_loss.item() == 0.0


def test_add_future_trajectory_targets_uses_next_player_appearances_only():
    examples = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4"],
            "match_date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "player_a_name": ["A", "A", "C", "A"],
            "player_b_name": ["B", "C", "A", "D"],
            "winner_is_a": [1, 0, 0, 1],
            "target_total_points": [80.0, 100.0, 120.0, 140.0],
        }
    )

    labelled = add_future_trajectory_targets(examples, future_window_matches=2)

    first = labelled[labelled["match_id"] == "m1"].iloc[0]
    second = labelled[labelled["match_id"] == "m2"].iloc[0]
    fourth = labelled[labelled["match_id"] == "m4"].iloc[0]
    assert first["future_trajectory_mask_a"] == 1.0
    assert first["future_win_rate_a"] == 0.5
    assert first["future_total_points_a"] == 110.0
    assert first["future_trajectory_mask_b"] == 0.0
    assert second["future_trajectory_mask_a"] == 1.0
    assert second["future_win_rate_a"] == 1.0
    assert fourth["future_trajectory_mask_a"] == 0.0


def test_add_future_text_window_targets_uses_next_player_match_tokens_only():
    examples = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4"],
            "match_date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "player_a_name": ["A", "A", "C", "A"],
            "player_b_name": ["B", "C", "A", "D"],
            "surface_id": [0, 0, 1, 0],
            "target_tokens_a": [[10], [20, 21], [30], [40]],
            "target_roles_a": [[ROLE_SERVER], [ROLE_RETURNER, ROLE_SERVER], [ROLE_SERVER], [ROLE_SERVER]],
            "target_surfaces_a": [[0], [0, 0], [1], [0]],
            "target_dates_a": [
                [pd.Timestamp("2020-01-01")],
                [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-02")],
                [pd.Timestamp("2020-01-03")],
                [pd.Timestamp("2020-01-04")],
            ],
            "target_tokens_b": [[11], [22], [31, 32], [41]],
            "target_roles_b": [[ROLE_RETURNER], [ROLE_SERVER], [ROLE_RETURNER, ROLE_SERVER], [ROLE_RETURNER]],
            "target_surfaces_b": [[0], [0], [1, 1], [0]],
            "target_dates_b": [
                [pd.Timestamp("2020-01-01")],
                [pd.Timestamp("2020-01-02")],
                [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-03")],
                [pd.Timestamp("2020-01-04")],
            ],
        }
    )

    labelled = add_future_text_window_targets(
        examples, future_window_matches=2, max_future_tokens=3
    )

    first = labelled[labelled["match_id"] == "m1"].iloc[0]
    second = labelled[labelled["match_id"] == "m2"].iloc[0]
    fourth = labelled[labelled["match_id"] == "m4"].iloc[0]
    assert first["future_text_mask_a"] == 1.0
    assert first["future_tokens_a"] == [20, 21, 31]
    assert first["future_roles_a"] == [ROLE_RETURNER, ROLE_SERVER, ROLE_RETURNER]
    assert first["future_surface_flags_a"] == [1, 1, 2]
    assert first["future_text_mask_b"] == 0.0
    assert second["future_tokens_a"] == [31, 32, 40]
    assert fourth["future_text_mask_a"] == 0.0


def test_freeze_sparse_summary_encoder_leaves_matchup_heads_trainable():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )

    freeze_sparse_summary_encoder(model)

    assert not model.summary_queries.requires_grad
    assert not model.token_embedding.weight.requires_grad
    assert not model.history_encoder.layers[0].linear1.weight.requires_grad
    assert not model.summary_attention.in_proj_weight.requires_grad
    assert model.cross_attention.in_proj_weight.requires_grad
    assert model.winner_head[0].weight.requires_grad
    assert model.points_head[0].weight.requires_grad


def test_freeze_sparse_summary_path_leaves_history_encoder_trainable():
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=10, token_dim=8, nheads=2, max_history_tokens=4)
    )

    freeze_sparse_summary_path(model)

    assert not model.summary_queries.requires_grad
    assert not model.summary_attention.in_proj_weight.requires_grad
    assert not model.summary_delta[0].weight.requires_grad
    assert not model.summary_gate[0].weight.requires_grad
    assert model.token_embedding.weight.requires_grad
    assert model.history_encoder.layers[0].linear1.weight.requires_grad
    assert model.cross_attention.in_proj_weight.requires_grad
    assert model.winner_head[0].weight.requires_grad


def test_pretrain_sparse_summary_embeddings_records_positive_rows():
    examples = pd.DataFrame(
        {
            "player_a_name": ["A", "A", "C", "D"],
            "player_b_name": ["B", "C", "D", "E"],
            "tokens_a": [[2, 3], [2, 4], [5, 6], [7, 8]],
            "roles_a": [[ROLE_SERVER, ROLE_RETURNER]] * 4,
            "surface_flags_a": [[1, 1]] * 4,
            "recency_surface_flags_a": [[1, 2]] * 4,
            "tokens_b": [[4, 5], [6, 7], [8, 9], [2, 5]],
            "roles_b": [[ROLE_RETURNER, ROLE_SERVER]] * 4,
            "surface_flags_b": [[1, 2]] * 4,
            "recency_surface_flags_b": [[2, 3]] * 4,
            "surface_id": [0, 0, 0, 0],
            "age_bucket_a": [3, 3, 4, 4],
            "age_bucket_b": [4, 4, 4, 4],
            "height_bucket_a": [3, 3, 3, 3],
            "height_bucket_b": [3, 3, 3, 3],
            "hand_a": [0, 0, 1, 1],
            "hand_b": [1, 1, 1, 1],
            "history_a_points": [20, 30, 40, 50],
            "history_b_points": [25, 35, 45, 55],
            "season_id": [1, 1, 1, 1],
            "round_id": [6, 6, 6, 6],
            "tour_id": [1, 1, 1, 1],
            "same_country_flag": [0, 0, 0, 0],
            "winner_is_a": [1, 0, 1, 0],
            "target_total_points": [100.0, 90.0, 110.0, 95.0],
        }
    )
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=12, token_dim=8, nheads=2, max_history_tokens=4)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    metrics = pretrain_sparse_summary_embeddings(
        model,
        TextHistoryMatchDataset(examples),
        examples,
        optimizer,
        epochs=1,
        batch_size=4,
        pairs_per_player=2,
        temperature=0.2,
    )

    assert metrics["enabled"]
    assert metrics["epoch_positive_rows"][0] > 0
    assert metrics["epoch_losses"][0] is not None


def test_pretrain_sparse_summary_future_text_windows_records_positive_rows():
    examples = pd.DataFrame(
        {
            "player_a_name": ["A", "C"],
            "player_b_name": ["B", "D"],
            "tokens_a": [[2, 3], [5, 6]],
            "roles_a": [[ROLE_SERVER, ROLE_RETURNER], [ROLE_SERVER, ROLE_RETURNER]],
            "surface_flags_a": [[1, 1], [1, 2]],
            "recency_surface_flags_a": [[1, 2], [1, 5]],
            "tokens_b": [[4, 5], [7, 8]],
            "roles_b": [[ROLE_RETURNER, ROLE_SERVER], [ROLE_RETURNER, ROLE_SERVER]],
            "surface_flags_b": [[1, 2], [1, 1]],
            "recency_surface_flags_b": [[2, 3], [2, 3]],
            "surface_id": [0, 0],
            "age_bucket_a": [3, 4],
            "age_bucket_b": [4, 4],
            "height_bucket_a": [3, 3],
            "height_bucket_b": [3, 3],
            "hand_a": [0, 1],
            "hand_b": [1, 1],
            "history_a_points": [20, 30],
            "history_b_points": [600, 700],
            "season_id": [1, 1],
            "round_id": [6, 6],
            "tour_id": [1, 1],
            "same_country_flag": [0, 0],
            "winner_is_a": [1, 0],
            "target_total_points": [100.0, 90.0],
            "future_tokens_a": [[9, 10], [11, 12]],
            "future_roles_a": [[ROLE_SERVER, ROLE_RETURNER], [ROLE_RETURNER, ROLE_SERVER]],
            "future_surface_flags_a": [[1, 1], [2, 1]],
            "future_recency_surface_flags_a": [[1, 2], [5, 1]],
            "future_text_mask_a": [1.0, 1.0],
            "future_tokens_b": [[], []],
            "future_roles_b": [[], []],
            "future_surface_flags_b": [[], []],
            "future_recency_surface_flags_b": [[], []],
            "future_text_mask_b": [0.0, 0.0],
        }
    )
    model = TextHistoryCrossEncoder(
        TextHistoryCrossEncoderConfig(vocab_size=16, token_dim=8, nheads=2, max_history_tokens=4)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    metrics = pretrain_sparse_summary_future_text_windows(
        model,
        TextHistoryMatchDataset(examples),
        optimizer,
        epochs=1,
        batch_size=2,
        temperature=0.2,
    )

    assert metrics["enabled"]
    assert metrics["epoch_positive_rows"][0] == 2
    assert metrics["epoch_losses"][0] is not None


def test_build_player_grouped_batch_indices_creates_same_player_positive_rows():
    examples = pd.DataFrame(
        {
            "player_a_name": ["A", "A", "A", "B", "C", "D"],
            "player_b_name": ["X", "Y", "Z", "Y", "Z", "X"],
        }
    )

    batches = build_player_grouped_batch_indices(
        examples, batch_size=4, pairs_per_player=2, seed=7
    )

    assert batches
    for batch in batches:
        assert len(batch) <= 4
        player_counts = {}
        for row_idx in batch:
            row = examples.iloc[row_idx]
            for player in (row["player_a_name"], row["player_b_name"]):
                player_counts[player] = player_counts.get(player, 0) + 1
        assert max(player_counts.values()) >= 2


def test_build_player_history_view_pairs_splits_prior_history_into_time_windows():
    examples = pd.DataFrame(
        {
            "player_a_name": ["A"],
            "player_b_name": ["B"],
            "tokens_a": [[1, 2, 3, 4, 5, 6, 7, 8]],
            "roles_a": [[ROLE_SERVER] * 8],
            "surface_flags_a": [[1, 1, 2, 2, 1, 1, 2, 2]],
            "recency_surface_flags_a": [[3, 3, 4, 4, 5, 5, 6, 6]],
            "history_a_points": [80],
            "tokens_b": [[9, 10, 11]],
            "roles_b": [[ROLE_RETURNER] * 3],
            "surface_flags_b": [[1, 1, 1]],
            "recency_surface_flags_b": [[1, 1, 1]],
            "history_b_points": [30],
            "age_bucket_a": [3],
            "age_bucket_b": [4],
            "height_bucket_a": [3],
            "height_bucket_b": [2],
            "hand_a": [0],
            "hand_b": [1],
            "surface_id": [0],
            "tour_id": [1],
        }
    )

    pairs = build_player_history_view_pairs(examples, min_view_tokens=2, max_view_tokens=3)

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["player_name"] == "A"
    assert row["tokens_left"] == [2, 3, 4]
    assert row["tokens_right"] == [6, 7, 8]
    assert row["recency_surface_flags_left"] == [3, 4, 4]
    assert row["recency_surface_flags_right"] == [5, 6, 6]
    assert row["surface_id"] == 0
    assert row["tour_id"] == 1
    assert row["history_depth_bucket"] == 0


def test_build_hard_negative_view_batch_indices_groups_similar_different_players():
    view_pairs = pd.DataFrame(
        {
            "player_name": ["A", "B", "C", "D", "E"],
            "surface_id": [0, 0, 0, 1, 1],
            "tour_id": [1, 1, 1, 2, 2],
            "hand": [0, 0, 0, 1, 1],
            "history_depth_bucket": [1, 1, 1, 2, 2],
        }
    )

    batches = build_hard_negative_view_batch_indices(view_pairs, batch_size=3, seed=11)

    assert batches
    first_batch = view_pairs.iloc[batches[0]]
    assert first_batch["player_name"].nunique() >= 2
    duplicated_context = first_batch.duplicated(
        ["surface_id", "tour_id", "hand", "history_depth_bucket"], keep=False
    )
    assert bool(duplicated_context.any())


def test_paired_player_view_contrastive_loss_uses_same_player_positives():
    left = torch.tensor(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
        ]
    )
    right = torch.tensor(
        [
            [0.9, 0.1],
            [1.0, 0.0],
            [0.1, 0.9],
        ]
    )

    loss, positive_rows = paired_player_view_contrastive_loss(
        left, right, ["A", "A", "B"], temperature=0.2
    )

    assert positive_rows == 3
    assert loss.item() > 0.0


def test_history_depth_contrastive_weights_upweight_early_rows():
    weights = history_depth_contrastive_weights(
        torch.tensor([0, 1, 2, 3]), early_history_weight=3.0
    )

    assert weights.tolist() == [3.0, 3.0, 1.0, 1.0]


def test_target_slice_loss_weights_upweight_reliable_slice_gates():
    weights, rows = target_slice_loss_weights(
        {
            "winner": torch.ones(4),
            "surface": torch.tensor([2, 0, 2, 1]),
            "history_depth_bucket_a": torch.tensor([1, 1, 0, 1]),
            "history_depth_bucket_b": torch.tensor([1, 1, 0, 1]),
            "total_points": torch.tensor([150.0, 100.0, 100.0, 150.0]),
        },
        target_slice_weight=3.0,
    )

    assert rows == 2
    assert weights.tolist() == [3.0, 3.0, 1.0, 1.0]


def test_paired_player_view_contrastive_loss_accepts_history_depth_weights():
    left = torch.tensor(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
            [0.1, 0.9],
        ]
    )
    right = torch.tensor(
        [
            [0.9, 0.1],
            [1.0, 0.0],
            [0.1, 0.9],
            [0.0, 1.0],
        ]
    )

    weighted_loss, positive_rows = paired_player_view_contrastive_loss(
        left,
        right,
        ["A", "A", "B", "B"],
        temperature=0.2,
        history_depth_buckets=torch.tensor([0, 0, 3, 3]),
        early_history_weight=4.0,
    )
    plain_loss, _ = paired_player_view_contrastive_loss(
        left,
        right,
        ["A", "A", "B", "B"],
        temperature=0.2,
        history_depth_buckets=torch.tensor([0, 0, 3, 3]),
        early_history_weight=1.0,
    )

    assert positive_rows == 4
    assert weighted_loss.item() > 0.0
    assert weighted_loss.item() != plain_loss.item()


def test_collate_player_history_views_pads_both_views():
    batch = collate_player_history_views(
        [
            {
                "player_name": "A",
                "tokens_left": [2, 3],
                "roles_left": [ROLE_SERVER, ROLE_RETURNER],
                "surface_flags_left": [1, 2],
                "recency_surface_flags_left": [1, 5],
                "tokens_right": [4],
                "roles_right": [ROLE_RETURNER],
                "surface_flags_right": [1],
                "recency_surface_flags_right": [2],
                "age_bucket": 3,
                "height_bucket": 4,
                "hand": 0,
                "surface_id": 0,
                "tour_id": 1,
                "history_depth_bucket": 1,
            },
            {
                "player_name": "B",
                "tokens_left": [5],
                "roles_left": [ROLE_SERVER],
                "surface_flags_left": [2],
                "recency_surface_flags_left": [8],
                "tokens_right": [6, 7],
                "roles_right": [ROLE_RETURNER, ROLE_SERVER],
                "surface_flags_right": [1, 1],
                "recency_surface_flags_right": [2, 3],
                "age_bucket": 4,
                "height_bucket": 2,
                "hand": 0,
                "surface_id": 0,
                "tour_id": 1,
                "history_depth_bucket": 1,
            },
        ]
    )

    assert batch["tokens_left"].shape == torch.Size([2, 2])
    assert batch["mask_left"].tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert batch["mask_right"].tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert batch["recency_surface_flags_right"].tolist() == [[2, 0], [2, 3]]
    assert batch_has_hard_negative_context(batch)
    assert batch["player_name"] == ["A", "B"]


def test_build_text_history_examples_uses_only_prior_matches(tmp_path):
    event_data = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "surface": ["Hard", "Hard"],
            "token_ids": [[2, 3], [9, 9]],
            "server_player_number": [1, 2],
            "point_winner_player_number": [1, 2],
        }
    )
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "player_1_name": ["A", "A"],
            "player_2_name": ["B", "B"],
        }
    )
    match_features = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "year": [2020, 2020],
            "player_a_name": ["A", "A"],
            "player_b_name": ["B", "B"],
            "surface": ["Hard", "Hard"],
            "winner_is_a": [1, 0],
            "target_total_points": [90, 110],
        }
    )
    event_path = tmp_path / "events.parquet"
    matches_path = tmp_path / "matches.parquet"
    features_path = tmp_path / "features.parquet"
    event_data.to_parquet(event_path, index=False)
    matches.to_parquet(matches_path, index=False)
    match_features.to_parquet(features_path, index=False)

    examples = build_text_history_examples(
        event_path,
        matches_path,
        features_path,
        max_history_tokens=8,
        min_history_tokens=1,
        start_year=2020,
    )

    assert examples["match_id"].tolist() == ["m2"]
    assert examples.iloc[0]["tokens_a"] == [2, 3]
    assert examples.iloc[0]["roles_a"] == [ROLE_SERVER, ROLE_SERVER]
    assert examples.iloc[0]["surface_flags_a"] == [1, 1]
    assert examples.iloc[0]["recency_surface_flags_a"] == [1, 1]
    assert examples.iloc[0]["tokens_b"] == [2, 3]
    assert examples.iloc[0]["roles_b"] == [ROLE_RETURNER, ROLE_RETURNER]


def test_build_text_history_examples_surface_recency_flags_cross_surface_and_age(tmp_path):
    event_data = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "match_date": pd.to_datetime(["2019-01-01", "2020-01-01", "2020-06-01"]),
            "surface": ["Clay", "Hard", "Clay"],
            "token_ids": [[2], [3], [9]],
            "server_player_number": [1, 1, 2],
            "point_winner_player_number": [1, 1, 2],
        }
    )
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "player_1_name": ["A", "A", "A"],
            "player_2_name": ["B", "B", "B"],
        }
    )
    match_features = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "match_date": pd.to_datetime(["2019-01-01", "2020-01-01", "2020-06-01"]),
            "year": [2019, 2020, 2020],
            "player_a_name": ["A", "A", "A"],
            "player_b_name": ["B", "B", "B"],
            "surface": ["Clay", "Hard", "Clay"],
            "round": ["R64", "QF", "F"],
            "tour": ["m", "m", "m"],
            "player_a_age": [25.0, 26.0, 26.5],
            "player_b_age": [29.0, 30.0, 30.5],
            "player_a_height": [188.0, 188.0, 188.0],
            "player_b_height": [175.0, 175.0, 175.0],
            "player_a_hand": [0, 0, 0],
            "player_b_hand": [1, 1, 1],
            "same_country": [0, 0, 0],
            "winner_is_a": [1, 1, 0],
            "target_total_points": [90, 95, 110],
        }
    )
    event_path = tmp_path / "events.parquet"
    matches_path = tmp_path / "matches.parquet"
    features_path = tmp_path / "features.parquet"
    event_data.to_parquet(event_path, index=False)
    matches.to_parquet(matches_path, index=False)
    match_features.to_parquet(features_path, index=False)

    examples = build_text_history_examples(
        event_path,
        matches_path,
        features_path,
        max_history_tokens=8,
        min_history_tokens=1,
        start_year=2019,
    )

    third_match = examples[examples["match_id"] == "m3"].iloc[0]
    assert third_match["tokens_a"] == [2, 3]
    assert third_match["surface_flags_a"] == [1, 2]
    assert third_match["recency_surface_flags_a"] == [3, 6]
    assert third_match["age_bucket_a"] == 3
    assert third_match["height_bucket_b"] == 2
    assert third_match["hand_b"] == 1
    assert third_match["season_id"] == 2
    assert third_match["round_id"] == 8
    assert third_match["tour_id"] == 1


def test_evaluate_text_history_slices_reports_surface_and_complexity():
    predictions = pd.DataFrame(
        {
            "winner_is_a": [1, 0, 1, 0, 1, 0],
            "winner_prediction": [1, 1, 1, 0, 1, 0],
            "winner_probability": [0.8, 0.6, 0.7, 0.3, 0.8, 0.2],
            "total_points_absolute_error": [5.0, 10.0, 3.0, 7.0, 4.0, 6.0],
            "surface": ["Hard", "Hard", "Clay", "Clay", "Grass", "Grass"],
            "history_depth_bucket": [
                "100-499",
                "100-499",
                "500-1999",
                "500-1999",
                "100-499",
                "100-499",
            ],
            "complexity_bucket": ["short", "medium", "short", "long", "short", "short"],
        }
    )

    results = evaluate_text_history_slices(predictions, min_rows=2)

    assert results["overall"]["winner_accuracy"] == 5 / 6
    assert set(results["slices"]["surface"]) == {"Hard", "Clay", "Grass"}
    assert "short" in results["slices"]["complexity_bucket"]
    assert (
        results["intersections"]["target_architecture_slices"][
            "grass_100_499_short_medium"
        ]["included"]
        is True
    )
    assert (
        results["intersections"]["surface_history_depth_complexity"][
            "Grass|100-499|short"
        ]["rows"]
        == 2.0
    )
