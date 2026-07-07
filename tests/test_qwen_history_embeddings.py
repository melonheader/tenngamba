import numpy as np
import pandas as pd

from src.qwen_history_embeddings import (
    build_qwen_history_matchup_features,
    build_qwen_history_texts,
    embed_history_rows,
    render_history_line,
    run_qwen_history_embedding_matchup,
)


class FakeEmbedder:
    def embed_texts(self, texts):
        rows = []
        counts = []
        for text in texts:
            rows.append(
                [
                    float(len(text)),
                    float(text.count("served:")),
                    float(text.count("returned:")),
                ]
            )
            counts.append(len(text.split()))
        return np.asarray(rows), counts


class FailingEmbedder:
    def embed_texts(self, texts):
        raise AssertionError("cached embeddings should be reused")


def test_qwen_history_texts_do_not_include_target_match_points():
    events = pd.DataFrame(
        [
            _event_row("m1", "2019-01-01", "first match point"),
            _event_row("m2", "2020-01-01", "target match point"),
        ]
    )
    matches = _matches()
    features = pd.DataFrame(
        [
            _feature_row("m1", 2019),
            _feature_row("m2", 2020),
        ]
    )

    rows = build_qwen_history_texts(
        events,
        matches,
        features,
        min_history_points=1,
        validation_year=2020,
        test_year=2021,
    )

    target_rows = rows[rows["match_id"] == "m2"]
    assert len(target_rows) == 2
    assert target_rows["history_text"].str.contains("first match point").all()
    assert not target_rows["history_text"].str.contains("target match point").any()


def test_qwen_history_text_limit_spreads_across_splits():
    events = []
    matches = []
    features = []
    for idx in range(72):
        year = 2017 if idx < 36 else 2019 if idx < 52 else 2021
        match_id = f"m{idx}"
        events.append(_event_row(match_id, f"{year}-01-01", f"point {idx}"))
        matches.append({"match_id": match_id, "player_1_name": "A", "player_2_name": "B"})
        features.append(_feature_row(match_id, year))

    rows = build_qwen_history_texts(
        pd.DataFrame(events),
        pd.DataFrame(matches),
        pd.DataFrame(features),
        min_history_points=1,
        validation_year=2018,
        test_year=2020,
        max_examples=12,
    )

    assert rows["match_id"].nunique() == 12
    assert set(rows["split"]) == {"train", "validation", "test"}


def test_render_history_line_uses_year_surface_role_and_decoded_text():
    event = pd.Series(
        {
            "match_date": pd.Timestamp("2024-05-01"),
            "surface": "Clay",
            "decoded_point_text": "wide serve unreturned",
        }
    )

    assert (
        render_history_line(event, "served")
        == "2024 clay served: wide serve unreturned"
    )


def test_embed_history_rows_drops_raw_text_and_adds_token_counts():
    rows = pd.DataFrame(
        {
            "match_id": ["m1"],
            "match_date": [pd.Timestamp("2020-01-01")],
            "year": [2020],
            "split": ["test"],
            "player_side": ["a"],
            "player_name": ["A"],
            "surface": ["Hard"],
            "winner_is_a": [1],
            "target_total_points": [100.0],
            "history_points": [2],
            "history_text": ["2020 hard served: one\n2020 hard returned: two"],
        }
    )

    embeddings = embed_history_rows(rows, FakeEmbedder(), batch_size=1)

    assert "history_text" not in embeddings.columns
    assert embeddings.loc[0, "text_tokens"] == 8
    assert embeddings.loc[0, "emb_1"] == 1.0
    assert embeddings.loc[0, "emb_2"] == 1.0


def test_build_qwen_history_matchup_features_keeps_embedding_interactions():
    embeddings = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "year": [2020, 2020],
            "split": ["test", "test"],
            "player_side": ["a", "b"],
            "player_name": ["A", "B"],
            "surface": ["Hard", "Hard"],
            "history_points": [10, 20],
            "winner_is_a": [1, 1],
            "target_total_points": [100.0, 100.0],
            "text_tokens": [20, 22],
            "emb_0": [1.0, 0.0],
            "emb_1": [0.0, 1.0],
        }
    )
    match_features = pd.DataFrame({"match_id": ["m1"], "pre_diff_elo": [120.0]})

    features = build_qwen_history_matchup_features(embeddings, match_features)

    assert features.loc[0, "history_points_diff"] == -10.0
    assert features.loc[0, "emb_diff_0"] == 1.0
    assert features.loc[0, "emb_product_1"] == 0.0
    assert features.loc[0, "pre_diff_elo"] == 120.0


def test_run_qwen_history_embedding_matchup_writes_smoke_artifacts(tmp_path):
    events = []
    features = []
    matches = []
    for idx in range(72):
        year = 2017 if idx < 36 else 2019 if idx < 52 else 2021
        match_id = f"m{idx}"
        events.append(_event_row(match_id, f"{year}-01-01", f"point {idx}"))
        features.append(_feature_row(match_id, year, winner_is_a=idx % 2))
        matches.append(
            {
                "match_id": match_id,
                "player_1_name": "A",
                "player_2_name": "B",
            }
        )
    event_path = tmp_path / "events.parquet"
    matches_path = tmp_path / "matches.parquet"
    features_path = tmp_path / "features.parquet"
    pd.DataFrame(events).to_parquet(event_path, index=False)
    pd.DataFrame(matches).to_parquet(matches_path, index=False)
    pd.DataFrame(features).to_parquet(features_path, index=False)

    results = run_qwen_history_embedding_matchup(
        event_path,
        matches_path,
        features_path,
        tmp_path,
        validation_year=2018,
        test_year=2020,
        embedder=FakeEmbedder(),
        qwen_features_path=None,
        event_features_path=None,
        text_history_predictions_path=None,
    )

    assert results["split"]["train_rows"] > 0
    assert (tmp_path / "qwen_history_player_embeddings.parquet").exists()
    assert (tmp_path / "qwen_history_matchup_features.parquet").exists()
    assert (tmp_path / "qwen_history_matchup_results.json").exists()


def test_run_qwen_history_embedding_matchup_reuses_cached_artifacts(tmp_path):
    test_run_qwen_history_embedding_matchup_writes_smoke_artifacts(tmp_path)
    event_path = tmp_path / "events.parquet"
    matches_path = tmp_path / "matches.parquet"
    features_path = tmp_path / "features.parquet"

    results = run_qwen_history_embedding_matchup(
        event_path,
        matches_path,
        features_path,
        tmp_path,
        validation_year=2018,
        test_year=2020,
        embedder=FailingEmbedder(),
        qwen_features_path=None,
        event_features_path=None,
        text_history_predictions_path=None,
    )

    assert results["split"]["test_rows"] > 0


def _event_row(match_id, date, text):
    return {
        "match_id": match_id,
        "match_date": pd.Timestamp(date),
        "surface": "Hard",
        "server_player_number": 1,
        "point_winner_player_number": 1,
        "decoded_point_text": text,
    }


def _matches():
    return pd.DataFrame(
        [
            {"match_id": "m1", "player_1_name": "A", "player_2_name": "B"},
            {"match_id": "m2", "player_1_name": "A", "player_2_name": "B"},
        ]
    )


def _feature_row(match_id, year, winner_is_a=1):
    return {
        "match_id": match_id,
        "match_date": pd.Timestamp(f"{year}-01-01"),
        "year": year,
        "player_a_name": "A",
        "player_b_name": "B",
        "surface": "Hard",
        "winner_is_a": winner_is_a,
        "target_total_points": 100.0 + float(year % 2),
        "pre_diff_elo": 100.0 if winner_is_a else -100.0,
        "surface_encoded": 1,
        "player_a_age": 25,
        "player_b_age": 26,
        "age_diff": -1,
        "player_a_height": 180,
        "player_b_height": 181,
        "height_diff": -1,
        "player_a_hand": 1,
        "player_b_hand": 1,
        "same_country": 0,
        "pre_a_matches": 10,
        "pre_b_matches": 10,
        "pre_a_win_rate": 0.6,
        "pre_b_win_rate": 0.5,
        "pre_a_surface_matches": 5,
        "pre_b_surface_matches": 5,
        "pre_a_surface_win_rate": 0.6,
        "pre_b_surface_win_rate": 0.5,
        "pre_a_elo": 1600,
        "pre_b_elo": 1500,
        "pre_diff_matches": 0,
        "pre_diff_win_rate": 0.1,
        "pre_diff_surface_win_rate": 0.1,
        "tour": "ATP",
        "round": "R32",
    }
