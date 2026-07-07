import pandas as pd

from src.event_embedding_features import attach_player_names, aggregate_pre_match_embeddings


def test_attach_player_names_maps_server_and_returner():
    events = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "server_player_number": [1, 2],
            "point_winner_player_number": [2, 1],
        }
    )
    matches = pd.DataFrame(
        {"match_id": ["m1"], "player_1_name": ["A"], "player_2_name": ["B"]}
    )

    attached = attach_player_names(events, matches)

    assert attached.loc[0, "server_name"] == "A"
    assert attached.loc[0, "returner_name"] == "B"
    assert attached.loc[1, "server_name"] == "B"
    assert attached.loc[1, "point_winner_name"] == "A"


def test_aggregate_pre_match_embeddings_is_time_safe():
    match_features = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "player_a_name": ["A", "A"],
            "player_b_name": ["B", "B"],
        }
    )
    encoded_events = pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "match_date": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "server_name": ["A", "B"],
            "returner_name": ["B", "A"],
            "event_embedding": [[1.0, 3.0], [3.0, 5.0]],
        }
    )

    features = aggregate_pre_match_embeddings(match_features, encoded_events)

    first = features.iloc[0]
    second = features.iloc[1]
    assert first["event_a_count"] == 0
    assert first["event_b_count"] == 0
    assert second["event_a_count"] == 2
    assert second["event_b_count"] == 2
    assert second["event_a_emb_0"] == 2.0
