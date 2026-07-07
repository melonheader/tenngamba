from src.event_dataset import tokenize_events


def test_tokenize_events_normalizes_decoded_event_text():
    tokens = tokenize_events(["first serve: wide serve in", "shot: forehand, winner"])
    assert "first" in tokens
    assert "wide" in tokens
    assert "forehand" in tokens
    assert "winner" in tokens
