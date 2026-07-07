from src.point_decode import decode_point_fields


def test_decode_two_serve_point_with_approach_and_unforced_error():
    decoded = decode_point_fields("4n", "4b27f3s2f+1f2n@")
    text = decoded.text
    assert "first serve: wide serve, serve fault into the net" in text
    assert "second serve: wide serve in" in text
    assert "backhand groundstroke" in text
    assert "return lands within the service boxes" in text
    assert "approach shot" in text
    assert "shot error into the net" in text
    assert "unforced error" in text


def test_decode_serve_only_ace():
    decoded = decode_point_fields("5*")
    assert "body serve in" in decoded.text
    assert "ace" in decoded.text
