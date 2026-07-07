import pandas as pd

from src.dataset_build import (
    POINT_NOTATION_MAP,
    build_elo_rankings,
    build_match_table,
    build_points_table,
    parse_profile_vars,
    player_profile_key,
)


def test_player_profile_key_removes_spacing_and_accents():
    assert player_profile_key("Carlos Alcaraz") == "CarlosAlcaraz"
    assert player_profile_key("Joao Sousa") == "JoaoSousa"


def test_parse_profile_vars_extracts_tennis_abstract_card_fields():
    html = """
    <script>
    var fullname = 'Jannik Sinner';
    var dob = 20010816;
    var ht = 191;
    var hand = 'R';
    var country = 'ITA';
    var elo_rating = '2320';
    </script>
    """
    parsed = parse_profile_vars(html)
    assert parsed["fullname"] == "Jannik Sinner"
    assert parsed["dob"] == 20010816
    assert parsed["country"] == "ITA"
    assert parsed["elo_rating"] == "2320"


def test_build_points_table_keeps_score_alignment_and_point_text():
    points = pd.DataFrame(
        {
            "match_id": ["m1"],
            "Pt": [1],
            "Set1": [0],
            "Set2": [0],
            "Gm1": [0],
            "Gm2": [0],
            "Pts": ["0-0"],
            "Gm#": [1],
            "TbSet": [False],
            "Svr": [1],
            "1st": ["4b37y"],
            "2nd": [""],
            "Notes": ["rally note"],
            "PtWinner": [1],
            "tour": ["m"],
            "point_era": ["2020s"],
        }
    )
    built = build_points_table(points)
    assert built.loc[0, "game_score_before_point"] == "0-0"
    assert built.loc[0, "point_code"] == "4b37y rally note"
    assert "first serve" in built.loc[0, "point_text"]
    assert "4b37y" in built.loc[0, "point_description"]
    assert "rally note" in built.loc[0, "point_description"]


def test_build_match_table_uses_final_point_as_winner():
    matches = pd.DataFrame(
        {
            "match_id": ["m1"],
            "Player 1": ["Player One"],
            "Player 2": ["Player Two"],
            "Pl 1 hand": ["R"],
            "Pl 2 hand": ["L"],
            "Date": [20260101],
            "Tournament": ["Test"],
            "Round": ["F"],
            "Time": [""],
            "Court": [""],
            "Surface": ["Hard"],
            "Umpire": [""],
            "Best of": [3],
            "Final TB?": [1],
            "Charted by": ["tester"],
            "tour": ["m"],
        }
    )
    points = pd.DataFrame(
        {"match_id": ["m1", "m1"], "Pt": [1, 2], "PtWinner": [1, 2]}
    )
    built = build_match_table(matches, points)
    assert built.loc[0, "winner_name"] == "Player Two"
    assert built.loc[0, "total_points"] == 2


def test_build_elo_rankings_creates_yearly_snapshots():
    matches = pd.DataFrame(
        {
            "match_id": ["a", "b"],
            "match_date": pd.to_datetime(["2024-01-01", "2025-01-01"]),
            "winner_name": ["A", "B"],
            "loser_name": ["B", "A"],
        }
    )
    rankings = build_elo_rankings(matches)
    assert set(rankings["year"]) == {2024, 2025}
    assert {"rank", "player_name", "elo"}.issubset(rankings.columns)


def test_point_notation_map_covers_core_charting_symbols():
    notation = POINT_NOTATION_MAP
    assert notation["serve_directions"]["4"] == "wide serve"
    assert notation["shot_types"]["b"] == "backhand groundstroke"
    assert notation["return_depth"]["7"] == "return lands within the service boxes"
    assert notation["rally_endings"]["@"] == "unforced error"
    assert "4n 4b27f3s2f+1f2n@" in notation["examples"]
