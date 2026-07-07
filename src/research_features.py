from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
HAND_MAP = {"R": 0, "L": 1, "U": 2}


@dataclass
class PlayerState:
    matches: int = 0
    wins: int = 0
    elo: float = 1500.0
    total_points: int = 0
    serve_points: int = 0
    serve_points_won: int = 0
    return_points: int = 0
    return_points_won: int = 0
    first_serve_in: int = 0
    first_serve_faults: int = 0
    aces_or_unreturnables: int = 0
    double_faults: int = 0
    winners: int = 0
    unforced_errors: int = 0
    forced_errors: int = 0
    approach_points: int = 0
    return_depth_total: int = 0
    rally_shots: int = 0
    surface_matches: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    surface_wins: dict[str, int] = field(default_factory=lambda: defaultdict(int))


def build_time_safe_features(dataset_dir: Path) -> pd.DataFrame:
    matches = pd.read_parquet(dataset_dir / "matches.parquet")
    points = pd.read_parquet(dataset_dir / "points.parquet")
    players = pd.read_parquet(dataset_dir / "players.parquet")

    point_summaries = summarize_match_points(matches, points)
    player_meta = build_player_meta(players)
    states: dict[str, PlayerState] = defaultdict(PlayerState)
    rows = []
    ordered = (
        matches.dropna(subset=["match_date", "winner_name", "loser_name", "surface"])
        .sort_values(["match_date", "match_id"])
        .reset_index(drop=True)
    )

    for _, match in ordered.iterrows():
        player_1 = match["player_1_name"]
        player_2 = match["player_2_name"]
        if pd.isna(player_1) or pd.isna(player_2):
            continue
        player_1 = str(player_1)
        player_2 = str(player_2)
        surface = str(match["surface"])
        state_1 = states[player_1]
        state_2 = states[player_2]
        meta_1 = player_meta.get(player_1, {})
        meta_2 = player_meta.get(player_2, {})
        date = pd.Timestamp(match["match_date"])

        row = {
            "match_id": match["match_id"],
            "match_date": date,
            "year": int(date.year),
            "tour": match.get("tour"),
            "tournament": match.get("tournament"),
            "round": match.get("round"),
            "surface": surface,
            "surface_encoded": SURFACE_MAP.get(surface),
            "player_a_name": player_1,
            "player_b_name": player_2,
            "winner_is_a": int(match["winner_name"] == player_1),
            "target_total_points": match.get("match_complexity_points"),
        }
        row.update(_stable_features(meta_1, meta_2, date))
        row.update(_history_features(state_1, state_2, surface, prefix="pre"))
        rows.append(row)

        winner = str(match["winner_name"])
        loser = str(match["loser_name"])
        _update_match_outcome(states[winner], states[loser])
        _update_surface(states[winner], states[loser], surface)
        for player_name, summary in point_summaries.get(match["match_id"], {}).items():
            _update_point_state(states[player_name], summary)

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["target_total_points"] = pd.to_numeric(
            frame["target_total_points"], errors="coerce"
        )
    return frame


def build_player_meta(players: pd.DataFrame) -> dict[str, dict[str, object]]:
    meta = {}
    for _, row in players.iterrows():
        name = row["player_name"]
        hand = row.get("profile_hand")
        if pd.isna(hand):
            hand = row.get("charting_hand")
        meta[str(name)] = {
            "hand": hand,
            "birth_year": row.get("birth_year"),
            "height": row.get("ht"),
            "country": row.get("country"),
        }
    return meta


def summarize_match_points(
    matches: pd.DataFrame, points: pd.DataFrame
) -> dict[str, dict[str, dict[str, float]]]:
    names = matches.drop_duplicates("match_id").set_index("match_id")[
        ["player_1_name", "player_2_name"]
    ].to_dict("index")
    summaries: dict[str, dict[str, dict[str, float]]] = {}
    for match_id, frame in points.groupby("match_id", sort=False):
        match_names = names.get(match_id)
        if not match_names:
            continue
        player_summaries: dict[str, dict[str, float]] = {
            str(match_names["player_1_name"]): defaultdict(float),
            str(match_names["player_2_name"]): defaultdict(float),
        }
        for _, point in frame.iterrows():
            server_num = _to_int(point.get("server_player_number"))
            winner_num = _to_int(point.get("point_winner_player_number"))
            if server_num not in (1, 2) or winner_num not in (1, 2):
                continue
            server = str(match_names[f"player_{server_num}_name"])
            returner = str(match_names[f"player_{3 - server_num}_name"])
            winner = str(match_names[f"player_{winner_num}_name"])
            loser = str(match_names[f"player_{3 - winner_num}_name"])
            first = _clean(point.get("1st"))
            second = _clean(point.get("2nd"))
            code = first + second

            player_summaries[server]["serve_points"] += 1
            player_summaries[returner]["return_points"] += 1
            player_summaries[server]["total_points"] += 1
            player_summaries[returner]["total_points"] += 1
            if winner == server:
                player_summaries[server]["serve_points_won"] += 1
            else:
                player_summaries[returner]["return_points_won"] += 1

            if first and not _serve_is_fault(first):
                player_summaries[server]["first_serve_in"] += 1
            elif first:
                player_summaries[server]["first_serve_faults"] += 1
            if first and _serve_is_fault(first) and second and _serve_is_fault(second):
                player_summaries[server]["double_faults"] += 1
            if "*" in code or "#" in code[:4]:
                player_summaries[server]["aces_or_unreturnables"] += 1
            if "*" in code:
                player_summaries[winner]["winners"] += 1
            if "@" in code:
                player_summaries[loser]["unforced_errors"] += 1
            if "#" in code:
                player_summaries[loser]["forced_errors"] += 1
            if "+" in code:
                player_summaries[server]["approach_points"] += 1
            depth = _return_depth(code)
            if depth is not None:
                player_summaries[returner]["return_depth_total"] += depth
            rally_len = _rally_length(code)
            player_summaries[server]["rally_shots"] += rally_len / 2.0
            player_summaries[returner]["rally_shots"] += rally_len / 2.0
        summaries[str(match_id)] = {
            player: dict(summary) for player, summary in player_summaries.items()
        }
    return summaries


def _stable_features(
    meta_a: dict[str, object], meta_b: dict[str, object], date: pd.Timestamp
) -> dict[str, object]:
    age_a = _age(meta_a.get("birth_year"), date)
    age_b = _age(meta_b.get("birth_year"), date)
    height_a = _to_float(meta_a.get("height"))
    height_b = _to_float(meta_b.get("height"))
    return {
        "player_a_age": age_a,
        "player_b_age": age_b,
        "age_diff": _diff(age_a, age_b),
        "player_a_height": height_a,
        "player_b_height": height_b,
        "height_diff": _diff(height_a, height_b),
        "player_a_hand": HAND_MAP.get(str(meta_a.get("hand")), 2),
        "player_b_hand": HAND_MAP.get(str(meta_b.get("hand")), 2),
        "same_country": int(
            bool(meta_a.get("country"))
            and not pd.isna(meta_a.get("country"))
            and meta_a.get("country") == meta_b.get("country")
        ),
    }


def _history_features(
    state_a: PlayerState, state_b: PlayerState, surface: str, prefix: str
) -> dict[str, float]:
    features = {}
    for side, state in (("a", state_a), ("b", state_b)):
        side_prefix = f"{prefix}_{side}"
        features[f"{side_prefix}_matches"] = state.matches
        features[f"{side_prefix}_win_rate"] = _rate(state.wins, state.matches)
        features[f"{side_prefix}_surface_matches"] = state.surface_matches[surface]
        features[f"{side_prefix}_surface_win_rate"] = _rate(
            state.surface_wins[surface], state.surface_matches[surface]
        )
        features[f"{side_prefix}_elo"] = state.elo
        features[f"{side_prefix}_serve_win_rate"] = _rate(
            state.serve_points_won, state.serve_points
        )
        features[f"{side_prefix}_return_win_rate"] = _rate(
            state.return_points_won, state.return_points
        )
        features[f"{side_prefix}_first_serve_in_rate"] = _rate(
            state.first_serve_in, state.first_serve_in + state.first_serve_faults
        )
        features[f"{side_prefix}_ace_unreturnable_rate"] = _rate(
            state.aces_or_unreturnables, state.serve_points
        )
        features[f"{side_prefix}_double_fault_rate"] = _rate(
            state.double_faults, state.serve_points
        )
        features[f"{side_prefix}_winner_rate"] = _rate(state.winners, state.total_points)
        features[f"{side_prefix}_unforced_error_rate"] = _rate(
            state.unforced_errors, state.total_points
        )
        features[f"{side_prefix}_forced_error_rate"] = _rate(
            state.forced_errors, state.total_points
        )
        features[f"{side_prefix}_approach_rate"] = _rate(
            state.approach_points, state.serve_points
        )
        features[f"{side_prefix}_avg_return_depth"] = _rate(
            state.return_depth_total, state.return_points
        )
        features[f"{side_prefix}_avg_rally_shots"] = _rate(
            state.rally_shots, state.total_points
        )

    diff_names = [
        "matches",
        "win_rate",
        "surface_win_rate",
        "elo",
        "serve_win_rate",
        "return_win_rate",
        "first_serve_in_rate",
        "ace_unreturnable_rate",
        "double_fault_rate",
        "winner_rate",
        "unforced_error_rate",
        "approach_rate",
        "avg_return_depth",
        "avg_rally_shots",
    ]
    for name in diff_names:
        features[f"{prefix}_diff_{name}"] = (
            features[f"{prefix}_a_{name}"] - features[f"{prefix}_b_{name}"]
        )
    return features


def _update_match_outcome(winner: PlayerState, loser: PlayerState, k_factor: float = 32.0) -> None:
    winner.matches += 1
    winner.wins += 1
    loser.matches += 1
    expected = 1.0 / (1.0 + 10.0 ** ((loser.elo - winner.elo) / 400.0))
    winner.elo += k_factor * (1.0 - expected)
    loser.elo += k_factor * (0.0 - (1.0 - expected))


def _update_surface(winner: PlayerState, loser: PlayerState, surface: str) -> None:
    winner.surface_matches[surface] += 1
    winner.surface_wins[surface] += 1
    loser.surface_matches[surface] += 1


def _update_point_state(state: PlayerState, summary: dict[str, float]) -> None:
    for key, value in summary.items():
        if hasattr(state, key):
            setattr(state, key, getattr(state, key) + value)


def _serve_is_fault(code: str) -> bool:
    if not code:
        return False
    chars = code.lstrip("c")
    if not chars:
        return False
    if chars[0] in "0456":
        rest = chars[1:]
        if rest.startswith("+"):
            rest = rest[1:]
        return bool(rest and rest[0] in "nwdxge!")
    return False


def _return_depth(code: str) -> int | None:
    chars = _strip_serve_prefix(code)
    if len(chars) >= 3 and chars[2] in "789":
        return int(chars[2])
    return None


def _rally_length(code: str) -> int:
    chars = _strip_serve_prefix(code)
    return sum(char in "fbrsvzopuymlmhijktq" for char in chars)


def _strip_serve_prefix(code: str) -> str:
    chars = code.lstrip("c")
    if not chars:
        return ""
    if chars[0] in "0456":
        chars = chars[1:]
    if chars.startswith("+"):
        chars = chars[1:]
    if chars[:1] in "nwdxge!":
        return ""
    return chars


def _age(birth_year: object, date: pd.Timestamp) -> float | None:
    year = _to_float(birth_year)
    if year is None:
        return None
    return float(date.year - year)


def _rate(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _diff(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def _to_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: object) -> int | None:
    numeric = _to_float(value)
    if numeric is None:
        return None
    return int(numeric)


def _clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def write_feature_artifacts(dataset_dir: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = build_time_safe_features(dataset_dir)
    path = output_dir / "time_safe_match_features.parquet"
    features.to_parquet(path, index=False)
    metadata = {
        "name": "time_safe_match_features",
        "path": str(path),
        "rows": int(len(features)),
        "columns": list(features.columns),
        "description": "Chronological pre-match features for structured and point-aggregate baselines.",
    }
    (output_dir / "feature_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build time-safe research features.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/datasets/tis_dataset"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metadata = write_feature_artifacts(args.dataset_dir, args.output_dir)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
