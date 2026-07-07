from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


CHARTING_RAW_BASE = (
    "https://raw.githubusercontent.com/JeffSackmann/"
    "tennis_MatchChartingProject/master"
)
DEFAULT_TOURS = ("m", "w")
DEFAULT_POINT_ERAS = ("to-2009", "2010s", "2020s")
DEFAULT_STAT_TABLES = ("Overview",)
POINT_NOTATION_MAP = {
    "name": "Tennis Abstract Match Charting Project point notation map",
    "version": "matchchart-0.3.x",
    "source": {
        "project": "https://github.com/JeffSackmann/tennis_MatchChartingProject",
        "workbook": "MatchChart 0.3.2.xlsm",
        "instruction_sheet": "Instructions",
    },
    "dataset_columns": {
        "1st": "First-serve notation. If the first serve lands in, this cell contains the full point.",
        "2nd": "Second-serve notation plus rally, used when the first serve is a fault.",
        "Notes": "Free-text notes for challenges, delays, coaching, missing context, or other unusual events.",
        "point_code": "Compact notation formed by joining 1st, 2nd, and Notes.",
        "point_text": "Deterministic natural-language decoding of point_code for LM-oriented modelling.",
        "point_description": "Backward-compatible alias of point_code; compact notation, not natural-language prose.",
    },
    "serve_directions": {
        "0": "unknown serve direction",
        "4": "wide serve",
        "5": "body serve",
        "6": "serve down the T",
    },
    "serve_fault_types": {
        "n": "serve fault into the net",
        "w": "serve fault wide",
        "d": "serve fault deep/long",
        "x": "serve fault both wide and deep",
        "g": "foot fault",
        "e": "unknown serve fault type",
        "!": "shanked serve",
    },
    "serve_modifiers": {
        "c": "let serve; may be repeated for multiple lets",
        "+": "serve-and-volley attempt when attached to a serve",
        "V": "time violation: server loses first serve",
    },
    "serve_only_outcomes": {
        "*": "ace",
        "#": "unreturnable serve or forced return error, depending on context",
        "@": "unforced return error",
    },
    "shot_types": {
        "f": "forehand groundstroke",
        "b": "backhand groundstroke",
        "r": "forehand slice/chip",
        "s": "backhand slice/chip",
        "v": "forehand volley",
        "z": "backhand volley",
        "o": "standard overhead or smash",
        "p": "backhand overhead or smash",
        "u": "forehand drop shot",
        "y": "backhand drop shot",
        "l": "forehand lob",
        "m": "backhand lob",
        "h": "forehand half-volley",
        "i": "backhand half-volley",
        "j": "forehand swinging volley",
        "k": "backhand swinging volley",
        "t": "trick shot, including behind-the-back or between-the-legs shots",
        "q": "unknown shot type",
    },
    "shot_directions": {
        "0": "unknown shot direction",
        "1": "to a right-hander's forehand side or left-hander's backhand side",
        "2": "down the middle of the court",
        "3": "to a right-hander's backhand side or left-hander's forehand side",
    },
    "return_depth": {
        "0": "unknown return depth",
        "7": "return lands within the service boxes",
        "8": "return lands behind the service line, closer to service line than baseline",
        "9": "return lands closer to the baseline than the service line",
        "omitted": "return depth was not charted",
    },
    "rally_modifiers": {
        "+": "approach shot when attached to a rally shot",
        "-": "shot was played at or near the net, overriding the default position",
        "=": "shot was played from the baseline, overriding the default position",
        ";": "shot clipped the net cord",
        "^": "stop volley or drop volley",
    },
    "error_types": {
        "n": "shot error into the net",
        "w": "shot error wide",
        "d": "shot error deep/long",
        "x": "shot error both wide and deep",
        "!": "shanked shot error",
        "e": "unknown shot error type",
    },
    "rally_endings": {
        "*": "winner",
        "@": "unforced error",
        "#": "forced error",
    },
    "special_point_codes": {
        "S": "missed point awarded to the server",
        "R": "missed point awarded to the returner",
        "P": "point penalty against the server",
        "Q": "point penalty against the returner",
        "C": "incorrect decision to stop play for a challenge or mark check",
    },
    "examples": {
        "6": "serve down the T that lands in",
        "4": "wide serve that lands in",
        "6x": "serve down the T that is both wide and deep",
        "5d": "body serve that lands deep/long",
        "5*": "body serve ace",
        "6#": "serve down the T that is touched but not returned",
        "6f#": "serve down the T followed by a forced forehand return error",
        "6f2d@": "serve down the T followed by an unforced forehand return error down the middle and deep",
        "f3*": "forehand winner to direction 3",
        "b+2": "backhand approach shot down the middle",
        "f2f1f1v2n@": "rally ending with an unforced volley error into the net",
        "4n 4b27f3s2f+1f2n@": "wide first serve fault into the net; wide second serve in; backhand return down the middle and short; forehand to direction 3; backhand slice down the middle; forehand approach to direction 1; forehand down the middle into the net as an unforced error",
    },
    "notes": [
        "Shot direction is relative to right-handed and left-handed opponent sides, not absolute broadcast-camera left/right.",
        "Service returns may include shot type, direction, and optional depth as a three-character sequence such as b27.",
        "The map is intended for deterministic decoding and feature engineering. Ambiguous tennis judgment, such as forced versus unforced return errors, remains as charted by the contributor.",
    ],
}


@dataclass(frozen=True)
class BuildConfig:
    output_dir: Path
    cache_dir: Path
    tours: tuple[str, ...] = DEFAULT_TOURS
    point_eras: tuple[str, ...] = DEFAULT_POINT_ERAS
    stat_tables: tuple[str, ...] = DEFAULT_STAT_TABLES
    profile_limit: int = 50
    profile_delay_seconds: float = 0.25


def player_profile_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(name))
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]", "", ascii_name)


def parse_profile_vars(html: str) -> dict[str, object]:
    fields = {
        "fullname",
        "dob",
        "ht",
        "hand",
        "backhand",
        "country",
        "currentrank",
        "peakrank",
        "atp_id",
        "wiki_id",
        "elo_rating",
        "elo_rank",
    }
    values: dict[str, object] = {}
    pattern = re.compile(r"var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);")
    for key, raw_value in pattern.findall(html):
        if key not in fields:
            continue
        raw_value = raw_value.strip()
        if (raw_value.startswith("'") and raw_value.endswith("'")) or (
            raw_value.startswith('"') and raw_value.endswith('"')
        ):
            value: object = raw_value[1:-1]
        elif raw_value in {"true", "false"}:
            value = raw_value == "true"
        else:
            try:
                value = int(raw_value)
            except ValueError:
                value = raw_value.strip("'\"")
        values[key] = value
    return values


def fetch_url(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    request = Request(url, headers={"User-Agent": "tenngamba-dataset-builder/0.1"})
    with urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())
    return destination


def read_csv_cached(url: str, destination: Path) -> pd.DataFrame:
    return pd.read_csv(fetch_url(url, destination), low_memory=False)


def source_name(tour: str, kind: str, suffix: str | None = None) -> str:
    if suffix:
        return f"charting-{tour}-{kind}-{suffix}.csv"
    return f"charting-{tour}-{kind}.csv"


def load_charting_sources(config: BuildConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    match_frames = []
    point_frames = []
    stat_frames = []

    for tour in config.tours:
        match_file = source_name(tour, "matches")
        matches = read_csv_cached(
            f"{CHARTING_RAW_BASE}/{match_file}",
            config.cache_dir / "charting" / match_file,
        )
        matches["tour"] = tour
        match_frames.append(matches)

        for era in config.point_eras:
            point_file = source_name(tour, "points", era)
            points = read_csv_cached(
                f"{CHARTING_RAW_BASE}/{point_file}",
                config.cache_dir / "charting" / point_file,
            )
            points["tour"] = tour
            points["point_era"] = era
            point_frames.append(points)

        for table in config.stat_tables:
            stat_file = source_name(tour, "stats", table)
            stats = read_csv_cached(
                f"{CHARTING_RAW_BASE}/{stat_file}",
                config.cache_dir / "charting" / stat_file,
            )
            stats["tour"] = tour
            stats["stat_table"] = table
            stat_frames.append(stats)

    return (
        pd.concat(match_frames, ignore_index=True),
        pd.concat(point_frames, ignore_index=True),
        pd.concat(stat_frames, ignore_index=True),
    )


def build_points_table(points: pd.DataFrame) -> pd.DataFrame:
    clean = points.copy()
    clean["point_number"] = pd.to_numeric(clean["Pt"], errors="coerce")
    for column in ("1st", "2nd", "Notes"):
        if column not in clean:
            clean[column] = ""
    clean["point_code"] = (
        clean[["1st", "2nd", "Notes"]]
        .fillna("")
        .agg(" ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    clean["point_description"] = clean["point_code"]
    clean["point_text"] = clean.apply(_decode_point_text, axis=1)
    clean["point_winner_player_number"] = pd.to_numeric(clean["PtWinner"], errors="coerce")
    clean = clean.rename(
        columns={
            "Set1": "player_1_sets",
            "Set2": "player_2_sets",
            "Gm1": "player_1_games",
            "Gm2": "player_2_games",
            "Pts": "game_score_before_point",
            "Gm#": "game_number",
            "TbSet": "is_tiebreak_set",
            "Svr": "server_player_number",
        }
    )
    columns = [
        "match_id",
        "tour",
        "point_era",
        "point_number",
        "player_1_sets",
        "player_2_sets",
        "player_1_games",
        "player_2_games",
        "game_score_before_point",
        "game_number",
        "is_tiebreak_set",
        "server_player_number",
        "point_winner_player_number",
        "point_code",
        "point_text",
        "point_description",
        "1st",
        "2nd",
        "Notes",
    ]
    return clean[[column for column in columns if column in clean]]


def _decode_point_text(row: pd.Series) -> str:
    from src.point_decode import decode_point_fields

    return decode_point_fields(row.get("1st"), row.get("2nd"), row.get("Notes")).text


def build_match_table(matches: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    clean = matches.copy()
    clean = clean.rename(
        columns={
            "Player 1": "player_1_name",
            "Player 2": "player_2_name",
            "Pl 1 hand": "player_1_hand",
            "Pl 2 hand": "player_2_hand",
            "Date": "match_date",
            "Tournament": "tournament",
            "Round": "round",
            "Time": "scheduled_time",
            "Court": "court",
            "Surface": "surface",
            "Umpire": "umpire",
            "Best of": "best_of",
            "Final TB?": "final_tiebreak_rule",
            "Charted by": "charted_by",
        }
    )
    clean["match_date"] = pd.to_datetime(clean["match_date"], format="%Y%m%d", errors="coerce")
    clean["year"] = clean["match_date"].dt.year

    point_counts = points.groupby("match_id").size().rename("total_points")
    point_wins = (
        points.assign(point_winner_player_number=pd.to_numeric(points["PtWinner"], errors="coerce"))
        .pivot_table(
            index="match_id",
            columns="point_winner_player_number",
            values="Pt",
            aggfunc="count",
            fill_value=0,
        )
        .rename(columns={1.0: "player_1_points_won", 2.0: "player_2_points_won"})
    )
    final_points = (
        points.assign(point_number=pd.to_numeric(points["Pt"], errors="coerce"))
        .sort_values(["match_id", "point_number"])
        .dropna(subset=["point_number"])
        .groupby("match_id", as_index=False)
        .tail(1)[["match_id", "PtWinner"]]
        .rename(columns={"PtWinner": "winner_player_number"})
    )
    final_points["winner_player_number"] = pd.to_numeric(
        final_points["winner_player_number"], errors="coerce"
    )

    clean = clean.merge(point_counts, on="match_id", how="left")
    clean = clean.merge(point_wins, on="match_id", how="left")
    clean = clean.merge(final_points, on="match_id", how="left")
    clean["winner_name"] = clean.apply(_winner_name, axis=1)
    clean["loser_name"] = clean.apply(_loser_name, axis=1)
    clean["match_complexity_points"] = clean["total_points"]
    return clean


def _winner_name(row: pd.Series) -> object:
    if row.get("winner_player_number") == 1:
        return row.get("player_1_name")
    if row.get("winner_player_number") == 2:
        return row.get("player_2_name")
    return pd.NA


def _loser_name(row: pd.Series) -> object:
    if row.get("winner_player_number") == 1:
        return row.get("player_2_name")
    if row.get("winner_player_number") == 2:
        return row.get("player_1_name")
    return pd.NA


def build_player_table(
    matches: pd.DataFrame,
    cache_dir: Path,
    profile_limit: int,
    profile_delay_seconds: float,
) -> pd.DataFrame:
    left = matches[
        ["match_id", "tour", "match_date", "player_1_name", "player_1_hand"]
    ].rename(columns={"player_1_name": "player_name", "player_1_hand": "hand"})
    right = matches[
        ["match_id", "tour", "match_date", "player_2_name", "player_2_hand"]
    ].rename(columns={"player_2_name": "player_name", "player_2_hand": "hand"})
    appearances = pd.concat([left, right], ignore_index=True).dropna(subset=["player_name"])
    players = (
        appearances.groupby("player_name")
        .agg(
            charted_match_count=("match_id", "nunique"),
            first_charted_match=("match_date", "min"),
            last_charted_match=("match_date", "max"),
            tours=("tour", lambda values: ",".join(sorted(set(values)))),
            hand=("hand", _mode_or_missing),
        )
        .reset_index()
        .sort_values(["charted_match_count", "player_name"], ascending=[False, True])
    )
    players["tennisabstract_key"] = players["player_name"].map(player_profile_key)
    players["profile_url"] = (
        "https://www.tennisabstract.com/cgi-bin/player.cgi?p="
        + players["tennisabstract_key"]
    )

    profile_rows = []
    for _, row in players.head(profile_limit).iterrows():
        profile_rows.append(
            fetch_player_profile(
                row["player_name"],
                row["tennisabstract_key"],
                cache_dir / "profiles",
            )
        )
        if profile_delay_seconds > 0:
            time.sleep(profile_delay_seconds)

    if profile_rows:
        profiles = pd.DataFrame(profile_rows)
        players = players.merge(profiles, on=["player_name", "tennisabstract_key"], how="left")
        players = players.rename(
            columns={"hand_x": "charting_hand", "hand_y": "profile_hand"}
        )
    else:
        players = players.rename(columns={"hand": "charting_hand"})

    for column in (
        "dob",
        "ht",
        "country",
        "backhand",
        "currentrank",
        "peakrank",
        "elo_rating",
        "profile_hand",
    ):
        if column not in players:
            players[column] = pd.NA
    players["birth_year"] = pd.to_numeric(players["dob"], errors="coerce").floordiv(10000)
    return players


def _mode_or_missing(values: Iterable[object]) -> object:
    series = pd.Series(list(values)).dropna()
    if series.empty:
        return pd.NA
    mode = series.mode()
    return mode.iloc[0] if len(mode) else pd.NA


def fetch_player_profile(player_name: str, profile_key: str, cache_dir: Path) -> dict[str, object]:
    url = f"https://www.tennisabstract.com/cgi-bin/player.cgi?p={profile_key}"
    destination = cache_dir / f"{profile_key}.html"
    try:
        html = fetch_url(url, destination).read_text(errors="replace")
    except (HTTPError, URLError, TimeoutError, OSError):
        return {"player_name": player_name, "tennisabstract_key": profile_key}

    values = parse_profile_vars(html)
    values["player_name"] = player_name
    values["tennisabstract_key"] = profile_key
    return values


def build_elo_rankings(matches: pd.DataFrame, k_factor: float = 32.0) -> pd.DataFrame:
    ratings: dict[str, float] = {}
    snapshots = []
    ordered = matches.dropna(subset=["match_date", "winner_name", "loser_name"]).sort_values(
        ["match_date", "match_id"]
    )

    for year, frame in ordered.groupby(ordered["match_date"].dt.year):
        for _, row in frame.iterrows():
            winner = str(row["winner_name"])
            loser = str(row["loser_name"])
            winner_rating = ratings.get(winner, 1500.0)
            loser_rating = ratings.get(loser, 1500.0)
            expected = 1.0 / (1.0 + 10.0 ** ((loser_rating - winner_rating) / 400.0))
            ratings[winner] = winner_rating + k_factor * (1.0 - expected)
            ratings[loser] = loser_rating + k_factor * (0.0 - (1.0 - expected))

        ranked = sorted(ratings.items(), key=lambda item: item[1], reverse=True)
        for rank, (player_name, rating) in enumerate(ranked, start=1):
            snapshots.append(
                {
                    "year": int(year),
                    "rank": rank,
                    "player_name": player_name,
                    "elo": round(rating, 3),
                    "source": "derived_from_match_charting_project",
                }
            )

    return pd.DataFrame(snapshots)


def build_training_pairs(matches: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    player_to_idx = {
        name: idx for idx, name in enumerate(players.sort_values("player_name")["player_name"])
    }
    base = matches.dropna(subset=["winner_name", "loser_name", "surface"]).copy()
    base["winner_idx"] = base["winner_name"].map(player_to_idx)
    base["loser_idx"] = base["loser_name"].map(player_to_idx)
    base = base.dropna(subset=["winner_idx", "loser_idx"])

    surface_map = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
    base["surface_encoded"] = base["surface"].map(surface_map)
    base["court_type"] = 0

    winner_first = base.copy()
    winner_first["player_a_idx"] = winner_first["winner_idx"].astype(int)
    winner_first["player_b_idx"] = winner_first["loser_idx"].astype(int)
    winner_first["player_a_name"] = winner_first["winner_name"]
    winner_first["player_b_name"] = winner_first["loser_name"]
    winner_first["winner_is_a"] = 1

    loser_first = base.copy()
    loser_first["player_a_idx"] = loser_first["loser_idx"].astype(int)
    loser_first["player_b_idx"] = loser_first["winner_idx"].astype(int)
    loser_first["player_a_name"] = loser_first["loser_name"]
    loser_first["player_b_name"] = loser_first["winner_name"]
    loser_first["winner_is_a"] = 0

    training = pd.concat([winner_first, loser_first], ignore_index=True)
    training["complexity_norm"] = pd.cut(
        training["match_complexity_points"],
        bins=[-float("inf"), 120, 180, 240, float("inf")],
        labels=[0, 1, 2, 3],
        include_lowest=True,
    ).astype("Int64")
    columns = [
        "match_id",
        "match_date",
        "tour",
        "tournament",
        "round",
        "surface",
        "surface_encoded",
        "court_type",
        "player_a_idx",
        "player_b_idx",
        "player_a_name",
        "player_b_name",
        "winner_is_a",
        "match_complexity_points",
        "complexity_norm",
    ]
    return training[[column for column in columns if column in training]].sample(
        frac=1, random_state=42
    )


def write_frame(frame: pd.DataFrame, output_dir: Path, name: str) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{name}.csv.gz"
    parquet_path = output_dir / f"{name}.parquet"
    frame.to_csv(csv_path, index=False)
    frame_for_parquet = normalize_for_parquet(frame)
    frame_for_parquet.to_parquet(parquet_path, index=False)
    return {
        "name": name,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "csv": str(csv_path),
        "parquet": str(parquet_path),
    }


def write_notation_map(output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "point_notation_map.json"
    path.write_text(json.dumps(POINT_NOTATION_MAP, indent=2, sort_keys=True) + "\n")
    return {
        "name": "point_notation_map",
        "path": str(path),
        "format": "json",
        "description": "Local decoding map for Tennis Abstract Match Charting Project point notation.",
    }


def normalize_for_parquet(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in normalized.columns:
        if not pd.api.types.is_object_dtype(normalized[column]):
            continue
        numeric = pd.to_numeric(normalized[column], errors="coerce")
        non_null = normalized[column].notna()
        if non_null.any() and numeric[non_null].notna().all():
            normalized[column] = numeric
        else:
            normalized[column] = normalized[column].astype("string")
    return normalized


def build_dataset(config: BuildConfig) -> dict[str, object]:
    raw_matches, raw_points, raw_stats = load_charting_sources(config)
    points = build_points_table(raw_points)
    matches = build_match_table(raw_matches, raw_points)
    players = build_player_table(
        matches, config.cache_dir, config.profile_limit, config.profile_delay_seconds
    )
    elo_rankings = build_elo_rankings(matches)
    training_pairs = build_training_pairs(matches, players)

    artifacts = [
        write_frame(players, config.output_dir, "players"),
        write_frame(matches, config.output_dir, "matches"),
        write_frame(points, config.output_dir, "points"),
        write_frame(raw_stats, config.output_dir, "charting_stats_overview"),
        write_frame(elo_rankings, config.output_dir, "yearly_elo_rankings"),
        write_frame(training_pairs, config.output_dir, "training_pairs"),
    ]
    auxiliary_artifacts = [write_notation_map(config.output_dir)]
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "direction_note": "notes/AYYLMAO.md",
        "source_note": "notes/example.md",
        "sources": {
            "charting": CHARTING_RAW_BASE,
            "profiles": "https://www.tennisabstract.com/cgi-bin/player.cgi?p={key}",
        },
        "config": {
            "tours": list(config.tours),
            "point_eras": list(config.point_eras),
            "stat_tables": list(config.stat_tables),
            "profile_limit": config.profile_limit,
        },
        "artifacts": artifacts,
        "auxiliary_artifacts": auxiliary_artifacts,
    }
    (config.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def inspect_dataset(output_dir: Path, table: str | None, limit: int) -> None:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"No manifest found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    print(f"Dataset built at: {manifest.get('built_at')}")
    for artifact in manifest.get("artifacts", []):
        print(f"- {artifact['name']}: {artifact['rows']} rows")

    if table:
        parquet_path = output_dir / f"{table}.parquet"
        csv_path = output_dir / f"{table}.csv.gz"
        if parquet_path.exists():
            frame = pd.read_parquet(parquet_path)
        elif csv_path.exists():
            frame = pd.read_csv(csv_path)
        else:
            raise SystemExit(f"Unknown table: {table}")
        print(frame.head(limit).to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and inspect tennis dataset artifacts.")
    subparsers = parser.add_subparsers(dest="command")

    build = subparsers.add_parser("build", help="Fetch sources and build dataset artifacts.")
    build.add_argument("--output-dir", type=Path, default=Path("data/datasets/tis_dataset"))
    build.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    build.add_argument("--tours", nargs="+", choices=["m", "w"], default=list(DEFAULT_TOURS))
    build.add_argument("--point-eras", nargs="+", default=list(DEFAULT_POINT_ERAS))
    build.add_argument("--stat-tables", nargs="+", default=list(DEFAULT_STAT_TABLES))
    build.add_argument("--profile-limit", type=int, default=50)
    build.add_argument("--profile-delay-seconds", type=float, default=0.25)

    inspect = subparsers.add_parser("inspect", help="Show dataset manifest and table sample.")
    inspect.add_argument("--output-dir", type=Path, default=Path("data/datasets/tis_dataset"))
    inspect.add_argument("--table", default=None)
    inspect.add_argument("--limit", type=int, default=5)

    args = parser.parse_args(argv)
    if args.command is None:
        args.command = "inspect"
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "build":
        manifest = build_dataset(
            BuildConfig(
                output_dir=args.output_dir,
                cache_dir=args.cache_dir,
                tours=tuple(args.tours),
                point_eras=tuple(args.point_eras),
                stat_tables=tuple(args.stat_tables),
                profile_limit=args.profile_limit,
                profile_delay_seconds=args.profile_delay_seconds,
            )
        )
        print(json.dumps({"output_dir": str(args.output_dir), "artifacts": manifest["artifacts"]}, indent=2))
    elif args.command == "inspect":
        inspect_dataset(args.output_dir, args.table, args.limit)
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
