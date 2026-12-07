#!/usr/bin/env python3
"""
Daily NHL matchup predictor.

Fetches the NHL schedule for one or more dates and compares each home team
with its opponent using current standings data. Predictions are heuristic,
not betting advice, and are saved as one CSV file per date.
"""

import argparse
import math
import os
from datetime import datetime, timedelta
from typing import Dict, Iterable, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests


NHL_API_URL = "https://api-web.nhle.com/v1"
TIME_ZONE = "Europe/Paris"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict every NHL matchup for a date or a range of dates."
    )
    parser.add_argument(
        "--date",
        default=None,
        help="First date to predict (YYYY-MM-DD). Defaults to today in CET/CEST.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=1,
        help="Number of consecutive dates to predict (default: 1).",
    )
    parser.add_argument(
        "--nhl-api-url",
        default=NHL_API_URL,
        help="NHL Web API base URL.",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for daily prediction CSV files.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds.",
    )
    return parser


def parse_iso_date(value: Optional[str]) -> datetime:
    if value:
        try:
            return datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "Date must use YYYY-MM-DD format."
            ) from exc

    try:
        return datetime.now(ZoneInfo(TIME_ZONE))
    except (ImportError, KeyError):
        return datetime.now()


def get_json(url: str, timeout: float) -> dict:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_nhl_schedule(api_url: str, date_iso: str, timeout: float) -> list:
    data = get_json(f"{api_url.rstrip('/')}/schedule/{date_iso}", timeout)
    for week in data.get("gameWeek", []):
        if week.get("date") == date_iso:
            return week.get("games", [])
    return []


def fetch_nhl_standings(api_url: str, timeout: float) -> list:
    data = get_json(f"{api_url.rstrip('/')}/standings/now", timeout)
    return data.get("standings", [])


def team_name(team: dict) -> str:
    place = team.get("placeName") or {}
    common = team.get("commonName") or team.get("teamCommonName") or {}
    place_name = place.get("default") or ""
    common_name = common.get("default") or ""
    return " ".join(part for part in (place_name, common_name) if part) or "Unknown"


def team_abbreviation(team: dict) -> str:
    value = team.get("abbrev")
    if value:
        return value
    abbrev = team.get("teamAbbrev") or {}
    return abbrev.get("default", "UNK")


def standings_lookup(standings: Iterable[dict]) -> Dict[str, dict]:
    lookup = {}
    for team in standings:
        abbrev = team_abbreviation(team)
        lookup[abbrev.upper()] = team
    return lookup


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def team_strength(team: Optional[dict], venue: str) -> float:
    if not team:
        return 0.0

    point_pct = safe_float(team.get("pointPctg"))
    goal_diff_per_game = (
        safe_float(team.get("goalDifferential"))
        / max(safe_float(team.get("gamesPlayed"), 1), 1)
    )
    l10_points = safe_float(team.get("l10Points"))
    regulation_pct = safe_float(team.get("regulationPlusOtWinPctg"))

    venue_key = "home" if venue == "home" else "road"
    venue_wins = safe_float(team.get(f"{venue_key}Wins"))
    venue_games = safe_float(team.get(f"{venue_key}GamesPlayed"))
    venue_pct = venue_wins / venue_games if venue_games else point_pct

    return (
        point_pct * 55
        + goal_diff_per_game * 8
        + l10_points * 1.5
        + regulation_pct * 15
        + venue_pct * 8
    )


def predict_matchup(game: dict, standings: Dict[str, dict]) -> dict:
    away = game.get("awayTeam") or {}
    home = game.get("homeTeam") or {}
    away_abbrev = team_abbreviation(away).upper()
    home_abbrev = team_abbreviation(home).upper()

    away_team = standings.get(away_abbrev)
    home_team = standings.get(home_abbrev)

    home_score = team_strength(home_team, "home") + 2.5
    away_score = team_strength(away_team, "away")

    win_probability = 1 / (1 + math.exp(-(home_score - away_score) / 12))
    if win_probability >= 0.5:
        predicted = "HOME"
        predicted_team = team_name(home)
        predicted_abbrev = home_abbrev
        confidence = win_probability
    else:
        predicted = "AWAY"
        predicted_team = team_name(away)
        predicted_abbrev = away_abbrev
        confidence = 1 - win_probability

    confidence = min(confidence, 0.90)

    return {
        "awayTeam": team_name(away),
        "awayAbbreviation": away_abbrev,
        "homeTeam": team_name(home),
        "homeAbbreviation": home_abbrev,
        "matchup": f"{team_name(away)} versus {team_name(home)}",
        "predictedWinner": predicted_team,
        "predictedWinnerAbbreviation": predicted_abbrev,
        "predictionSide": predicted,
        "confidence": round(confidence, 4),
    }


def record_predictions(
    date_iso: str,
    games: list,
    standings: Dict[str, dict],
    output_dir: str,
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now(ZoneInfo(TIME_ZONE)).isoformat(timespec="seconds")
    rows = []

    for game in games:
        prediction = predict_matchup(game, standings)
        rows.append(
            {
                "date": date_iso,
                "predictionTimestamp": timestamp,
                "gameId": game.get("id") or game.get("gamePk"),
                "startTimeUTC": game.get("startTimeUTC") or game.get("gameDate", ""),
                **prediction,
            }
        )

    csv_path = os.path.join(output_dir, f"nhl_predictions_{date_iso}.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\nNHL matchups for {date_iso}:")
    if not rows:
        print("  No games scheduled.")
    for row in rows:
        print(
            f"  {row['matchup']}  ->  "
            f"{row['predictedWinner']} ({row['confidence']:.1%})"
        )
    print(f"  Saved: {csv_path}")
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> list:
    first_date = parse_iso_date(args.date)
    if args.days < 1:
        raise ValueError("--days must be at least 1.")

    standings = fetch_nhl_standings(args.nhl_api_url, args.timeout)
    standings_by_team = standings_lookup(standings)
    if not standings_by_team:
        raise RuntimeError("NHL standings returned no teams.")

    frames = []
    for offset in range(args.days):
        date_iso = (first_date + timedelta(days=offset)).strftime("%Y-%m-%d")
        games = fetch_nhl_schedule(args.nhl_api_url, date_iso, args.timeout)
        frames.append(
            record_predictions(date_iso, games, standings_by_team, args.output_dir)
        )
    return frames


def main(argv=None) -> list:
    args = build_parser().parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        return run(args)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not retrieve NHL data: {exc}") from exc


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Error: {exc}")
