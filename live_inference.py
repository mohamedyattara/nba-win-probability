"""
Live win-probability polling.

Live mode (default): polls nba_api's live endpoints for a real in-progress
game. Only useful once the NBA season is active (Oct-June).

Replay mode: re-plays a historical game from data/raw/ at a fixed interval,
so the pipeline can be demoed/tested at any time of year, including now.
"""

import argparse
import sys
import time
from datetime import datetime

import pandas as pd

from build_feature import parse_clock_to_seconds, seconds_remaining_in_game
from predict import WinProbabilityModel

POLL_INTERVAL_SECONDS = 10
REPLAY_INTERVAL_SECONDS = 1.5


def get_todays_games():
    """List today's games from the live scoreboard."""
    from nba_api.live.nba.endpoints import scoreboard

    board = scoreboard.ScoreBoard()
    return board.games.get_dict()


def get_latest_action(game_id):
    """Fetch live play-by-play for a game, return the most recent action."""
    from nba_api.live.nba.endpoints import playbyplay

    pbp = playbyplay.PlayByPlay(game_id)
    actions = pbp.actions.get_dict()
    return actions[-1] if actions else None


def action_to_model_inputs(period, clock_str, score_home, score_away):
    
    seconds_left_in_period = parse_clock_to_seconds(clock_str)
    seconds_remaining = seconds_remaining_in_game(period, seconds_left_in_period)
    if pd.isna(seconds_remaining):
        seconds_remaining = 0

    return {
        "score_margin": int(score_home) - int(score_away),
        "seconds_remaining": seconds_remaining,
        "period": period,
        "is_overtime": int(period >= 5),
    }


def print_update(period, clock_str, score_home, score_away, prob):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(
        f"[{timestamp}] Q{period} {clock_str} | "
        f"Home {score_home} - Away {score_away} | "
        f"Home win probability: {prob:.1%}"
    )


def run_live(game_id, poll_interval=POLL_INTERVAL_SECONDS):
    model = WinProbabilityModel()
    print(f"Polling live win probability for game {game_id} every {poll_interval}s. Ctrl+C to stop.\n")

    last_action_number = None
    while True:
        try:
            action = get_latest_action(game_id)
        except Exception as e:
            print(f"Error fetching play-by-play: {e}")
            time.sleep(poll_interval)
            continue

        if action is None:
            print("No plays yet -- game may not have started.")
            time.sleep(poll_interval)
            continue

        if action["actionNumber"] == last_action_number:
            time.sleep(poll_interval)
            continue
        last_action_number = action["actionNumber"]

        inputs = action_to_model_inputs(
            period=action["period"],
            clock_str=action["clock"],
            score_home=action["scoreHome"],
            score_away=action["scoreAway"],
        )
        prob = model.predict(**inputs)
        print_update(action["period"], action["clock"], action["scoreHome"], action["scoreAway"], prob)

        time.sleep(poll_interval)


def run_replay(game_id, interval=REPLAY_INTERVAL_SECONDS):
    """Replay a game already saved in data/raw/{game_id}.csv, one play at
    a time, calling the model exactly as live mode would. Useful for
    demos and testing outside the NBA season.
    """
    path = f"data/raw/00{game_id}.csv"
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"No local file at {path}. Pass a game_id that exists in data/raw/.")
        sys.exit(1)

    model = WinProbabilityModel()
    print(f"Replaying game {game_id} ({len(df)} plays) at {interval}s/play. Ctrl+C to stop.\n")

    for _, row in df.iterrows():
        inputs = action_to_model_inputs(
            period=row["period"],
            clock_str=row["clock"],
            score_home=row["scoreHome"],
            score_away=row["scoreAway"],
        )
        prob = model.predict(**inputs)
        print_update(row["period"], row["clock"], row["scoreHome"], row["scoreAway"], prob)
        time.sleep(interval)


def choose_todays_game():
    games = get_todays_games()
    if not games:
        print("No live games today.")
        sys.exit(0)

    print("Today's games:")
    for g in games:
        print(f"  {g['gameId']}: {g['awayTeam']['teamTricode']} @ {g['homeTeam']['teamTricode']} - {g['gameStatusText']}")

    return games[0]["gameId"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live or replayed NBA win probability")
    parser.add_argument("game_id", nargs="?", help="Game ID to track/replay")
    parser.add_argument("--replay", action="store_true", help="Replay a historical game from data/raw/")
    args = parser.parse_args()

    if args.replay:
        if not args.game_id:
            print("Replay mode requires a game_id, e.g.: python live_inference.py 22201230 --replay")
            sys.exit(1)
        run_replay(args.game_id)
    else:
        game_id = args.game_id or choose_todays_game()
        run_live(game_id)