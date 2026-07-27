import glob
import os
import re

import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
OUTPUT_PATH = "data/features.csv"

PERIOD_SECONDS = 720  # 12 minutes per regulation quarter
OT_SECONDS = 300      # 5 minutes per overtime period
REGULATION_TOTAL = PERIOD_SECONDS * 4  # 2880 seconds


def parse_clock_to_seconds(clock_str):
    """Convert 'PT11M32.00S' style ISO-8601 duration strings to seconds left
    in the current period. Returns 0 on anything unparseable (e.g. end of
    period markers) rather than raising, since we don't want one bad row to
    kill the whole feature build.
    """
    if pd.isna(clock_str):
        return 0.0

    match = re.match(r"PT(\d+)M([\d.]+)S", str(clock_str))
    if not match:
        return 0.0

    minutes, seconds = match.groups()
    return int(minutes) * 60 + float(seconds)


def seconds_remaining_in_game(period, seconds_left_in_period):
    """Total seconds left in the game, given the current period and seconds
    left within that period. Overtime periods return NaN since we don't
    know in advance how many OTs will be played -- see is_overtime instead.
    """
    if period <= 4:
        completed_periods = 4 - period
        return completed_periods * PERIOD_SECONDS + seconds_left_in_period
    return np.nan


def load_raw_games(raw_dir=RAW_DIR):
    """Read every per-game CSV in data/raw/ and concatenate them.

    collect_data.py writes one file per game (e.g. data/raw/0022200001.csv)
    and only produces a combined data/raw_playbyplay.csv if the whole run
    finishes without interruption. Reading the per-game files directly means
    this script works even after a partial/crashed collection run.
    """
    game_files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not game_files:
        raise FileNotFoundError(
            f"No per-game CSVs found in {raw_dir}/. Run collect_data.py first."
        )

    print(f"Found {len(game_files)} per-game files in {raw_dir}/")
    dfs = [pd.read_csv(f) for f in game_files]
    return pd.concat(dfs, ignore_index=True)


def build_features(raw_dir=RAW_DIR, output_path=OUTPUT_PATH):
    df = load_raw_games(raw_dir)
    print(f"Loaded {len(df)} plays across {df['gameId'].nunique()} games")

    features = pd.DataFrame()
    features["game_id"] = df["gameId"]
    features["action_number"] = df["actionNumber"]

    # --- Score margin ---
    features["score_margin"] = df["scoreHome"] - df["scoreAway"]

    # --- Time remaining ---
    seconds_left_in_period = df["clock"].apply(parse_clock_to_seconds)
    features["is_overtime"] = (df["period"] >= 5).astype(int)
    features["seconds_remaining"] = [
        seconds_remaining_in_game(p, s)
        for p, s in zip(df["period"], seconds_left_in_period)
    ]
    # Overtime rows have no well-defined "seconds left in game" (open-ended);
    # fill with 0 so the column stays numeric, and rely on is_overtime to let
    # the model treat these rows differently rather than pretending regulation
    # time-remaining logic still applies.
    features["seconds_remaining"] = features["seconds_remaining"].fillna(0)

    features["period"] = df["period"]

    # --- Interaction term ---
    # Down-weights a large score margin early in the game, up-weights the
    # same margin late. +1 avoids divide-by-zero at the final buzzer.
    features["margin_time_interaction"] = features["score_margin"] / np.sqrt(
        features["seconds_remaining"] + 1
    )

    # --- Label ---
    features["home_win"] = df["HOME_WIN"]

    features.to_csv(output_path, index=False)
    print(f"Saved {len(features)} feature rows to {output_path}")
    return features


if __name__ == "__main__":
    build_features()