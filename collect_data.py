import json
import os
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3

DATA_DIR = "data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.json")
COMBINED_PATH = os.path.join(DATA_DIR, "raw_playbyplay.csv")

REQUEST_TIMEOUT = 60  # seconds; stats.nba.com is slow, default timeout is too tight
REQUEST_SLEEP = 1.0   # seconds between calls, avoid rate limiting


def get_game_ids_and_labels(season="2022-23", num_games=25):
    """Get completed NBA game IDs plus the home-team-won label for each.

    LeagueGameFinder returns one row per TEAM per game (so each game appears
    twice: once for the home team, once for the away team). We use the
    MATCHUP column ("vs." = home, "@" = away) to isolate the home team's row
    and read its WL directly off of that, rather than re-deriving winners later.
    """
    print(f"Fetching game IDs for season {season}...")

    gamefinder = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00",
        timeout=REQUEST_TIMEOUT,
    )
    games = gamefinder.get_data_frames()[0]

    home_games = games[games["MATCHUP"].str.contains("vs.")].copy()
    home_games["HOME_WIN"] = (home_games["WL"] == "W").astype(int)

    labels = home_games.set_index("GAME_ID")["HOME_WIN"].to_dict()

    game_ids = list(labels.keys())[:num_games]
    print(f"Found {len(game_ids)} games")
    return game_ids, labels


def get_game_plays(game_id, home_win):
    """Fetch play-by-play for one game, clean scores, attach the label.

    Returns None (and logs why) on any failure so a bad game doesn't kill
    the whole run.
    """
    try:
        pbp = playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=REQUEST_TIMEOUT)
        df = pbp.get_data_frames()[0]
    except Exception as e:
        print(f"  ERROR fetching game {game_id}: {e}")
        return None

    if df.empty:
        print(f"  WARNING: game {game_id} returned 0 plays, skipping")
        return None

    # scoreHome/scoreAway only populate on scoring events; blank/empty
    # elsewhere. Coerce to numeric, forward-fill within the game, and treat
    # any leading gap (before the first score) as 0-0.
    for col in ("scoreHome", "scoreAway"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].ffill().fillna(0).astype(int)

    df["HOME_WIN"] = home_win
    print(f"  {len(df)} plays fetched for game {game_id}")
    return df


def load_manifest():
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH) as f:
            return json.load(f)
    return {"completed_game_ids": []}


def save_manifest(manifest):
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


def main(season="2022-23", num_games=25):
    os.makedirs(RAW_DIR, exist_ok=True)

    game_ids, labels = get_game_ids_and_labels(season=season, num_games=num_games)
    manifest = load_manifest()
    completed = set(manifest["completed_game_ids"])

    for i, game_id in enumerate(game_ids):
        game_path = os.path.join(RAW_DIR, f"{game_id}.csv")

        if game_id in completed and os.path.exists(game_path):
            print(f"Skipping game {i+1}/{len(game_ids)}: {game_id} (already done)")
            continue

        print(f"Fetching game {i+1}/{len(game_ids)}: {game_id}")
        df = get_game_plays(game_id, home_win=labels.get(game_id))

        if df is not None:
            # Write this game's plays immediately so a crash mid-run only
            # costs you the current game, not the whole batch.
            df.to_csv(game_path, index=False)
            completed.add(game_id)
            manifest["completed_game_ids"] = sorted(completed)
            save_manifest(manifest)

        time.sleep(REQUEST_SLEEP)

    # Combine whatever has been fetched so far (resumable runs still produce
    # a usable combined file even if some games failed).
    all_dfs = []
    for game_id in completed:
        game_path = os.path.join(RAW_DIR, f"{game_id}.csv")
        if os.path.exists(game_path):
            all_dfs.append(pd.read_csv(game_path))

    if not all_dfs:
        print("No games fetched successfully, nothing to combine.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(COMBINED_PATH, index=False)
    print(f"Saved {len(combined)} plays from {len(all_dfs)} games to {COMBINED_PATH}")


if __name__ == "__main__":
    main(season="2022-23", num_games=300)