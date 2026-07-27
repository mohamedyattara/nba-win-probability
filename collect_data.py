from nba_api.stats.endpoints import playbyplayv3
from nba_api.stats.endpoints import leaguegamefinder
import pandas as pd
import requests
import time

def get_game_ids(season="2022-23", num_games=25):
    """Get a list of completed NBA game IDs for a given season."""
    print(f"Fetching game IDs for season {season}...")
    
    gamefinder = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable="Regular Season",
        league_id_nullable="00"
    )
    
    games = gamefinder.get_data_frames()[0]
    game_ids = games["GAME_ID"].unique()[:num_games]
    print(f"Found {len(game_ids)} games")
    return game_ids

def get_game_states(game_id):
    """Extract game states from play-by-play for one game."""
    try:
        pbp = playbyplayv3.PlayByPlayV3(game_id=game_id)
        df = pbp.get_data_frames()[0]
        return df
    except Exception as e:
        print(f"Error fetching game {game_id}: {e}")
        return None

if __name__ == "__main__":
    game_ids = get_game_ids(season="2022-23", num_games=25)
    
    all_games = []
    for i, game_id in enumerate(game_ids):
        print(f"Fetching game {i+1}/{len(game_ids)}: {game_id}")
        df = get_game_states(game_id)
        if df is not None:
            df["GAME_ID"] = game_id
            all_games.append(df)
        time.sleep(1)  # avoid rate limiting
    
    combined = pd.concat(all_games, ignore_index=True)
    combined.to_csv("data/raw_playbyplay.csv", index=False)
    print(f"Saved {len(combined)} plays to data/raw_playbyplay.csv")