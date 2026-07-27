import pandas as pd

FEATURES_PATH = "data/features.csv"


def main():
    df = pd.read_csv(FEATURES_PATH)
    print(f"Loaded {len(df)} rows across {df['game_id'].nunique()} games\n")

    # --- Label balance ---
    # Home win is a per-GAME label, but it's stored on every row (one row
    # per play). Deduplicate to game-level before checking balance, or
    # you'll just be counting rows, not games.
    per_game = df.drop_duplicates("game_id")
    win_counts = per_game["home_win"].value_counts()
    print("Home win balance (by game, not by row):")
    print(win_counts)
    print(f"Home win rate: {per_game['home_win'].mean():.1%}\n")

    # --- Score margin sanity ---
    print("score_margin stats:")
    print(df["score_margin"].describe())
    extreme = df[df["score_margin"].abs() > 40]
    print(f"\nRows with |score_margin| > 40: {len(extreme)}")
    if len(extreme) > 0:
        print(extreme[["game_id", "action_number", "score_margin", "period"]].head(10))
    print()

    # --- Seconds remaining sanity ---
    print("seconds_remaining stats:")
    print(df["seconds_remaining"].describe())
    bad_time = df[(df["seconds_remaining"] < 0) | (df["seconds_remaining"] > 2880)]
    print(f"\nRows with seconds_remaining out of [0, 2880]: {len(bad_time)}\n")

    # --- Missing values ---
    print("Null counts per column:")
    print(df.isna().sum())

    # --- Overtime presence ---
    ot_games = per_game[per_game["game_id"].isin(df[df["is_overtime"] == 1]["game_id"])]
    print(f"\nGames that went to overtime: {ot_games['game_id'].nunique()}")


if __name__ == "__main__":
    main()