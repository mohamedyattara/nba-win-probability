import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit

FEATURES_PATH = "data/features.csv"
MODEL_PATH = "models/win_probability_model.json"

FEATURE_COLUMNS = [
    "score_margin",
    "seconds_remaining",
    "period",
    "is_overtime",
    "margin_time_interaction",
]
LABEL_COLUMN = "home_win"


def load_data(path=FEATURES_PATH):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows across {df['game_id'].nunique()} games")
    return df


def split_by_game(df, test_size=0.2, random_state=42):
    """Split rows into train/test sets, keeping every play from a given
    game entirely on one side of the split.

    A row-level random split would let plays from the same game appear in
    both train and test. Since every play in a game shares the same final
    label, the model would effectively see the answer during training and
    look artificially accurate at test time.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["game_id"]))

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    overlap = set(train_df["game_id"]) & set(test_df["game_id"])
    assert not overlap, f"Game ID leakage between train/test: {overlap}"

    print(
        f"Train: {len(train_df)} rows / {train_df['game_id'].nunique()} games | "
        f"Test: {len(test_df)} rows / {test_df['game_id'].nunique()} games"
    )
    return train_df, test_df


def train_model(train_df, test_df):
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[LABEL_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[LABEL_COLUMN]

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=20,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    print(f"Best iteration: {model.best_iteration} (of 300 requested)")
    return model


def evaluate(model, test_df):
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[LABEL_COLUMN]
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print("\n--- Overall metrics ---")
    print(f"Accuracy:    {accuracy_score(y_test, preds):.4f}")
    print(f"Log loss:    {log_loss(y_test, probs):.4f}")
    print(f"Brier score: {brier_score_loss(y_test, probs):.4f}")

    
    print("\n--- Calibration check (predicted vs. actual win rate by bucket) ---")
    calib_df = pd.DataFrame({"prob": probs, "actual": y_test.values})
    calib_df["bucket"] = pd.cut(calib_df["prob"], bins=np.arange(0, 1.1, 0.1))
    calibration = calib_df.groupby("bucket", observed=True).agg(
        predicted_avg=("prob", "mean"),
        actual_rate=("actual", "mean"),
        n=("actual", "count"),
    )
    print(calibration)

    # --- Feature importance ---
    print("\n--- Feature importance ---")
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    print(importances.sort_values(ascending=False))


def save_model(model, path=MODEL_PATH):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save_model(path)
    print(f"\nModel saved to {path}")


def main():
    df = load_data()
    train_df, test_df = split_by_game(df)
    model = train_model(train_df, test_df)
    evaluate(model, test_df)
    save_model(model)


if __name__ == "__main__":
    main()