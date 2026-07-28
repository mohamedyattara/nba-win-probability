import numpy as np
import xgboost as xgb
import pandas as pd

MODEL_PATH = "models/win_probability_model.json"

FEATURE_COLUMNS = [
    "score_margin",
    "seconds_remaining",
    "period",
    "is_overtime",
    "margin_time_interaction",
]


def compute_margin_time_interaction(score_margin, seconds_remaining):
    
    return score_margin / np.sqrt(seconds_remaining + 1)


class WinProbabilityModel:
    def __init__(self):
        self.model = xgb.XGBClassifier()
        self.model.load_model(MODEL_PATH)

    def predict(
        self,
        score_margin,
        seconds_remaining,
        period,
        is_overtime,
    ):
        features = pd.DataFrame(
            [{
                "score_margin": score_margin,
                "seconds_remaining": seconds_remaining,
                "period": period,
                "is_overtime": is_overtime,
                "margin_time_interaction": compute_margin_time_interaction(
                    score_margin, seconds_remaining
                ),
            }]
        )[FEATURE_COLUMNS]

        probability = self.model.predict_proba(features)[0][1]

        return float(probability)


if __name__ == "__main__":

    model = WinProbabilityModel()

    p = model.predict(
        score_margin=6,
        seconds_remaining=180,
        period=4,
        is_overtime=0,
    )

    print(f"Home win probability: {p:.1%}")