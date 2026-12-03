# NBA Real-Time Win Probability Engine

A full-stack machine learning system that predicts a team's live win probability during an NBA game, updating after every play. Built end-to-end: historical data collection → feature engineering → XGBoost model training → real-time inference → live dashboard, containerized with Docker and deployed on Azure.

**Live demo:** [APP-URL](https://nba-win-probability.livelypond-003a325a.northcentralus.azurecontainerapps.io) — select **Replay**, enter a game ID like `22201230`, and hit Connect. *(The app scales to zero when idle, so the first load may take a few seconds.)*

![Dashboard](dashboard.gif)

## What it does

Feed it a game — live or historical — and it streams a running "home team win probability" to a browser dashboard in real time, along with score, clock, and a probability trend line, as the game unfolds play by play.

## Architecture

```
collect_data.py  --> data/raw/*.csv       (historical play-by-play + game outcomes, via nba_api)
build_feature.py --> data/features.csv    (score margin, time remaining, interaction features)
model.py         --> models/*.json        (XGBoost classifier, game-level train/test split)
predict.py                                (loads trained model, exposes predict())
live_inference.py                         (polls live NBA games, or replays historical ones)
api/main.py                               (FastAPI: REST + WebSocket serving)
api/dashboard/index.html                  (live-updating browser dashboard)
```

Data flows one direction through this pipeline: each stage's output is the next stage's input, and the feature-computation logic (`build_feature.py`) is imported directly by the live-inference layer rather than reimplemented, so live predictions can never drift from what the model was actually trained on.

## Tech stack

Python, [nba_api](https://github.com/swar/nba_api), pandas, scikit-learn, XGBoost, FastAPI, uvicorn, vanilla JS (WebSocket client, no frontend framework), Docker, Azure Container Registry, Azure Container Apps

## Model

- **Input features:** score margin, seconds remaining in game, period, overtime flag, and a score-margin/time interaction term (a 10-point lead means very different things with 40 minutes left vs. 30 seconds left)
- **Training data:** 500 games / ~243,000 individual plays from the 2022-23 NBA regular season
- **Validation:** split by game (not by individual play) to prevent data leakage — every play from a given game stays entirely in either train or test
- **Performance:** ~72% accuracy, 0.17 Brier score, well-calibrated at the extremes (predictions near 0% or 100% are reliable)

**Known limitation:** calibration is weaker in the 40-60% "toss-up" range — the model can't currently distinguish *why* a team has a given lead (a dominant team building a steady lead vs. a lucky run), because that signal isn't present in the current feature set. Adding possession tracking or a team-strength prior would likely address this; documented here rather than solved, as a deliberate v1 scope decision.

## Running it locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Collect historical data (resumable — safe to interrupt and rerun)
python collect_data.py

# 3. Build the feature table
python build_feature.py

# 4. Optional: validate data quality
python sanity_check.py

# 5. Train the model
python model.py

# 6. Run the dashboard
uvicorn api.main:app --reload
```

Then open `http://127.0.0.1:8000`, enter a game ID (any file in `data/raw/` works for replay mode; both `22201230` and `0022201230` formats are accepted), and hit Connect.

## Live vs. replay mode

The dashboard supports two modes: **live**, which polls `nba_api`'s live endpoints for an in-progress NBA game, and **replay**, which steps through a saved historical game at a fast interval. Replay mode exists so the system is demoable and testable year-round, independent of whether a real NBA game happens to be in progress — and it reads from local data, so it works reliably in the cloud deployment.

## Deployment

The app runs as a single container: FastAPI serves the dashboard, the REST API, and the WebSocket stream from one origin.

- **Docker:** the image contains only what inference needs — the API, the trained model, and the replay data (`data/raw/`). Training scripts, notebooks, and the virtual environment are excluded via `.dockerignore`.
- **Azure Container Registry** stores versioned images (`v1`, `v2`, ...), so any release can be rolled back.
- **Azure Container Apps** runs the container with HTTPS-only ingress (the dashboard automatically switches to secure WebSockets, `wss://`) and scales to zero when idle to keep costs near zero.

```bash
# Build and test locally
docker build -t nba-win-probability .
docker run -p 8000:8000 nba-win-probability   # then open http://localhost:8000

# Push a new version
docker tag nba-win-probability <registry>.azurecr.io/nba-win-probability:v2
docker push <registry>.azurecr.io/nba-win-probability:v2
# Then update the Container App to the new tag (creates a new revision)
```

> **Note:** `data/raw/` is not tracked in git (~36 MB). Run `collect_data.py` before building the image.

## Future improvements

- Possession tracking and team-strength priors to address the mid-range calibration gap
- Player-level features (injuries, foul trouble)
- Expand training data beyond a single season
- CI/CD with GitHub Actions (requires moving replay data to Azure Blob Storage)