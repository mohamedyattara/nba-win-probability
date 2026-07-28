import asyncio
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from build_feature import parse_clock_to_seconds, seconds_remaining_in_game  # noqa: E402
from live_inference import action_to_model_inputs, get_latest_action, get_todays_games  # noqa: E402
from predict import WinProbabilityModel  # noqa: E402

app = FastAPI(title="NBA Win Probability API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Loaded once at startup and reused across every request -- reloading the
# model per-request would add unnecessary latency to a real-time endpoint.
model = WinProbabilityModel()


class PredictRequest(BaseModel):
    score_margin: int
    seconds_remaining: float
    period: int
    is_overtime: int


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def predict(req: PredictRequest):
    """Direct prediction from raw inputs -- useful for testing arbitrary
    hypothetical game states without a live or replayed game attached.
    """
    prob = model.predict(
        score_margin=req.score_margin,
        seconds_remaining=req.seconds_remaining,
        period=req.period,
        is_overtime=req.is_overtime,
    )
    return {"home_win_probability": prob}


@app.get("/api/games/today")
def games_today():
    try:
        games = get_todays_games()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not fetch live games: {e}")

    return [
        {
            "game_id": g["gameId"],
            "home_team": g["homeTeam"]["teamTricode"],
            "away_team": g["awayTeam"]["teamTricode"],
            "status": g["gameStatusText"],
        }
        for g in games
    ]


@app.get("/api/games/local")
def games_local():
    """List games available locally for replay mode (data/raw/*.csv)."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    if not raw_dir.exists():
        return []
    return sorted(p.stem for p in raw_dir.glob("*.csv"))


def _play_to_payload(period, clock, home_score, away_score, prob):
    return {
        "period": int(period),
        "clock": clock,
        "home_score": int(home_score),
        "away_score": int(away_score),
        "home_win_probability": round(float(prob), 4),
    }


async def stream_replay(websocket: WebSocket, game_id: str, interval: float = 1.5):
    path = PROJECT_ROOT / "data" / "raw" / f"{game_id}.csv"
    if not path.exists():
        await websocket.send_json({"error": f"No local data for game {game_id}"})
        return

    df = pd.read_csv(path)
    for _, row in df.iterrows():
        inputs = action_to_model_inputs(
            period=row["period"],
            clock_str=row["clock"],
            score_home=row["scoreHome"],
            score_away=row["scoreAway"],
        )
        prob = model.predict(**inputs)
        await websocket.send_json(
            _play_to_payload(row["period"], row["clock"], row["scoreHome"], row["scoreAway"], prob)
        )
        await asyncio.sleep(interval)

    await websocket.send_json({"done": True})


async def stream_live(websocket: WebSocket, game_id: str, interval: float = 10.0):
    last_action_number = None
    loop = asyncio.get_event_loop()

    while True:
        try:
            # get_latest_action makes a blocking HTTP request; run it in a
            # thread pool so it doesn't stall the async event loop and block
            # other connected dashboard clients.
            action = await loop.run_in_executor(None, get_latest_action, game_id)
        except Exception as e:
            await websocket.send_json({"error": str(e)})
            await asyncio.sleep(interval)
            continue

        if action is None:
            await asyncio.sleep(interval)
            continue

        if action["actionNumber"] == last_action_number:
            await asyncio.sleep(interval)
            continue
        last_action_number = action["actionNumber"]

        inputs = action_to_model_inputs(
            period=action["period"],
            clock_str=action["clock"],
            score_home=action["scoreHome"],
            score_away=action["scoreAway"],
        )
        prob = model.predict(**inputs)
        await websocket.send_json(
            _play_to_payload(action["period"], action["clock"], action["scoreHome"], action["scoreAway"], prob)
        )
        await asyncio.sleep(interval)


@app.websocket("/ws/{game_id}")
async def ws_predictions(websocket: WebSocket, game_id: str, mode: str = "replay"):
    await websocket.accept()
    try:
        if mode == "live":
            await stream_live(websocket, game_id)
        else:
            await stream_replay(websocket, game_id)
    except WebSocketDisconnect:
        pass


# Mounted last so it doesn't shadow the /api and /ws routes above.
static_dir = Path(__file__).resolve().parent / "dashboard"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="dashboard")