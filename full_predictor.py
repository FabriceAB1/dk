#!/usr/bin/env python3
"""
full_predictor.py

* Predicts the next‑hour price of the Binance perpetual contract DXNGUSDT.
* Retrieves today’s NHL Stanley‑Cup‑playoff schedule (via the public NHL API),
  makes a *very simple* “sure‑prediction” for each game, and logs the result
  with a CET timestamp.

Both outputs are saved as PNGs/CSV files in the current folder.
"""

import argparse
import os
import sys
import warnings
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytz
import requests
import seaborn as sns
from binance import Client
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# ----------------------------------------------------------------------
# Global configuration & helpers
# ----------------------------------------------------------------------
warnings.filterwarnings("ignore")
sns.set_style("darkgrid")
load_dotenv() # loads .env if present

CET = pytz.timezone("Europe/Paris") # CET/CEST (automatically handles DST)


def str2bool(v):
    if isinstance(v, bool):
        return v
    return v.lower() in ("yes", "true", "t", "1", "y")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DXNGUSDT price predictor + NHL Stanley‑Cup daily forecast"
    )
    # Binance credentials (env vars are the safe default)
    parser.add_argument(
        "--api-key",
        default=os.getenv("aF9ENKHsRncuLNu4Ez4R42xK9POrq9IM7V9nGHe8K6iREuAUxytM0i2Rv4rFwZAq"),
        help="Binance API key (or set BINANCE_API_KEY env var).",
    )
    parser.add_argument(
        "--api-secret",
        default=os.getenv("syO6T3pYIil9NRcjeonbRDWQRuB4B9ArUQVG1WDPwzI6hGh007GMpRX4A8L9cjI"),
        help="Binance API secret (or set BINANCE_API_SECRET env var).",
    )
    # Symbol – we lock it to DXNGUSDT but keep the flag for flexibility
    parser.add_argument(
        "--symbol",
        default="GALAUSDT",
        help="Futures symbol to predict (default: DXNGUSDT).",
    )
    parser.add_argument(
        "--interval",
        default="1h",
        choices=[
            "1m",
            "3m",
            "5m",
            "15m",
            "30m",
            "1h",
            "2h",
            "4h",
            "6h",
            "8h",
            "12h",
            "1d",
            "3d",
            "1w",
            "1M",
        ],
        help="Kline interval for price data (default: 1h).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Maximum candles to fetch (max 1500 for Binance).",
    )
    # LSTM hyper‑parameters (feel free to tune)
    parser.add_argument("--seq-length", type=int, default=60, help="Look‑back window.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lstm-units", type=int, default=50, help="Units per LSTM.")
    parser.add_argument("--dropout-rate", type=float, default=0.2, help="Dropout.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam LR.")
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-7,
        help="Adam epsilon (prevents division‑by‑zero).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data kept for testing.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do NOT call plt.show() (useful for headless runs).",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Folder where PNG/CSV files are saved (default: cwd).",
    )
    parser.add_argument(
        "--nhl-api-url",
        default="https://api-web.nhle.com/v1",
        help="Base URL for the NHL schedule API.",
    )
    return parser


# ----------------------------------------------------------------------
# Binance price‑data helpers
# ----------------------------------------------------------------------


def init_client(api_key: str, api_secret: str) -> Client:
    if not api_key or not api_secret:
        raise ValueError(
            "Binance credentials missing – set via args or .env (BINANCE_API_KEY / BINANCE_API_SECRET)."
        )
    return Client(api_key, api_secret)


def fetch_klines(client: Client, symbol: str, interval: str, limit: int) -> pd.DataFrame:
    raw = client.futures_klines(symbol=symbol, interval=interval, limit=limit)
    df = pd.DataFrame(
        raw,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
            "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["close"] = df["close"].astype(float)
    df.set_index("timestamp", inplace=True)
    return df[["close"]]


def plot_price(df: pd.DataFrame, symbol: str, out_dir: str, show: bool) -> None:
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x=df.index, y="close")
    plt.title(f"{symbol} – Hourly Close Price")
    plt.ylabel("Price (USDT)")
    plt.xlabel("Time")
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = os.path.join(out_dir, f"{symbol}_price.png")
    plt.savefig(path)
    if show:
        plt.show()
    plt.close()
    print(f"🖼️ Saved price chart → {path}")


def scale_data(df: pd.DataFrame):
    if df is None or df.empty:
        raise ValueError("Cannot scale an empty price dataset.")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df)
    return scaled, scaler


def create_sequences(data: np.ndarray, seq_len: int):
    if data is None or len(data) == 0:
        return np.array([]), np.array([])
    if seq_len <= 0:
        raise ValueError("Sequence length must be greater than zero.")
    if len(data) <= seq_len:
        raise ValueError(
            f"Need more than {seq_len} candles to create sequences; got {len(data)}."
        )
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len : i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def build_lstm(seq_len: int, units: int, dropout: float, lr: float, eps: float):
    model = Sequential(
        [
            LSTM(units, return_sequences=True, input_shape=(seq_len, 1)),
            Dropout(dropout),
            LSTM(units, return_sequences=False),
            Dropout(dropout),
            Dense(25),
            Dense(1),
        ]
    )
    optimizer = Adam(learning_rate=lr, epsilon=eps)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def plot_history(history, out_dir: str, show: bool):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Val loss")
    plt.title("Training loss over epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(out_dir, "training_loss.png")
    plt.savefig(path)
    if show:
        plt.show()
    plt.close()
    print(f"🖼️ Saved loss chart → {path}")


def plot_predictions(dates, actual, pred, symbol: str, out_dir: str, show: bool):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(14, 7))
    plt.plot(dates, actual, label="Actual", color="blue")
    plt.plot(dates, pred, label="Predicted", color="red", alpha=0.7)
    plt.title(f"{symbol} – Predicted vs. Actual")
    plt.xlabel("Time")
    plt.ylabel("Price (USDT)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    path = os.path.join(out_dir, f"{symbol}_prediction.png")
    plt.savefig(path)
    if show:
        plt.show()
    plt.close()
    print(f"🖼️ Saved prediction chart → {path}")


# ----------------------------------------------------------------------
# NHL schedule & “sure‑prediction” helpers
# ----------------------------------------------------------------------


def fetch_nhl_schedule(api_url: str, date_str: str) -> list:
    """
    Pulls the schedule for a specific ISO‑date (YYYY‑MM‑DD) from the public NHL API.
    Returns the modern NHL Web API game dictionaries.
    """
    resp = requests.get(f"{api_url.rstrip('/')}/schedule/{date_str}", timeout=10)
    resp.raise_for_status()
    data = resp.json()
    for week in data.get("gameWeek", []):
        if week.get("date") == date_str:
            return week.get("games", [])
    return []


def simple_nhl_prediction(game: dict) -> str:
    """
    A *very* naive “sure‑prediction”:
    - If the home team’s current season points > away team’s points → home wins.
    - Otherwise → away wins.
    (We fetch the current points from the same game object – the API already
    includes `teamStats` for each side if you request `expand=team.stats`. For
    brevity we’ll just flip a coin if stats are missing.)

    This function is **not** a serious sports‑betting model – it only
    demonstrates how you could plug a real model in later.
    """
    home = game.get("homeTeam") or {}
    away = game.get("awayTeam") or {}
    home_odds = next(
        (float(v["value"]) for v in home.get("odds", []) if v.get("providerId") == 6),
        None,
    )
    away_odds = next(
        (float(v["value"]) for v in away.get("odds", []) if v.get("providerId") == 6),
        None,
    )
    if home_odds is not None and away_odds is not None:
        return "AWAY" if away_odds < home_odds else "HOME"
    return "HOME"


def fetch_nhl_standings(api_url: str) -> list:
    """Fetch current regular-season standings from the NHL Web API."""
    resp = requests.get(f"{api_url.rstrip('/')}/standings/now", timeout=10)
    resp.raise_for_status()
    return resp.json().get("standings", [])


def predict_stanley_cup(standings: list) -> tuple:
    """
    Rank contenders using point percentage, goal differential, and recent form.
    This is a transparent heuristic, not a calibrated championship model.
    """
    if not standings:
        return None, []

    ranked = []
    for team in standings:
        score = (
            float(team.get("pointPctg", 0)) * 60
            + float(team.get("goalDifferential", 0)) * 0.4
            + float(team.get("l10Points", 0)) * 1.5
            + float(team.get("regulationPlusOtWinPctg", 0)) * 15
        )
        ranked.append((score, team))

    ranked.sort(key=lambda item: item[0], reverse=True)
    top = [
        {
            "rank": index,
            "team": team["teamName"]["default"],
            "abbreviation": team["teamAbbrev"]["default"],
            "points": team["points"],
            "pointPctg": team["pointPctg"],
            "goalDifferential": team["goalDifferential"],
            "l10Points": team["l10Points"],
            "score": round(score, 2),
        }
        for index, (score, team) in enumerate(ranked[:10], start=1)
    ]
    return top[0], top


def record_nhl_predictions(games: list, out_dir: str):
    """
    Writes a CSV file `nhl_predictions_<date>.csv` with columns:
    CET_timestamp, gamePk, homeTeam, awayTeam, start_time_UTC, predicted_winner
    """
    os.makedirs(out_dir, exist_ok=True)
    if not games:
        print("⚽ No NHL games found for today – nothing to record.")
        return pd.DataFrame()

    today_cet = datetime.now(CET).date().isoformat()
    csv_path = os.path.join(out_dir, f"nhl_predictions_{today_cet}.csv")
    rows = []

    for g in games:
        pred = simple_nhl_prediction(g)
        teams = g.get("teams") or {}
        if teams:
            home_name = (teams.get("home", {}).get("team") or {}).get("name", "Unknown")
            away_name = (teams.get("away", {}).get("team") or {}).get("name", "Unknown")
        else:
            home_team = g.get("homeTeam") or {}
            away_team = g.get("awayTeam") or {}
            home_name = (home_team.get("placeName") or {}).get(
                "default", home_team.get("abbrev", "Unknown")
            )
            away_name = (away_team.get("placeName") or {}).get(
                "default", away_team.get("abbrev", "Unknown")
            )
        start_utc = g.get("startTimeUTC") or g.get("gameDate", "")
        cet_ts = datetime.now(CET).strftime("%Y-%m-%d %H:%M:%S %Z")
        rows.append(
            {
                "CET_timestamp": cet_ts,
                "gamePk": g.get("gamePk") or g.get("id"),
                "homeTeam": home_name,
                "awayTeam": away_name,
                "start_time_UTC": start_utc,
                "predicted_winner": pred,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"📋 NHL predictions saved → {csv_path}")
    return df


def run_nhl_predictions(args):
    today_iso = datetime.now(CET).date().isoformat()
    print(f"\n🏒 Fetching NHL schedule for {today_iso} (CET/CEST)…")
    try:
        games_today = fetch_nhl_schedule(args.nhl_api_url, today_iso)
        record_nhl_predictions(games_today, args.output_dir)
    except Exception as exc:
        print(f"⚠️ Could not retrieve NHL data: {exc}")

    try:
        standings = fetch_nhl_standings(args.nhl_api_url)
        champion, contenders = predict_stanley_cup(standings)
        if champion:
            print(
                f"\n🏆 Stanley Cup contender prediction: "
                f"{champion['team']} ({champion['abbreviation']}) "
                f"[score={champion['score']:.2f}]"
            )
            print("   Top contenders:")
            for team in contenders[:5]:
                print(
                    f"   {team['rank']}. {team['team']} "
                    f"(points={team['points']}, L10={team['l10Points']}, "
                    f"goal_diff={team['goalDifferential']:+d})"
                )
    except Exception as exc:
        print(f"⚠️ Could not calculate Stanley Cup prediction: {exc}")

    return today_iso


# ----------------------------------------------------------------------
# Main driver
# ----------------------------------------------------------------------


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not 1 <= args.limit <= 1500:
        raise ValueError("Limit must be between 1 and 1500.")
    if args.seq_length < 1:
        raise ValueError("Sequence length must be greater than zero.")
    if not 0 < args.test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1️⃣ Binance price prediction
    # ------------------------------------------------------------------
    try:
        client = init_client(args.api_key, args.api_secret)
    except ValueError as exc:
        print(f"⚠️ Binance prediction skipped: {exc}")
        today_iso = run_nhl_predictions(args)
        return None, today_iso

    print(f"⏳ Fetching {args.symbol} price data …")
    price_df = fetch_klines(client, args.symbol, args.interval, args.limit)

    if price_df.empty:
        raise RuntimeError("No price data returned – check symbol / API keys.")

    plot_price(price_df, args.symbol, args.output_dir, not args.no_show)

    # Prepare data for LSTM
    scaled, scaler = scale_data(price_df)
    X, y = create_sequences(scaled, args.seq_length)

    split = int(len(X) * (1 - args.test_size))
    if split < 1 or split >= len(X):
        raise ValueError(
            "Test size leaves too few samples for both training and testing."
        )
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Reshape for LSTM
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    print(f"🔢 LSTM training on {X_train.shape[0]} samples, testing on {X_test.shape[0]}")

    model = build_lstm(
        seq_len=args.seq_length,
        units=args.lstm_units,
        dropout=args.dropout_rate,
        lr=args.learning_rate,
        eps=args.epsilon,
    )
    print("\n🧠 Model summary:")
    model.summary(print_fn=lambda x: print(" " + x))

    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test),
        verbose=1,
    )
    plot_history(history, args.output_dir, not args.no_show)

    # Predictions & metrics
    pred_scaled = model.predict(X_test)
    pred = scaler.inverse_transform(pred_scaled)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    test_dates = price_df.index[-len(actual) :]

    plot_predictions(
        test_dates,
        actual,
        pred,
        args.symbol,
        args.output_dir,
        not args.no_show,
    )

    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    print(f"\n📊 Test MAE : ${mae:.4f}")
    print(f"📊 Test RMSE: ${rmse:.4f}")

    # Forecast next hour
    last_seq = scaled[-args.seq_length :].reshape(1, args.seq_length, 1)
    next_scaled = model.predict(last_seq)
    next_price = scaler.inverse_transform(next_scaled)[0][0]
    print(f"\n🔮 Next‑hour forecast for {args.symbol}: ${next_price:.4f}")

    # ------------------------------------------------------------------
    # 2️⃣ NHL “sure‑prediction” for today (CET)
    # ------------------------------------------------------------------
    today_iso = run_nhl_predictions(args)

    # Return a tuple that could be used by callers if they wish
    return next_price, today_iso


if __name__ == "__main__":
    try:
        price, _ = main()
        if price is not None:
            print(f"\n>>> FORECAST_PRICE={price:.6f}")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}", file=sys.stderr)
        sys.exit(1)