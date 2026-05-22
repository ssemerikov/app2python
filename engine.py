"""Air Quality Monitoring Engine.

API clients (OpenWeatherMap + WAQI), SQLite cache, ML forecasting (Prophet),
and utilities for the air quality dashboard.
"""

import os
import json
import sqlite3
import time
import random

import pandas as pd
import requests

# ── Constants ───────────────────────────────────────────────────────────────

CITIES = {
    "Київ": (50.4501, 30.5234),
    "Харків": (49.9935, 36.2304),
    "Одеса": (46.4825, 30.7233),
    "Дніпро": (48.4647, 35.0462),
    "Кривий Ріг": (47.9101, 33.3934),
    "Львів": (49.8397, 24.0297),
    "Запоріжжя": (47.8388, 35.1396),
    "Миколаїв": (46.9750, 31.9946),
    "Вінниця": (49.2331, 28.4682),
    "Полтава": (49.5883, 34.5514),
    "Чернігів": (51.4982, 31.2893),
    "Житомир": (50.2547, 28.6587),
    "Суми": (50.9077, 34.7981),
    "Рівне": (50.6199, 26.2516),
    "Івано-Франківськ": (48.9226, 24.7111),
    "Тернопіль": (49.5535, 25.5948),
    "Луцьк": (50.7593, 25.3424),
    "Ужгород": (48.6208, 22.2879),
    "Херсон": (46.6354, 32.6169),
    "Чернівці": (48.2921, 25.9353),
}

DISTRICTS = {
    "Тернівський": (48.15, 33.55),
    "Покровський": (47.95, 33.42),
    "Саксаганський": (47.93, 33.38),
    "Довгинцівський": (47.89, 33.53),
    "Металургійний": (47.88, 33.38),
    "Інгулецький": (47.72, 33.28),
    "Центрально-Міський": (47.90, 33.35),
}

CITY_NAMES = list(CITIES.keys())
DEFAULT_CITY = "Кривий Ріг"
DB_PATH = "air_quality_cache.db"
ANEKDOTY_PATH = "anekdoty_uk.jsonl"


# ── DataCache ───────────────────────────────────────────────────────────────

class DataCache:
    """SQLite cache for air quality data with 30-day retention."""

    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS air_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    city TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    data_json TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_city_ts
                ON air_data(city, timestamp)
            """)

    def get(self, city, max_age_seconds=3600):
        """Return cached data if fresh, else None."""
        cutoff = time.time() - max_age_seconds
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT data_json, timestamp FROM air_data "
                "WHERE city=? AND timestamp>=? ORDER BY timestamp DESC LIMIT 1",
                (city, cutoff)
            ).fetchone()
        if row:
            return json.loads(row[0])
        return None

    def put(self, city, data):
        """Store data in cache."""
        ts = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO air_data (city, timestamp, data_json) VALUES (?, ?, ?)",
                (city, ts, json.dumps(data))
            )

    def export_history(self, city, days=30):
        """Return all cached data for a city as list of (timestamp, data) tuples."""
        cutoff = time.time() - days * 86400
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT timestamp, data_json FROM air_data "
                "WHERE city=? AND timestamp>=? ORDER BY timestamp ASC",
                (city, cutoff)
            ).fetchall()
        return [(row[0], json.loads(row[1])) for row in rows]

    def cleanup(self, days=30):
        """Remove records older than N days."""
        cutoff = time.time() - days * 86400
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM air_data WHERE timestamp < ?", (cutoff,))


# ── AirQualityAPI ────────────────────────────────────────────────────────────

class AirQualityAPI:
    """Unified client for OpenWeatherMap and WAQI APIs."""

    def __init__(self):
        self.owm_key = os.environ.get("OWM_API_KEY", "")
        self.waqi_key = os.environ.get("WAQI_API_KEY", "")

    def fetch_openweathermap(self, lat, lon):
        """Fetch current air pollution from OpenWeatherMap."""
        if not self.owm_key:
            return None
        url = "https://api.openweathermap.org/data/2.5/air_pollution"
        try:
            resp = requests.get(url, params={
                "lat": lat, "lon": lon, "appid": self.owm_key
            }, timeout=10)
            if resp.status_code != 200:
                return None
            data = resp.json()["list"][0]
            comp = data["components"]
            return {
                "aqi_owm": data["main"]["aqi"],
                "pm2_5": comp["pm2_5"],
                "pm10": comp["pm10"],
                "no2": comp["no2"],
                "so2": comp["so2"],
                "o3": comp["o3"],
                "co": comp["co"],
                "nh3": comp.get("nh3"),
            }
        except (requests.RequestException, KeyError, IndexError):
            return None

    def fetch_openweathermap_forecast(self, lat, lon):
        """Fetch 5-day air pollution forecast from OpenWeatherMap."""
        if not self.owm_key:
            return None
        url = "https://api.openweathermap.org/data/2.5/air_pollution/forecast"
        try:
            resp = requests.get(url, params={
                "lat": lat, "lon": lon, "appid": self.owm_key
            }, timeout=10)
            if resp.status_code != 200:
                return None
            forecast = []
            for item in resp.json()["list"]:
                forecast.append({
                    "dt": item["dt"],
                    "aqi": item["main"]["aqi"],
                    "pm2_5": item["components"]["pm2_5"],
                    "pm10": item["components"]["pm10"],
                })
            return forecast
        except (requests.RequestException, KeyError):
            return None

    def fetch_waqi(self, city_name):
        """Fetch current AQI from WAQI by city name."""
        if not self.waqi_key:
            return None
        url = f"https://api.waqi.info/feed/{city_name}/"
        try:
            resp = requests.get(url, params={"token": self.waqi_key}, timeout=10)
            if resp.status_code != 200:
                return None
            j = resp.json()
            if j.get("status") != "ok":
                return None
            iaqi = j["data"].get("iaqi", {})
            return {
                "aqi_waqi": j["data"].get("aqi"),
                "pm2_5_waqi": iaqi.get("pm25", {}).get("v"),
                "pm10_waqi": iaqi.get("pm10", {}).get("v"),
                "no2_waqi": iaqi.get("no2", {}).get("v"),
                "so2_waqi": iaqi.get("so2", {}).get("v"),
                "o3_waqi": iaqi.get("o3", {}).get("v"),
                "co_waqi": iaqi.get("co", {}).get("v"),
                "temp": iaqi.get("t", {}).get("v"),
                "humidity": iaqi.get("h", {}).get("v"),
            }
        except (requests.RequestException, KeyError):
            return None

    def merge_data(self, city_name):
        """Fetch all sources and merge into a single data dict."""
        lat, lon = CITIES.get(city_name, (47.9101, 33.3934))
        owm = self.fetch_openweathermap(lat, lon)
        waqi = self.fetch_waqi(city_name)

        merged = {
            "city": city_name,
            "lat": lat,
            "lon": lon,
            "timestamp": time.time(),
        }
        if owm:
            merged.update(owm)
        if waqi:
            merged.update(waqi)
        return merged


# ── ForecastEngine ───────────────────────────────────────────────────────────

class ForecastEngine:
    """ML forecasting using Facebook Prophet."""

    def train_prophet(self, history):
        """Train Prophet model on historical data.

        Args:
            history: list of (timestamp, data_dict) from DataCache.export_history()

        Returns:
            Fitted Prophet model or None if insufficient data.
        """
        from prophet import Prophet
        from datetime import datetime as dt

        rows = []
        for ts, data in history:
            pm = data.get("pm2_5") or data.get("pm2_5_waqi")
            if pm is not None:
                rows.append({"ds": dt.fromtimestamp(ts), "y": pm})

        if len(rows) < 48:  # need at least 2 days of hourly data
            return None

        df = pd.DataFrame(rows)
        model = Prophet(daily_seasonality=True, weekly_seasonality=True)
        model.fit(df)
        return model

    def predict_48h(self, model):
        """Generate 48-hour forecast from trained Prophet model.

        Returns:
            DataFrame with ds, yhat, yhat_lower, yhat_upper columns, or None.
        """
        if model is None:
            return None
        future = model.make_future_dataframe(periods=48, freq="h")
        forecast = model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(48)

    def compare_with_owm(self, forecast_df, owm_forecast):
        """Compare Prophet forecast with OWM forecast using MAE.

        Args:
            forecast_df: Prophet forecast DataFrame (48 rows)
            owm_forecast: OWM forecast list of dicts with pm2_5, dt keys

        Returns:
            dict with mae (float) and points (int)
        """
        if forecast_df is None or owm_forecast is None:
            return {"mae": None, "points": 0}

        owm_df = pd.DataFrame(owm_forecast)
        owm_df["ds"] = pd.to_datetime(owm_df["dt"], unit="s")

        merged = pd.merge(
            forecast_df, owm_df[["ds", "pm2_5"]], on="ds", how="inner"
        )
        if len(merged) == 0:
            return {"mae": None, "points": 0}

        mae = (merged["yhat"] - merged["pm2_5"]).abs().mean()
        return {"mae": round(mae, 2), "points": len(merged)}


# ── Joke parser ─────────────────────────────────────────────────────────────

def parse_anekdoty(filepath=ANEKDOTY_PATH):
    """Return a random Ukrainian joke from a JSONL file."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if not lines:
            return "Анекдотів не знайдено. Але повітря хороше!"
        joke = json.loads(random.choice(lines))
        return joke.get("text", "")
    except (FileNotFoundError, json.JSONDecodeError):
        return "Сьогодні без анекдоту — зате з чистим повітрям!"
