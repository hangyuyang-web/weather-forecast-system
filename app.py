import os
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from flask import Flask, render_template, jsonify, request, session
import pandas as pd
import numpy as np
import json
import joblib
import requests
from datetime import date, timedelta
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Reshape

app = Flask(__name__)
app.secret_key = "agri_weather_2024"

MODEL_DIR = "models"
DATA_DIR = "data"

FEATURES = ["temperature_avg", "temperature_max", "temperature_min", "humidity", "wind_speed", "precipitation_total"]
TARGET_NAMES = ["temperature_avg", "temperature_max", "temperature_min", "precipitation_total"]
TARGET_INDICES = [FEATURES.index(t) for t in TARGET_NAMES]

WINDOW = 30
FORECAST = 7
NUM_TARGETS = len(TARGET_NAMES)

lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(WINDOW, len(FEATURES))),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(FORECAST * NUM_TARGETS),
    Reshape((FORECAST, NUM_TARGETS))
])
lstm_model.load_weights(f"{MODEL_DIR}/lstm_weights_v3.weights.h5")
_dummy_input = np.zeros((1, WINDOW, len(FEATURES)), dtype=np.float32)
lstm_model.predict(_dummy_input, verbose=0)
print("Model warmed up successfully")

scaler = joblib.load(f"{MODEL_DIR}/scaler_v3.pkl")
rf_model = joblib.load(f"{MODEL_DIR}/rf_model_v3.pkl")

with open(f"{DATA_DIR}/metrics_v3.json", "r") as f:
    metrics = json.load(f)

weather_data = pd.read_csv(f"{DATA_DIR}/weather_data_v3.csv", parse_dates=["date"])
comparison_data = pd.read_csv(f"{DATA_DIR}/comparison_v3.csv", parse_dates=["date"])

MIN_DATE = weather_data["date"].min() + pd.Timedelta(days=WINDOW)
MAX_DATE = weather_data["date"].max()

print("All models and data loaded successfully")

# ── live data config (Open-Meteo Archive API — free, no key, real observed daily data) ──

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Representative stations spanning Peninsular + East Malaysia, echoing the
# multi-station spatial-averaging approach used to build the training dataset.
LIVE_STATIONS = [
    {"name": "Kuala Lumpur", "lat": 3.1390, "lon": 101.6869},
    {"name": "Penang",       "lat": 5.4141, "lon": 100.3288},
    {"name": "Johor Bahru",  "lat": 1.4927, "lon": 103.7414},
    {"name": "Kuantan",      "lat": 3.8077, "lon": 103.3260},
    {"name": "Kota Kinabalu","lat": 5.9804, "lon": 116.0735},
    {"name": "Kuching",      "lat": 1.5535, "lon": 110.3593},
]

OPEN_METEO_DAILY_VARS = [
    "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
    "relative_humidity_2m_mean", "wind_speed_10m_max", "precipitation_sum"
]


def _fetch_station_daily(lat, lon, start_date, end_date):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(OPEN_METEO_DAILY_VARS),
        "timezone": "Asia/Kuala_Lumpur",
        "wind_speed_unit": "kmh",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=15)
    resp.raise_for_status()
    daily = resp.json()["daily"]
    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "temperature_avg": daily["temperature_2m_mean"],
        "temperature_max": daily["temperature_2m_max"],
        "temperature_min": daily["temperature_2m_min"],
        "humidity": daily["relative_humidity_2m_mean"],
        "wind_speed": daily["wind_speed_10m_max"],
        "precipitation_total": daily["precipitation_sum"],
    })
    return df


def fetch_live_weather_window(days=WINDOW, buffer_days=10):
    """Pull real observed daily weather (not forecast) for the last `days`
    complete days from Open-Meteo, averaged across LIVE_STATIONS to mirror
    the spatial-averaging done for the training dataset."""
    end_date = date.today() - timedelta(days=2)  # avoid the most recent 1-2 days, often incomplete
    start_date = end_date - timedelta(days=days + buffer_days)

    station_frames = []
    for station in LIVE_STATIONS:
        df = _fetch_station_daily(
            station["lat"], station["lon"],
            start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
        )
        station_frames.append(df)

    combined = pd.concat(station_frames, ignore_index=True)
    averaged = combined.groupby("date", as_index=False)[FEATURES].mean()
    averaged = averaged.sort_values("date").dropna(subset=FEATURES)
    return averaged.tail(days).reset_index(drop=True)


CROP_THRESHOLDS = {
    "rice": {
        "label": "Rice / Paddy",
        "heat_max_threshold": 34,
        "cold_min_threshold": 19,
        "rain_threshold": 50,
        "heat_advisory": "ALERT: Heat Stress Risk. Daily max temperature above 34°C may cause spikelet sterility and significant yield loss during flowering stage.",
        "cold_advisory": "WARNING: Cold Stress Risk. Night temperature below 19°C may induce grain sterility.",
        "rain_advisory": "ALERT: Heavy Rain Expected. Delay Fertilization to Avoid Nutrient Runoff."
    },
    "vegetables": {
        "label": "Vegetables (e.g. Tomato, Leafy Greens)",
        "heat_max_threshold": 33,
        "cold_min_threshold": 12,
        "rain_threshold": 40,
        "heat_advisory": "ALERT: Heat Stress Risk. Daily max temperature above 33°C may reduce fruit set and quality. Ensure irrigation and consider shading.",
        "cold_advisory": "WARNING: Chilling Injury Risk. Night temperature below 12°C may cause leaf damage and reduced fruiting.",
        "rain_advisory": "ALERT: Heavy Rain Expected. Check Drainage to Prevent Waterlogging."
    },
    "legumes": {
        "label": "Legumes (e.g. Mungbean, Soybean)",
        "heat_max_threshold": 36,
        "cold_min_threshold": 15,
        "rain_threshold": 60,
        "heat_advisory": "WARNING: Extreme Heat Risk. Temperature above 36°C exceeds tolerance limit for most legumes. Monitor crop and ensure water availability.",
        "cold_advisory": "WARNING: Cold Stress Risk. Temperature below 15°C may inhibit growth and germination.",
        "rain_advisory": "ALERT: Heavy Rain Expected. Delay Fertilization."
    }
}


# ── page routes ───────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    date_param = request.args.get("date", MAX_DATE.strftime("%Y-%m-%d"))
    return render_template(
        "dashboard.html",
        min_date=MIN_DATE.strftime("%Y-%m-%d"),
        max_date=MAX_DATE.strftime("%Y-%m-%d"),
        initial_date=date_param
    )


@app.route("/alerts")
def alerts():
    return render_template("alerts.html", crops=CROP_THRESHOLDS)


@app.route("/history")
def history():
    return render_template("history.html")


# ── core helpers ──────────────────────────────────────────────────────────────

def inverse_transform_target(scaled_vals, target_col_idx):
    flat_vals = np.array(scaled_vals).flatten()
    dummy = np.zeros((len(flat_vals), len(FEATURES)))
    dummy[:, target_col_idx] = flat_vals
    return scaler.inverse_transform(dummy)[:, target_col_idx]


def run_forecast(selected_date_str):
    selected_date = pd.to_datetime(selected_date_str)
    history_window = weather_data[weather_data["date"] < selected_date].tail(WINDOW)
    if len(history_window) < WINDOW:
        return None
    last_window = history_window[FEATURES].values
    scaled_input = scaler.transform(last_window)
    X_input = np.expand_dims(scaled_input, axis=0)
    pred_scaled = lstm_model.predict(X_input, verbose=0)[0]
    output = {}
    for i, target_name in enumerate(TARGET_NAMES):
        target_col_idx = TARGET_INDICES[i]
        pred_real = inverse_transform_target(pred_scaled[:, i], target_col_idx)
        if target_name == "precipitation_total":
            pred_real = np.clip(pred_real, 0, None)
        output[target_name] = [round(float(v), 2) for v in pred_real]
    forecast_dates = [(selected_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(FORECAST)]
    output["dates"] = forecast_dates
    return output


def build_alerts_from_result(result, crop):
    crop_config = CROP_THRESHOLDS.get(crop, CROP_THRESHOLDS["rice"])
    HEAT_MAX = crop_config["heat_max_threshold"]
    COLD_MIN = crop_config["cold_min_threshold"]
    RAIN_THRESHOLD = crop_config["rain_threshold"]
    alerts_list = []
    for i in range(FORECAST):
        t_max = result["temperature_max"][i]
        t_min = result["temperature_min"][i]
        precip = result["precipitation_total"][i]
        heat_abnormal = t_max > HEAT_MAX
        cold_abnormal = t_min < COLD_MIN
        precip_abnormal = precip > RAIN_THRESHOLD
        if precip_abnormal:
            status = "alert"
            advisory = crop_config["rain_advisory"]
        elif heat_abnormal:
            status = "alert"
            advisory = crop_config["heat_advisory"]
        elif cold_abnormal:
            status = "warning"
            advisory = crop_config["cold_advisory"]
        else:
            status = "normal"
            advisory = "STATUS: Optimal Conditions."
        alerts_list.append({
            "date": result["dates"][i],
            "temperature_max": t_max,
            "temperature_min": t_min,
            "temperature_max_abnormal": heat_abnormal,
            "temperature_min_abnormal": cold_abnormal,
            "precipitation": precip,
            "precipitation_abnormal": precip_abnormal,
            "status": status,
            "advisory": advisory
        })
    return alerts_list, crop_config, HEAT_MAX, COLD_MIN, RAIN_THRESHOLD


# ── API routes ────────────────────────────────────────────────────────────────

@app.route("/api/forecast")
def api_forecast():
    selected_date_str = request.args.get("date", MAX_DATE.strftime("%Y-%m-%d"))
    session.pop("uploaded_forecast", None)
    result = run_forecast(selected_date_str)
    if result is None:
        return jsonify({"error": "Not enough historical data before this date"}), 400
    return jsonify({
        "selected_date": selected_date_str,
        "dates": result["dates"],
        "temperature": result["temperature_avg"],
        "temperature_max": result["temperature_max"],
        "temperature_min": result["temperature_min"],
        "precipitation": result["precipitation_total"],
        "min_date": MIN_DATE.strftime("%Y-%m-%d"),
        "max_date": MAX_DATE.strftime("%Y-%m-%d"),
        "source": "simulator"
    })


@app.route("/api/alerts")
def api_alerts():
    crop = request.args.get("crop", "rice")
    if "uploaded_forecast" in session:
        result = session["uploaded_forecast"]
        alerts_list, crop_config, HEAT_MAX, COLD_MIN, RAIN_THRESHOLD = build_alerts_from_result(result, crop)
        return jsonify({
            "alerts": alerts_list,
            "thresholds": {"rain": RAIN_THRESHOLD, "heat_max": HEAT_MAX, "cold_min": COLD_MIN},
            "crop": crop,
            "crop_label": crop_config["label"],
            "source": result.get("source", "upload"),
            "input_date_range": result.get("input_date_range", "")
        })
    selected_date_str = request.args.get("date", MAX_DATE.strftime("%Y-%m-%d"))
    result = run_forecast(selected_date_str)
    if result is None:
        return jsonify({"error": "Not enough historical data before this date"}), 400
    alerts_list, crop_config, HEAT_MAX, COLD_MIN, RAIN_THRESHOLD = build_alerts_from_result(result, crop)
    return jsonify({
        "alerts": alerts_list,
        "thresholds": {"rain": RAIN_THRESHOLD, "heat_max": HEAT_MAX, "cold_min": COLD_MIN},
        "crop": crop,
        "crop_label": crop_config["label"],
        "source": "simulator"
    })


@app.route("/api/upload_forecast", methods=["POST"])
def upload_forecast():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if not file.filename.endswith('.csv'):
        return jsonify({"error": "Please upload a CSV file"}), 400
    try:
        df = pd.read_csv(file)

        # Auto-detect Visual Crossing format and remap columns
        if 'tempmax' in df.columns:
            keep = ['datetime', 'temp', 'tempmax', 'tempmin', 'humidity', 'windspeed', 'precip']
            df = df[[c for c in keep if c in df.columns]]
            df = df.rename(columns={
                'datetime':  'date',
                'temp':      'temperature_avg',
                'tempmax':   'temperature_max',
                'tempmin':   'temperature_min',
                'humidity':  'humidity',
                'windspeed': 'wind_speed',
                'precip':    'precipitation_total',
            })
            # Convert Fahrenheit to Celsius only if values are clearly in Fahrenheit
            for col in ['temperature_avg', 'temperature_max', 'temperature_min']:
                if col in df.columns and df[col].mean() > 50:
                    df[col] = ((df[col] - 32) * 5 / 9).round(2)
            # Convert inches to mm
            if 'precipitation_total' in df.columns:
                df['precipitation_total'] = (df['precipitation_total'] * 25.4).round(2)
            # Convert mph to km/h
            if 'wind_speed' in df.columns:
                df['wind_speed'] = (df['wind_speed'] * 1.60934).round(2)

        # Parse and sort by date
        df['date'] = pd.to_datetime(df['date'])
        df = df.dropna(subset=['date'])
        df = df.sort_values('date').reset_index(drop=True)

        # Check all required columns exist
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            return jsonify({"error": f"Missing columns after conversion: {missing}"}), 400
        if len(df) < WINDOW:
            return jsonify({"error": f"Need at least {WINDOW} days of data (found {len(df)} rows)"}), 400

        # Use the most recent 30 days
        last_window = df[FEATURES].tail(WINDOW).values
        scaled_input = scaler.transform(last_window)
        X_input = np.expand_dims(scaled_input, axis=0)
        pred_scaled = lstm_model.predict(X_input, verbose=0)[0]

        output = {}
        for i, target_name in enumerate(TARGET_NAMES):
            target_col_idx = TARGET_INDICES[i]
            pred_real = inverse_transform_target(pred_scaled[:, i], target_col_idx)
            if target_name == "precipitation_total":
                pred_real = np.clip(pred_real, 0, None)
            output[target_name] = [round(float(v), 2) for v in pred_real]

        last_date = df['date'].max()
        forecast_dates = [(last_date + pd.Timedelta(days=i+1)).strftime("%Y-%m-%d") for i in range(FORECAST)]
        output["dates"] = forecast_dates
        input_date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"
        output["input_date_range"] = input_date_range

        # Store result in session so Alerts page can read it
        session["uploaded_forecast"] = output

        return jsonify({
            "dates": forecast_dates,
            "temperature": output["temperature_avg"],
            "temperature_max": output["temperature_max"],
            "temperature_min": output["temperature_min"],
            "precipitation": output["precipitation_total"],
            "input_date_range": input_date_range,
            "rows_used": WINDOW,
            "source": "upload"
        })
    except Exception as e:
        return jsonify({"error": f"Failed to process file: {str(e)}"}), 500


@app.route("/api/auto_forecast", methods=["POST"])
def auto_forecast():
    try:
        df = fetch_live_weather_window(days=WINDOW)
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Could not reach live weather data source: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"Failed to process live weather data: {str(e)}"}), 502

    if len(df) < WINDOW:
        return jsonify({
            "error": f"Live data source only returned {len(df)} valid days of data (need {WINDOW})"
        }), 502

    try:
        last_window = df[FEATURES].values
        scaled_input = scaler.transform(last_window)
        X_input = np.expand_dims(scaled_input, axis=0)
        pred_scaled = lstm_model.predict(X_input, verbose=0)[0]

        output = {}
        for i, target_name in enumerate(TARGET_NAMES):
            target_col_idx = TARGET_INDICES[i]
            pred_real = inverse_transform_target(pred_scaled[:, i], target_col_idx)
            if target_name == "precipitation_total":
                pred_real = np.clip(pred_real, 0, None)
            output[target_name] = [round(float(v), 2) for v in pred_real]

        last_date = df["date"].max()
        forecast_dates = [(last_date + pd.Timedelta(days=i + 1)).strftime("%Y-%m-%d") for i in range(FORECAST)]
        output["dates"] = forecast_dates
        input_date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"
        output["input_date_range"] = input_date_range
        output["source"] = "live"

        # Reuse the same session slot as CSV upload so /api/alerts and
        # /api/forecast_source pick this up automatically.
        session["uploaded_forecast"] = output

        return jsonify({
            "dates": forecast_dates,
            "temperature": output["temperature_avg"],
            "temperature_max": output["temperature_max"],
            "temperature_min": output["temperature_min"],
            "precipitation": output["precipitation_total"],
            "input_date_range": input_date_range,
            "rows_used": WINDOW,
            "stations_used": [s["name"] for s in LIVE_STATIONS],
            "source": "live"
        })
    except Exception as e:
        return jsonify({"error": f"Failed to run forecast on live data: {str(e)}"}), 500


@app.route("/api/clear_upload", methods=["POST"])
def clear_upload():
    session.pop("uploaded_forecast", None)
    return jsonify({"status": "cleared"})


@app.route("/api/forecast_source")
def forecast_source():
    if "uploaded_forecast" in session:
        data = session["uploaded_forecast"]
        return jsonify({
            "source": data.get("source", "upload"),
            "input_date_range": data.get("input_date_range", ""),
            "dates": data["dates"]
        })
    return jsonify({"source": "simulator"})


@app.route("/api/metrics")
def api_metrics():
    return jsonify(metrics)


@app.route("/api/history")
def api_history():
    recent = weather_data.tail(90)
    return jsonify({
        "dates": recent["date"].dt.strftime("%Y-%m-%d").tolist(),
        "temperature": recent["temperature_avg"].tolist(),
        "temperature_max": recent["temperature_max"].tolist(),
        "temperature_min": recent["temperature_min"].tolist(),
        "humidity": recent["humidity"].tolist(),
        "wind_speed": recent["wind_speed"].tolist(),
        "precipitation_total": recent["precipitation_total"].tolist()
    })


@app.route("/api/comparison")
def api_comparison():
    return jsonify({
        "dates": comparison_data["date"].dt.strftime("%Y-%m-%d").tolist(),
        "actual_temp": comparison_data["actual_temperature_avg"].tolist(),
        "predicted_temp": comparison_data["predicted_temperature_avg"].tolist(),
        "actual_temp_max": comparison_data["actual_temperature_max"].tolist(),
        "predicted_temp_max": comparison_data["predicted_temperature_max"].tolist(),
        "actual_temp_min": comparison_data["actual_temperature_min"].tolist(),
        "predicted_temp_min": comparison_data["predicted_temperature_min"].tolist(),
        "actual_precip": comparison_data["actual_precipitation_total"].tolist(),
        "predicted_precip": comparison_data["predicted_precipitation_total"].tolist()
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)