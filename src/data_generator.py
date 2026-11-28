"""
Simulated City-Wise IoT Sensor Data Generator.

Generates realistic, time-indexed simulated readings for Temperature (°C),
Humidity (%), and Simulated Air Quality (AQI) across multiple Indian cities
(Pune, Mumbai, Delhi, Bengaluru, Chennai) without requiring physical IoT
hardware. Intentionally injects a small number of missing values, abnormal
sensor glitches, and duplicate rows so the preprocessing pipeline can
demonstrate real-world data cleaning.
"""

from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_OUTPUT_PATH = Path("data") / "iot_sensor_data.csv"

# City-specific simulated environmental profiles (for educational modeling only)
CITY_PROFILES: dict[str, dict] = {
    "Pune": {
        "device_id": "SIM-PUNE-01",
        "temp_base": 26.5,
        "temp_diurnal": 5.8,
        "hum_base": 52.0,
        "aqi_base": 56.0,
        "aqi_episode_peak": 42.0,
    },
    "Mumbai": {
        "device_id": "SIM-MUMBAI-01",
        "temp_base": 29.2,
        "temp_diurnal": 3.2,
        "hum_base": 74.0,
        "aqi_base": 70.0,
        "aqi_episode_peak": 38.0,
    },
    "Delhi": {
        "device_id": "SIM-DELHI-01",
        "temp_base": 25.2,
        "temp_diurnal": 6.8,
        "hum_base": 46.0,
        "aqi_base": 115.0,
        "aqi_episode_peak": 65.0,
    },
    "Bengaluru": {
        "device_id": "SIM-BLR-01",
        "temp_base": 23.8,
        "temp_diurnal": 4.8,
        "hum_base": 60.0,
        "aqi_base": 46.0,
        "aqi_episode_peak": 28.0,
    },
    "Chennai": {
        "device_id": "SIM-CHN-01",
        "temp_base": 30.8,
        "temp_diurnal": 3.5,
        "hum_base": 72.0,
        "aqi_base": 62.0,
        "aqi_episode_peak": 32.0,
    },
}


def simulate_city_series(
    city: str,
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
    city_offset_idx: int = 0,
) -> pd.DataFrame:
    """Generate clean simulated time-series readings for one city."""
    profile = CITY_PROFILES[city]
    n = len(timestamps)
    hours = timestamps.hour + timestamps.minute / 60.0
    days_elapsed = np.arange(n) * (
        (timestamps[1] - timestamps[0]).total_seconds() / 86400.0
    )

    # Temperature (°C): diurnal cycle + slow multi-day weather drift + noise
    diurnal_temp = profile["temp_diurnal"] * np.sin(2 * np.pi * (hours - 8.5) / 24.0)
    weather_drift = 1.6 * np.sin(2 * np.pi * (days_elapsed + city_offset_idx) / 6.0)
    temp_noise = rng.normal(loc=0.0, scale=0.55, size=n)
    temperature = np.round(profile["temp_base"] + diurnal_temp + weather_drift + temp_noise, 2)

    # Humidity (%): inverse response to temperature + moisture drift + noise
    humidity_base = profile["hum_base"] - 1.8 * (temperature - profile["temp_base"])
    moisture_drift = 4.2 * np.cos(2 * np.pi * (days_elapsed + city_offset_idx * 0.7) / 4.5)
    humidity_noise = rng.normal(loc=0.0, scale=2.2, size=n)
    humidity = np.round(
        np.clip(humidity_base + moisture_drift + humidity_noise, 18.0, 96.0), 2
    )

    # Simulated Air Quality (AQI): morning/evening rush peaks + episodic spike
    morning_peak = 16.0 * np.exp(-0.5 * ((hours - 9.0) / 1.8) ** 2)
    evening_peak = 22.0 * np.exp(-0.5 * ((hours - 20.0) / 2.2) ** 2)
    episode_center = max(1.5, days_elapsed[-1] * 0.6)
    stagnant_episode = profile["aqi_episode_peak"] * np.exp(
        -0.5 * ((days_elapsed - episode_center) / 0.55) ** 2
    )
    temp_effect = 0.9 * (temperature - profile["temp_base"])
    aqi_noise = rng.normal(loc=0.0, scale=4.5, size=n)
    air_quality = np.round(
        np.clip(
            profile["aqi_base"]
            + morning_peak
            + evening_peak
            + stagnant_episode
            + temp_effect
            + aqi_noise,
            15.0,
            350.0,
        ),
        1,
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "city": city,
            "device_id": profile["device_id"],
            "location": f"Simulated {city} Urban Node",
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "air_quality_aqi": air_quality,
            "data_source": "SIMULATED",
        }
    )


def generate_iot_sensor_data(
    num_readings_per_city: int = 240,
    cities: list[str] | None = None,
    start_time: str = "2025-03-01 00:00:00",
    freq: str = "30min",
    seed: int = 42,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Generate simulated city-wise IoT sensor readings and save to CSV.

    With default settings (240 readings x 5 cities), produces 1,200 base
    readings (5 full days per city at 30-min intervals), exceeding the 500+
    reading requirement while supporting city-wise comparisons (e.g., Pune).
    """
    selected_cities = cities if cities else list(CITY_PROFILES.keys())
    total_base = num_readings_per_city * len(selected_cities)
    if total_base < 500:
        raise ValueError(
            f"Total readings ({total_base}) must be at least 500. "
            "Increase num_readings_per_city or select more cities."
        )

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start_time, periods=num_readings_per_city, freq=freq)

    city_frames = [
        simulate_city_series(city, timestamps, rng, city_offset_idx=idx)
        for idx, city in enumerate(selected_cities)
    ]
    df = pd.concat(city_frames, ignore_index=True)

    # --- Inject realistic data quality issues for preprocessing demonstration ---
    n_total = len(df)
    missing_indices = {
        "temperature_c": rng.choice(n_total, size=6, replace=False),
        "humidity_pct": rng.choice(n_total, size=6, replace=False),
        "air_quality_aqi": rng.choice(n_total, size=6, replace=False),
    }
    for col, idxs in missing_indices.items():
        df.loc[idxs, col] = np.nan

    used_idxs = set(np.concatenate(list(missing_indices.values())))
    available_idxs = [i for i in range(10, n_total - 10) if i not in used_idxs]
    glitch_idxs = rng.choice(available_idxs, size=6, replace=False)

    df.loc[glitch_idxs[0], "temperature_c"] = -45.5
    df.loc[glitch_idxs[1], "temperature_c"] = 118.4
    df.loc[glitch_idxs[2], "humidity_pct"] = -12.0
    df.loc[glitch_idxs[3], "humidity_pct"] = 148.5
    df.loc[glitch_idxs[4], "air_quality_aqi"] = -18.0
    df.loc[glitch_idxs[5], "air_quality_aqi"] = 780.0

    dup_source_idxs = rng.choice(range(20, n_total - 20), size=5, replace=False)
    duplicate_rows = df.iloc[dup_source_idxs].copy()
    df_raw = pd.concat([df, duplicate_rows], ignore_index=True)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(output_file, index=False)

    print("=" * 65)
    print("STEP 1: SIMULATED CITY-WISE IoT SENSOR DATA GENERATION")
    print("=" * 65)
    print("Note: All readings are SIMULATED (no physical IoT hardware used).")
    print(f"Cities simulated        : {', '.join(selected_cities)}")
    print(f"Readings per city       : {num_readings_per_city}")
    print(f"Total base readings     : {total_base}")
    print(f"Duplicate rows injected : {len(duplicate_rows)}")
    print(
        f"Missing cells injected  : "
        f"{int(df_raw[['temperature_c', 'humidity_pct', 'air_quality_aqi']].isna().sum().sum())}"
    )
    print(f"Abnormal glitches added : {len(glitch_idxs)}")
    print(f"Total raw rows saved    : {len(df_raw)}")
    print(f"Raw CSV saved to        : {output_file.resolve()}")
    print()

    return df_raw


if __name__ == "__main__":
    generate_iot_sensor_data()
