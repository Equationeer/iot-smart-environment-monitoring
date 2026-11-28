"""
Exploratory Data Analysis (EDA) Module.

Computes overall and city-wise summary statistics, correlation matrices,
and analytical observations from the cleaned simulated IoT sensor dataset.
"""

from pathlib import Path
import pandas as pd


DEFAULT_CLEAN_PATH = Path("data") / "cleaned_sensor_data.csv"

SENSOR_INFO = {
    "temperature_c": {"name": "Temperature", "unit": "°C"},
    "humidity_pct": {"name": "Humidity", "unit": "%"},
    "air_quality_aqi": {"name": "Simulated Air Quality", "unit": "AQI"},
}


def load_cleaned_data(clean_path: str | Path = DEFAULT_CLEAN_PATH) -> pd.DataFrame:
    """Load the cleaned sensor dataset and parse timestamps as datetime."""
    df = pd.read_csv(clean_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def compute_city_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, min, max, and std per city across all three sensors."""
    if "city" not in df.columns:
        return pd.DataFrame()

    summary = (
        df.groupby("city", as_index=False)
        .agg(
            readings=("timestamp", "count"),
            avg_temp_c=("temperature_c", "mean"),
            min_temp_c=("temperature_c", "min"),
            max_temp_c=("temperature_c", "max"),
            avg_humidity_pct=("humidity_pct", "mean"),
            avg_aqi=("air_quality_aqi", "mean"),
            max_aqi=("air_quality_aqi", "max"),
        )
        .round(2)
        .sort_values("avg_aqi", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def compute_sensor_statistics(df: pd.DataFrame) -> dict:
    """Compute overall descriptive statistics and correlations for all sensors."""
    stats: dict[str, dict] = {}
    for col, meta in SENSOR_INFO.items():
        series = df[col]
        max_idx = series.idxmax()
        min_idx = series.idxmin()
        min_city = f"{df.loc[min_idx, 'city']} at " if "city" in df.columns else ""
        max_city = f"{df.loc[max_idx, 'city']} at " if "city" in df.columns else ""
        stats[col] = {
            "label": meta["name"],
            "unit": meta["unit"],
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "std": round(float(series.std()), 2),
            "min": round(float(series.min()), 2),
            "min_time": f"{min_city}{df.loc[min_idx, 'timestamp']}",
            "max": round(float(series.max()), 2),
            "max_time": f"{max_city}{df.loc[max_idx, 'timestamp']}",
        }

    sensor_cols = list(SENSOR_INFO.keys())
    corr_matrix = df[sensor_cols].corr().round(3)

    return {
        "total_readings": int(len(df)),
        "start_time": str(df["timestamp"].min()),
        "end_time": str(df["timestamp"].max()),
        "sensors": stats,
        "correlation_matrix": corr_matrix,
        "city_summary": compute_city_summary(df),
    }


def generate_observations(df: pd.DataFrame, eda_results: dict) -> list[str]:
    """Derive human-readable analytical insights directly from the dataset."""
    df_temp = df.copy()
    if "hour" not in df_temp.columns:
        df_temp["hour"] = df_temp["timestamp"].dt.hour

    hourly_means = df_temp.groupby("hour")[list(SENSOR_INFO.keys())].mean()
    warmest_hour = int(hourly_means["temperature_c"].idxmax())
    coolest_hour = int(hourly_means["temperature_c"].idxmin())
    humid_hour = int(hourly_means["humidity_pct"].idxmax())
    driest_hour = int(hourly_means["humidity_pct"].idxmin())

    elevated_threshold = 100.0
    elevated_readings = df_temp[df_temp["air_quality_aqi"] > elevated_threshold]

    corr = eda_results["correlation_matrix"]
    temp_hum_corr = float(corr.loc["temperature_c", "humidity_pct"])
    temp_aqi_corr = float(corr.loc["temperature_c", "air_quality_aqi"])
    hum_aqi_corr = float(corr.loc["humidity_pct", "air_quality_aqi"])

    sensors = eda_results["sensors"]
    observations = [
        (
            f"Temperature Pattern: Average simulated temperature is "
            f"{sensors['temperature_c']['mean']} °C (range {sensors['temperature_c']['min']} °C "
            f"to {sensors['temperature_c']['max']} °C). Hourly averages peak around {warmest_hour:02d}:00 "
            f"({hourly_means.loc[warmest_hour, 'temperature_c']:.2f} °C) and are coolest around "
            f"{coolest_hour:02d}:00 ({hourly_means.loc[coolest_hour, 'temperature_c']:.2f} °C)."
        ),
        (
            f"Humidity Variations: Average simulated humidity is "
            f"{sensors['humidity_pct']['mean']}% (std {sensors['humidity_pct']['std']}%). "
            f"Humidity peaks around {humid_hour:02d}:00 ({hourly_means.loc[humid_hour, 'humidity_pct']:.2f}%) "
            f"and dips in the warmer afternoon around {driest_hour:02d}:00 "
            f"({hourly_means.loc[driest_hour, 'humidity_pct']:.2f}%)."
        ),
        (
            f"Simulated Air Quality Episodes: Overall mean simulated AQI is "
            f"{sensors['air_quality_aqi']['mean']} (median {sensors['air_quality_aqi']['median']}). "
            f"There are {len(elevated_readings)} readings above {elevated_threshold:.0f} simulated AQI "
            f"(peak {sensors['air_quality_aqi']['max']} in {sensors['air_quality_aqi']['max_time']})."
        ),
        (
            f"Sensor Correlations: Temperature and Humidity show an inverse correlation "
            f"(r = {temp_hum_corr:.3f}). Temperature vs. Simulated AQI is r = {temp_aqi_corr:.3f}, "
            f"and Humidity vs. Simulated AQI is r = {hum_aqi_corr:.3f}."
        ),
    ]

    city_summary = eda_results.get("city_summary")
    if city_summary is not None and not city_summary.empty and len(city_summary) > 1:
        top_aqi_row = city_summary.iloc[0]
        low_aqi_row = city_summary.iloc[-1]
        pune_row = city_summary[city_summary["city"] == "Pune"]
        pune_note = ""
        if not pune_row.empty:
            p = pune_row.iloc[0]
            pune_note = (
                f" Pune averages {p['avg_temp_c']} °C, {p['avg_humidity_pct']}% humidity, "
                f"and {p['avg_aqi']} simulated AQI."
            )
        observations.append(
            f"City-Wise Comparison (Simulated): {top_aqi_row['city']} has the highest average "
            f"simulated AQI ({top_aqi_row['avg_aqi']}), whereas {low_aqi_row['city']} has the lowest "
            f"({low_aqi_row['avg_aqi']}).{pune_note}"
        )

    observations.append(
        "Simulation Disclaimer: All city-wise measurements are programmatically simulated "
        "(data_source='SIMULATED') for educational analysis. They do not represent physical "
        "sensors or real-world air safety conditions."
    )
    return observations


def run_eda(
    df: pd.DataFrame | None = None,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
) -> tuple[dict, list[str]]:
    """Run full EDA on the cleaned dataset and print formatted results."""
    if df is None:
        df = load_cleaned_data(clean_path)

    eda_results = compute_sensor_statistics(df)
    observations = generate_observations(df, eda_results)

    print("=" * 65)
    print("STEP 3: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 65)
    print(f"Total clean readings : {eda_results['total_readings']}")
    print(f"Time span            : {eda_results['start_time']} to {eda_results['end_time']}")
    print()

    for s in eda_results["sensors"].values():
        print(f"--- {s['label']} ({s['unit']}) ---")
        print(f"  Mean (Average)    : {s['mean']} {s['unit']}")
        print(f"  Median            : {s['median']} {s['unit']}")
        print(f"  Standard Deviation: {s['std']} {s['unit']}")
        print(f"  Minimum           : {s['min']} {s['unit']} ({s['min_time']})")
        print(f"  Maximum           : {s['max']} {s['unit']} ({s['max_time']})")
        print()

    city_summary = eda_results["city_summary"]
    if not city_summary.empty:
        print("--- City-Wise Summary (Simulated) ---")
        print(city_summary.to_string(index=False))
        print()

    print("--- Correlation Matrix ---")
    print(eda_results["correlation_matrix"].to_string())
    print()

    print("--- Key Analytical Observations ---")
    for idx, obs in enumerate(observations, start=1):
        print(f"{idx}. {obs}")
    print()

    return eda_results, observations


if __name__ == "__main__":
    run_eda()
