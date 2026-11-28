"""
Data Preprocessing Module for Simulated City-Wise IoT Sensor Data.

Reads `data/iot_sensor_data.csv`, removes duplicates, parses timestamps,
detects abnormal sensor glitches, performs per-city missing-value imputation,
and exports the cleaned dataset to `data/cleaned_sensor_data.csv`.
"""

from pathlib import Path
import pandas as pd


DEFAULT_RAW_PATH = Path("data") / "iot_sensor_data.csv"
DEFAULT_CLEAN_PATH = Path("data") / "cleaned_sensor_data.csv"

SENSOR_BOUNDS = {
    "temperature_c": (-10.0, 60.0),
    "humidity_pct": (0.0, 100.0),
    "air_quality_aqi": (0.0, 500.0),
}

SENSOR_LABELS = {
    "temperature_c": "Temperature (°C)",
    "humidity_pct": "Humidity (%)",
    "air_quality_aqi": "Simulated Air Quality (AQI)",
}


def _categorize_time_of_day(hour: int) -> str:
    """Map an hour (0-23) to a readable part-of-day label."""
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


def preprocess_sensor_data(
    raw_path: str | Path = DEFAULT_RAW_PATH,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Load raw sensor CSV, clean anomalies/missing values per city, and save CSV."""
    raw_file = Path(raw_path)
    if not raw_file.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{raw_file}'. Run data_generator.py first."
        )

    df_raw = pd.read_csv(raw_file)
    df = df_raw.copy()

    if "city" not in df.columns:
        df["city"] = "Default Node"

    sensor_cols = list(SENSOR_BOUNDS.keys())
    missing_before = df[sensor_cols].isna().sum().to_dict()
    total_missing_before = int(sum(missing_before.values()))

    # Remove exact duplicate rows
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Parse timestamps and sort chronologically within each city
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_timestamps = int(df["timestamp"].isna().sum())
    if invalid_timestamps > 0:
        df = df.dropna(subset=["timestamp"]).reset_index(drop=True)
    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)

    # Detect abnormal readings outside valid physical bounds
    abnormal_records: list[dict] = []
    for col, (low, high) in SENSOR_BOUNDS.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = df[col].notna() & ((df[col] < low) | (df[col] > high))
        for idx in df.index[invalid_mask]:
            abnormal_records.append(
                {
                    "city": str(df.loc[idx, "city"]),
                    "timestamp": str(df.loc[idx, "timestamp"]),
                    "sensor": SENSOR_LABELS[col],
                    "column": col,
                    "faulty_value": float(df.loc[idx, col]),
                    "valid_range": f"[{low}, {high}]",
                }
            )
        df.loc[invalid_mask, col] = pd.NA

    # Interpolate missing values independently per city so cities never bleed into each other
    for col in sensor_cols:
        df[col] = df[col].astype(float)
        df[col] = df.groupby("city")[col].transform(
            lambda s: s.interpolate(method="linear").bfill().ffill()
        )
        decimals = 1 if col == "air_quality_aqi" else 2
        df[col] = df[col].round(decimals)

    missing_after = int(df[sensor_cols].isna().sum().sum())

    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.date.astype(str)
    df["time_of_day"] = df["hour"].apply(_categorize_time_of_day)

    clean_file = Path(clean_path)
    clean_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_file, index=False)

    summary = {
        "raw_rows": int(len(df_raw)),
        "clean_rows": int(len(df)),
        "cities": sorted(df["city"].unique().tolist()),
        "duplicates_removed": duplicate_count,
        "invalid_timestamps_removed": invalid_timestamps,
        "missing_before_by_col": {k: int(v) for k, v in missing_before.items()},
        "total_missing_before": total_missing_before,
        "abnormal_readings_fixed": len(abnormal_records),
        "abnormal_details": abnormal_records,
        "missing_after": missing_after,
    }

    print("=" * 65)
    print("STEP 2: DATA PREPROCESSING & CLEANING SUMMARY")
    print("=" * 65)
    print(f"Raw dataset rows          : {summary['raw_rows']}")
    print(f"Cities in dataset         : {', '.join(summary['cities'])}")
    print(f"Duplicate rows removed    : {summary['duplicates_removed']}")
    print(
        f"Missing sensor cells found: {summary['total_missing_before']} "
        f"{summary['missing_before_by_col']}"
    )
    print(f"Abnormal readings detected: {summary['abnormal_readings_fixed']}")
    for item in abnormal_records:
        print(
            f"  - [{item['city']}] {item['timestamp']} | {item['sensor']}: "
            f"{item['faulty_value']} (valid {item['valid_range']})"
        )
    print(f"Missing cells after clean : {summary['missing_after']}")
    print(f"Final clean rows saved    : {summary['clean_rows']}")
    print(f"Cleaned CSV saved to      : {clean_file.resolve()}")
    print()

    return df, summary


if __name__ == "__main__":
    preprocess_sensor_data()
