"""
Interactive City-Wise Streamlit Dashboard for the IoT Smart Environment Monitoring System.

Supports single-city monitoring (e.g., Pune) as well as multi-city comparisons
(Pune, Mumbai, Delhi, Bengaluru, Chennai) using simulated IoT sensor readings
(`data_source = "SIMULATED"`, no physical hardware required).

Run with:
    streamlit run dashboard.py
"""

from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_analysis import (
    compute_city_summary,
    compute_sensor_statistics,
    generate_observations,
)
from src.data_generator import CITY_PROFILES, generate_iot_sensor_data
from src.data_preprocessing import preprocess_sensor_data


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "iot_sensor_data.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_sensor_data.csv"


st.set_page_config(
    page_title="City-Wise IoT Environment Monitor",
    page_icon="🌆",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _categorize_time_of_day(hour: int) -> str:
    """Map hour (0-23) to time-of-day label."""
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


@st.cache_data
def load_base_datasets() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Ensure multi-city simulated CSVs exist, then load raw and cleaned datasets."""
    needs_regen = not RAW_DATA_PATH.exists()
    if not needs_regen:
        existing_cols = pd.read_csv(RAW_DATA_PATH, nrows=1).columns
        if "city" not in existing_cols:
            needs_regen = True

    if needs_regen:
        generate_iot_sensor_data(num_readings_per_city=240, output_path=RAW_DATA_PATH)

    df_clean, summary = preprocess_sensor_data(
        raw_path=RAW_DATA_PATH,
        clean_path=CLEAN_DATA_PATH,
    )
    df_raw = pd.read_csv(RAW_DATA_PATH)
    return df_raw, df_clean, summary


def _generate_next_city_reading(city: str, last_ts: pd.Timestamp) -> dict:
    """Create one realistic next 30-minute simulated reading for a given city."""
    profile = CITY_PROFILES.get(city, CITY_PROFILES["Pune"])
    next_ts = pd.to_datetime(last_ts) + pd.Timedelta(minutes=30)
    hour_val = next_ts.hour + next_ts.minute / 60.0
    rng = np.random.default_rng()

    temp = round(
        float(
            profile["temp_base"]
            + profile["temp_diurnal"] * np.sin(2 * np.pi * (hour_val - 8.5) / 24.0)
            + rng.normal(0, 0.5)
        ),
        2,
    )
    humidity = round(
        float(
            np.clip(
                profile["hum_base"] - 1.8 * (temp - profile["temp_base"]) + rng.normal(0, 2.0),
                18.0,
                96.0,
            )
        ),
        2,
    )
    morning_peak = 16.0 * np.exp(-0.5 * ((hour_val - 9.0) / 1.8) ** 2)
    evening_peak = 22.0 * np.exp(-0.5 * ((hour_val - 20.0) / 2.2) ** 2)
    aqi = round(
        float(
            np.clip(
                profile["aqi_base"]
                + morning_peak
                + evening_peak
                + 0.9 * (temp - profile["temp_base"])
                + rng.normal(0, 4.2),
                15.0,
                350.0,
            )
        ),
        1,
    )

    return {
        "timestamp": next_ts,
        "city": city,
        "device_id": profile["device_id"],
        "location": f"Simulated {city} Urban Node",
        "temperature_c": temp,
        "humidity_pct": humidity,
        "air_quality_aqi": aqi,
        "data_source": "SIMULATED",
        "hour": int(next_ts.hour),
        "date": str(next_ts.date()),
        "time_of_day": _categorize_time_of_day(int(next_ts.hour)),
    }


def _build_interactive_timeseries(
    df: pd.DataFrame,
    column: str,
    title: str,
    unit_label: str,
    rolling_window: int,
    single_color: str = "#0284c7",
    threshold: float | None = None,
) -> alt.LayerChart:
    """Build a zoomable Altair time-series chart supporting single or multi-city views."""
    plot_df = df[["timestamp", "city", column, "time_of_day"]].sort_values(
        ["city", "timestamp"]
    ).copy()
    plot_df["rolling_avg"] = (
        plot_df.groupby("city")[column]
        .transform(lambda s: s.rolling(window=rolling_window, min_periods=1).mean())
        .round(2)
    )

    multi_city = plot_df["city"].nunique() > 1
    base = alt.Chart(plot_df).encode(x=alt.X("timestamp:T", title="Timestamp"))

    if multi_city:
        lines = base.mark_line(strokeWidth=1.9, opacity=0.88).encode(
            y=alt.Y(f"{column}:Q", title=unit_label, scale=alt.Scale(zero=False)),
            color=alt.Color("city:N", title="City"),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("timestamp:T", title="Time", format="%Y-%m-%d %H:%M"),
                alt.Tooltip(f"{column}:Q", title=unit_label, format=".2f"),
                alt.Tooltip("rolling_avg:Q", title=f"{rolling_window}-pt Moving Avg", format=".2f"),
            ],
        )
        layers: list[alt.Chart] = [lines]
    else:
        raw_line = base.mark_line(color=single_color, opacity=0.45, strokeWidth=1.5).encode(
            y=alt.Y(f"{column}:Q", title=unit_label, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("timestamp:T", title="Time", format="%Y-%m-%d %H:%M"),
                alt.Tooltip(f"{column}:Q", title=unit_label, format=".2f"),
                alt.Tooltip("rolling_avg:Q", title=f"{rolling_window}-pt Moving Avg", format=".2f"),
                alt.Tooltip("time_of_day:N", title="Time of Day"),
            ],
        )
        trend_line = base.mark_line(color="#111827", strokeWidth=2.3).encode(
            y=alt.Y("rolling_avg:Q")
        )
        layers = [raw_line, trend_line]

    if threshold is not None:
        thresh_df = pd.DataFrame({"threshold": [threshold]})
        rule = (
            alt.Chart(thresh_df)
            .mark_rule(color="#d97706", strokeDash=[6, 4], strokeWidth=2)
            .encode(y="threshold:Q")
        )
        points = (
            base.transform_filter(alt.datum[column] > threshold)
            .mark_circle(color="#dc2626", size=50)
            .encode(
                y=alt.Y(f"{column}:Q"),
                tooltip=[
                    alt.Tooltip("city:N", title="City"),
                    alt.Tooltip("timestamp:T", title="Elevated Time", format="%Y-%m-%d %H:%M"),
                    alt.Tooltip(f"{column}:Q", title=unit_label, format=".1f"),
                ],
            )
        )
        layers.extend([rule, points])

    return alt.layer(*layers).properties(title=title, height=320).interactive()


def _build_scatter_chart(df: pd.DataFrame) -> alt.LayerChart:
    """Build interactive Temperature vs Humidity scatter plot."""
    multi_city = df["city"].nunique() > 1
    base = alt.Chart(df).encode(
        x=alt.X("temperature_c:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        y=alt.Y("humidity_pct:Q", title="Humidity (%)", scale=alt.Scale(zero=False)),
    )

    color_enc = (
        alt.Color("city:N", title="City")
        if multi_city
        else alt.Color("air_quality_aqi:Q", title="Simulated AQI", scale=alt.Scale(scheme="viridis"))
    )

    points = base.mark_circle(size=52, opacity=0.72).encode(
        color=color_enc,
        tooltip=[
            alt.Tooltip("city:N", title="City"),
            alt.Tooltip("timestamp:T", title="Time", format="%Y-%m-%d %H:%M"),
            alt.Tooltip("temperature_c:Q", title="Temp (°C)", format=".2f"),
            alt.Tooltip("humidity_pct:Q", title="Humidity (%)", format=".2f"),
            alt.Tooltip("air_quality_aqi:Q", title="Simulated AQI", format=".1f"),
        ],
    )

    regression = base.transform_regression("temperature_c", "humidity_pct").mark_line(
        color="#111827", strokeWidth=2.3
    )

    return (
        alt.layer(points, regression)
        .properties(title="Temperature vs. Humidity (with Linear Trend)", height=360)
        .interactive()
    )


def _build_correlation_heatmap(df: pd.DataFrame) -> alt.LayerChart:
    """Build interactive Altair correlation heatmap with annotated Pearson values."""
    label_map = {
        "temperature_c": "Temperature (°C)",
        "humidity_pct": "Humidity (%)",
        "air_quality_aqi": "Simulated AQI",
    }
    corr = (
        df[list(label_map.keys())]
        .rename(columns=label_map)
        .corr()
        .round(3)
        .reset_index()
        .melt(id_vars="index", var_name="Sensor B", value_name="Correlation")
        .rename(columns={"index": "Sensor A"})
    )

    base = alt.Chart(corr).encode(
        x=alt.X("Sensor A:N", title=""),
        y=alt.Y("Sensor B:N", title=""),
    )
    rects = base.mark_rect().encode(
        color=alt.Color(
            "Correlation:Q",
            scale=alt.Scale(domain=[-1, 0, 1], scheme="redblue"),
            title="Pearson r",
        ),
        tooltip=[
            alt.Tooltip("Sensor A:N"),
            alt.Tooltip("Sensor B:N"),
            alt.Tooltip("Correlation:Q", format=".3f"),
        ],
    )
    text = base.mark_text(fontSize=14, fontWeight="bold").encode(
        text=alt.Text("Correlation:Q", format=".3f"),
        color=alt.condition(
            "abs(datum.Correlation) > 0.65",
            alt.value("white"),
            alt.value("#111827"),
        ),
    )
    return alt.layer(rects, text).properties(title="Sensor Correlation Heatmap", height=360)


def main() -> None:
    """Render the interactive city-wise Streamlit dashboard."""
    df_raw, df_base_clean, clean_summary = load_base_datasets()

    if "live_readings" not in st.session_state:
        st.session_state.live_readings = []

    df_clean = df_base_clean.copy()
    if st.session_state.live_readings:
        df_clean = pd.concat(
            [df_clean, pd.DataFrame(st.session_state.live_readings)],
            ignore_index=True,
        )

    available_cities = sorted(df_clean["city"].unique().tolist())

    # --- Sidebar: City Selector & Simulation Controls ---
    st.sidebar.header("1. City Selection")
    view_mode = st.sidebar.selectbox(
        "Choose City View",
        options=["All Cities (Compare)", *available_cities, "Custom Multi-City"],
        index=0,
    )

    if view_mode == "All Cities (Compare)":
        selected_cities = available_cities
    elif view_mode == "Custom Multi-City":
        selected_cities = st.sidebar.multiselect(
            "Select Cities",
            options=available_cities,
            default=[c for c in ["Pune", "Mumbai", "Delhi"] if c in available_cities]
            or available_cities,
        )
    else:
        selected_cities = [view_mode]

    if not selected_cities:
        st.warning("Please select at least one city in the sidebar.")
        return

    st.sidebar.divider()
    st.sidebar.header("2. Simulation Controls")
    with st.sidebar.expander("Configure & Regenerate Simulation", expanded=False):
        sim_per_city = st.slider(
            "Readings per City", min_value=120, max_value=480, value=240, step=24
        )
        sim_seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)
        if st.button("Regenerate City Datasets", use_container_width=True):
            st.cache_data.clear()
            st.session_state.live_readings = []
            generate_iot_sensor_data(
                num_readings_per_city=int(sim_per_city),
                seed=int(sim_seed),
                output_path=RAW_DATA_PATH,
            )
            preprocess_sensor_data(raw_path=RAW_DATA_PATH, clean_path=CLEAN_DATA_PATH)
            st.rerun()

    col_sb1, col_sb2 = st.sidebar.columns(2)
    if col_sb1.button("+1 Live Reading", use_container_width=True):
        for city in selected_cities:
            city_last_ts = df_clean.loc[df_clean["city"] == city, "timestamp"].max()
            st.session_state.live_readings.append(
                _generate_next_city_reading(city, city_last_ts)
            )
        st.rerun()
    if col_sb2.button("Reset Live", use_container_width=True):
        st.session_state.live_readings = []
        st.rerun()

    if st.session_state.live_readings:
        st.sidebar.success(
            f"Added {len(st.session_state.live_readings)} live simulated reading(s)."
        )

    st.sidebar.divider()
    st.sidebar.header("3. Time & Alert Filters")

    min_date = df_clean["timestamp"].dt.date.min()
    max_date = df_clean["timestamp"].dt.date.max()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    time_options = ["Morning", "Afternoon", "Evening", "Night"]
    selected_times = st.sidebar.multiselect(
        "Time of Day", options=time_options, default=time_options
    )

    rolling_window = st.sidebar.slider(
        "Trend Smoothing (Readings)", min_value=1, max_value=24, value=8
    )

    aqi_threshold = st.sidebar.slider(
        "Simulated AQI Alert Threshold", min_value=60, max_value=180, value=100, step=5
    )

    # Filter dataset
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    mask = (
        df_clean["city"].isin(selected_cities)
        & (df_clean["timestamp"].dt.date >= start_d)
        & (df_clean["timestamp"].dt.date <= end_d)
        & (df_clean["time_of_day"].isin(selected_times))
    )
    filtered_df = df_clean.loc[mask].sort_values(["city", "timestamp"]).reset_index(drop=True)

    # --- Title & Clear Simulation Banner ---
    city_heading = (
        f"{selected_cities[0]} Environment Monitor"
        if len(selected_cities) == 1
        else "City-Wise Smart Environment Monitor"
    )
    st.title(city_heading)
    st.caption(
        f"Active Cities: **{', '.join(selected_cities)}** | "
        "Mode: **SIMULATED DATA (`data_source = SIMULATED`, Not Real-World Live CPCB/Weather Data)**"
    )

    if filtered_df.empty:
        st.warning("No sensor readings match the current filters. Adjust your sidebar filters.")
        return

    # --- Top KPI Cards ---
    elevated_df = filtered_df[filtered_df["air_quality_aqi"] > aqi_threshold]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Filtered Readings",
        f"{len(filtered_df):,}",
        delta=f"{len(selected_cities)} city/cities",
    )
    k2.metric(
        "Avg Temperature",
        f"{filtered_df['temperature_c'].mean():.2f} °C",
        delta=f"{filtered_df['temperature_c'].min():.1f}–{filtered_df['temperature_c'].max():.1f} °C",
    )
    k3.metric(
        "Avg Humidity",
        f"{filtered_df['humidity_pct'].mean():.2f} %",
        delta=f"{filtered_df['humidity_pct'].min():.1f}–{filtered_df['humidity_pct'].max():.1f} %",
    )
    k4.metric(
        "Avg Simulated AQI",
        f"{filtered_df['air_quality_aqi'].mean():.1f} AQI",
        delta=f"{len(elevated_df)} above {aqi_threshold}",
        delta_color="inverse",
    )

    st.divider()

    # --- Dashboard Tabs ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "City Comparison & Trends",
            "Correlations & Scatter",
            "Air Quality & Hourly Profile",
            "Data Explorer & CSV Export",
            "Insights & Cleaning Audit",
        ]
    )

    # Tab 1: City Comparison & Interactive Trends
    with tab1:
        city_summary = compute_city_summary(filtered_df)
        if len(selected_cities) > 1 and not city_summary.empty:
            st.subheader("City-Wise Simulated Comparison")
            c_bar1, c_bar2 = st.columns([1.15, 1])
            with c_bar1:
                aqi_bar = (
                    alt.Chart(city_summary)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("city:N", sort="-y", title="City"),
                        y=alt.Y("avg_aqi:Q", title="Average Simulated AQI"),
                        color=alt.Color("city:N", legend=None),
                        tooltip=[
                            alt.Tooltip("city:N", title="City"),
                            alt.Tooltip("avg_aqi:Q", title="Avg AQI", format=".1f"),
                            alt.Tooltip("max_aqi:Q", title="Peak AQI", format=".1f"),
                            alt.Tooltip("avg_temp_c:Q", title="Avg Temp (°C)", format=".2f"),
                            alt.Tooltip("avg_humidity_pct:Q", title="Avg Humidity (%)", format=".2f"),
                        ],
                    )
                    .properties(title="Average Simulated AQI by City", height=280)
                )
                st.altair_chart(aqi_bar, width="stretch")
            with c_bar2:
                st.markdown("**City Summary Table (Simulated)**")
                st.dataframe(city_summary, width="stretch", height=245)

        sensor_choice = st.radio(
            "Select Time-Series Metric",
            options=["Simulated Air Quality (AQI)", "Temperature (°C)", "Humidity (%)"],
            horizontal=True,
        )

        if sensor_choice == "Simulated Air Quality (AQI)":
            st.altair_chart(
                _build_interactive_timeseries(
                    filtered_df,
                    "air_quality_aqi",
                    f"Simulated AQI Over Time (Dashed Line = {aqi_threshold} AQI Threshold)",
                    "Simulated AQI",
                    rolling_window,
                    single_color="#059669",
                    threshold=float(aqi_threshold),
                ),
                width="stretch",
            )
        elif sensor_choice == "Temperature (°C)":
            st.altair_chart(
                _build_interactive_timeseries(
                    filtered_df,
                    "temperature_c",
                    "Simulated Temperature (°C) Over Time",
                    "Temperature (°C)",
                    rolling_window,
                    single_color="#e11d48",
                ),
                width="stretch",
            )
        else:
            st.altair_chart(
                _build_interactive_timeseries(
                    filtered_df,
                    "humidity_pct",
                    "Simulated Humidity (%) Over Time",
                    "Humidity (%)",
                    rolling_window,
                    single_color="#0284c7",
                ),
                width="stretch",
            )

        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(
                _build_interactive_timeseries(
                    filtered_df,
                    "temperature_c",
                    "Temperature (°C) Trend",
                    "°C",
                    rolling_window,
                    single_color="#e11d48",
                ),
                width="stretch",
            )
        with c2:
            st.altair_chart(
                _build_interactive_timeseries(
                    filtered_df,
                    "humidity_pct",
                    "Humidity (%) Trend",
                    "%",
                    rolling_window,
                    single_color="#0284c7",
                ),
                width="stretch",
            )

    # Tab 2: Correlations & Scatter
    with tab2:
        left_col, right_col = st.columns([1.25, 1])
        with left_col:
            st.altair_chart(_build_scatter_chart(filtered_df), width="stretch")
        with right_col:
            st.altair_chart(_build_correlation_heatmap(filtered_df), width="stretch")

        corr_th = filtered_df["temperature_c"].corr(filtered_df["humidity_pct"])
        st.info(
            f"**Observed Relationship:** Temperature and Humidity show a correlation of "
            f"**r = {corr_th:.3f}** across the selected data."
        )

    # Tab 3: Air Quality & Hourly Profile
    with tab3:
        col_aqi1, col_aqi2 = st.columns(2)
        with col_aqi1:
            hist_chart = (
                alt.Chart(filtered_df)
                .mark_bar(opacity=0.75)
                .encode(
                    x=alt.X("air_quality_aqi:Q", bin=alt.Bin(maxbins=25), title="Simulated AQI"),
                    y=alt.Y("count()", title="Number of Readings"),
                    color=alt.Color("city:N", title="City"),
                    tooltip=[
                        alt.Tooltip("city:N", title="City"),
                        alt.Tooltip("count()", title="Readings"),
                    ],
                )
                .properties(title="Simulated AQI Distribution", height=300)
            )
            thresh_rule = (
                alt.Chart(pd.DataFrame({"t": [aqi_threshold]}))
                .mark_rule(color="#dc2626", strokeDash=[6, 4], strokeWidth=2)
                .encode(x="t:Q")
            )
            st.altair_chart(alt.layer(hist_chart, thresh_rule), width="stretch")

        with col_aqi2:
            hourly_df = (
                filtered_df.groupby(["city", "hour"], as_index=False)[
                    ["temperature_c", "humidity_pct", "air_quality_aqi"]
                ]
                .mean()
                .round(2)
            )
            hourly_chart = (
                alt.Chart(hourly_df)
                .mark_line(point=True, strokeWidth=2)
                .encode(
                    x=alt.X("hour:O", title="Hour of Day (00–23)"),
                    y=alt.Y("air_quality_aqi:Q", title="Avg Simulated AQI"),
                    color=alt.Color("city:N", title="City"),
                    tooltip=[
                        alt.Tooltip("city:N", title="City"),
                        alt.Tooltip("hour:O", title="Hour"),
                        alt.Tooltip("air_quality_aqi:Q", title="Avg AQI", format=".1f"),
                        alt.Tooltip("temperature_c:Q", title="Avg Temp (°C)", format=".2f"),
                    ],
                )
                .properties(title="24-Hour Average Simulated AQI Profile", height=300)
            )
            st.altair_chart(hourly_chart, width="stretch")

        st.subheader(f"Readings Above {aqi_threshold} Simulated AQI ({len(elevated_df)})")
        if elevated_df.empty:
            st.success(f"No readings exceeded {aqi_threshold} simulated AQI in the selected filter.")
        else:
            st.dataframe(
                elevated_df[
                    [
                        "city",
                        "timestamp",
                        "temperature_c",
                        "humidity_pct",
                        "air_quality_aqi",
                        "time_of_day",
                        "data_source",
                    ]
                ],
                width="stretch",
                height=260,
            )

    # Tab 4: Data Explorer & Export
    with tab4:
        filter_mode = st.radio(
            "Row Filter",
            options=["All Filtered Readings", f"Elevated Simulated AQI (> {aqi_threshold}) Only"],
            horizontal=True,
        )
        display_df = elevated_df if filter_mode.startswith("Elevated") else filtered_df

        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download Displayed Dataset ({len(display_df)} rows) as CSV",
            data=csv_bytes,
            file_name="city_wise_iot_simulated_data.csv",
            mime="text/csv",
        )
        st.dataframe(display_df, width="stretch", height=420)

    # Tab 5: Insights & Cleaning Audit
    with tab5:
        st.subheader("Automated Analytical Insights")
        eda_stats = compute_sensor_statistics(filtered_df)
        for obs in generate_observations(filtered_df, eda_stats):
            st.markdown(f"- {obs}")

        st.divider()
        st.subheader("Data Preprocessing Audit (Raw vs. Cleaned CSV)")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Raw CSV Rows", clean_summary["raw_rows"])
        a2.metric("Duplicates Removed", clean_summary["duplicates_removed"])
        a3.metric("Missing Cells Fixed", clean_summary["total_missing_before"])
        a4.metric("Abnormal Spikes Fixed", clean_summary["abnormal_readings_fixed"])

        st.warning(
            "**Simulation Disclaimer:** All city readings (including Pune, Mumbai, Delhi, "
            "Bengaluru, and Chennai) are synthetic approximations (`data_source = 'SIMULATED'`) "
            "created for educational IoT data analysis. They do not represent physical sensors "
            "or real-world air safety."
        )


if __name__ == "__main__":
    main()
