"""
Data Visualization Module.

Creates all 9 required static Matplotlib and Seaborn charts from the cleaned
city-wise simulated IoT sensor dataset and saves them in `visualizations/`.
"""

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DEFAULT_CLEAN_PATH = Path("data") / "cleaned_sensor_data.csv"
DEFAULT_OUTPUT_DIR = Path("visualizations")


def _configure_style() -> None:
    """Apply clean, readable styling across all generated figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.titleweight"] = "bold"


def _plot_time_series(
    df: pd.DataFrame,
    column: str,
    title: str,
    ylabel: str,
    output_path: Path,
    threshold: tuple[float, str] | None = None,
) -> None:
    """Plot city-wise sensor readings over time with overall mean reference."""
    fig, ax = plt.subplots(figsize=(11.5, 5.0))

    if "city" in df.columns and df["city"].nunique() > 1:
        sns.lineplot(
            data=df,
            x="timestamp",
            y=column,
            hue="city",
            linewidth=1.5,
            alpha=0.85,
            ax=ax,
        )
    else:
        ax.plot(
            df["timestamp"],
            df[column],
            color="#0284c7",
            linewidth=1.4,
            label="Simulated Reading",
        )

    mean_val = df[column].mean()
    ax.axhline(
        mean_val,
        color="#111827",
        linestyle="--",
        linewidth=1.4,
        label=f"Overall Mean ({mean_val:.2f})",
    )

    if threshold is not None:
        thresh_val, thresh_label = threshold
        ax.axhline(
            thresh_val,
            color="#dc2626",
            linestyle=":",
            linewidth=1.7,
            label=thresh_label,
        )

    ax.set_title(title)
    ax.set_xlabel("Timestamp (Date)")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate()
    ax.legend(loc="upper right", frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_distribution(
    df: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    color: str,
    output_path: Path,
) -> None:
    """Plot a histogram with KDE curve plus mean and median reference lines."""
    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    sns.histplot(
        df[column],
        bins=25,
        kde=True,
        color=color,
        edgecolor="white",
        alpha=0.75,
        ax=ax,
    )

    mean_val = df[column].mean()
    median_val = df[column].median()
    ax.axvline(
        mean_val,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Mean: {mean_val:.2f}",
    )
    ax.axvline(
        median_val,
        color="#1d4ed8",
        linestyle="-.",
        linewidth=1.8,
        label=f"Median: {median_val:.2f}",
    )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency (Number of Readings)")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_temp_vs_humidity(df: pd.DataFrame, output_path: Path) -> None:
    """Plot Temperature vs. Humidity scatter plot colored by city."""
    fig, ax = plt.subplots(figsize=(8.8, 5.5))

    if "city" in df.columns and df["city"].nunique() > 1:
        sns.scatterplot(
            data=df,
            x="temperature_c",
            y="humidity_pct",
            hue="city",
            alpha=0.7,
            s=42,
            ax=ax,
        )
    else:
        ax.scatter(
            df["temperature_c"],
            df["humidity_pct"],
            color="#0284c7",
            alpha=0.7,
            s=42,
        )

    sns.regplot(
        data=df,
        x="temperature_c",
        y="humidity_pct",
        scatter=False,
        color="#111827",
        line_kws={"linewidth": 2.0, "label": "Overall Linear Trend"},
        ax=ax,
    )

    corr_val = df["temperature_c"].corr(df["humidity_pct"])
    ax.set_title(f"Temperature vs. Humidity Across Cities (Simulated, r = {corr_val:.3f})")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Humidity (%)")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Plot annotated correlation heatmap for all three simulated sensors."""
    fig, ax = plt.subplots(figsize=(7, 5.5))

    renamed = df[["temperature_c", "humidity_pct", "air_quality_aqi"]].rename(
        columns={
            "temperature_c": "Temperature (°C)",
            "humidity_pct": "Humidity (%)",
            "air_quality_aqi": "Simulated AQI",
        }
    )
    corr = renamed.corr()

    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.8,
        cbar_kws={"label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Simulated IoT Sensor Variables")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sensor_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Plot synchronized 3-panel time-series comparison across cities."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)

    panels = [
        ("temperature_c", "Temperature (°C)"),
        ("humidity_pct", "Humidity (%)"),
        ("air_quality_aqi", "Simulated AQI"),
    ]

    has_cities = "city" in df.columns and df["city"].nunique() > 1
    for idx, (ax, (col, ylabel)) in enumerate(zip(axes, panels)):
        if has_cities:
            sns.lineplot(
                data=df,
                x="timestamp",
                y=col,
                hue="city",
                linewidth=1.3,
                alpha=0.85,
                legend=(idx == 0),
                ax=ax,
            )
        else:
            ax.plot(df["timestamp"], df[col], linewidth=1.3)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.4)

    if has_cities:
        axes[0].legend(loc="upper right", ncol=5, fontsize=9, frameon=True)

    axes[0].set_title(
        "Comparative Time-Series of Simulated IoT Sensor Readings Across Cities"
    )
    axes[-1].set_xlabel("Timestamp (Date)")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_visualizations(
    df: pd.DataFrame | None = None,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Generate and save all 9 required visualizations."""
    _configure_style()

    if df is None:
        df = pd.read_csv(clean_path)
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[Path] = []

    time_series_specs = [
        (
            "temperature_c",
            "City-Wise Simulated Temperature Over Time",
            "Temperature (°C)",
            out_dir / "temperature_analysis.png",
            None,
        ),
        (
            "humidity_pct",
            "City-Wise Simulated Humidity Over Time",
            "Humidity (%)",
            out_dir / "humidity_analysis.png",
            None,
        ),
        (
            "air_quality_aqi",
            "City-Wise Simulated Air Quality (AQI) Over Time",
            "Simulated Air Quality (AQI)",
            out_dir / "air_quality_analysis.png",
            (100.0, "Elevated Simulated Threshold (100 AQI)"),
        ),
    ]
    for col, title, ylabel, path, thresh in time_series_specs:
        _plot_time_series(df, col, title, ylabel, path, threshold=thresh)
        saved_files.append(path)

    dist_specs = [
        (
            "temperature_c",
            "Distribution of Simulated Temperature Readings",
            "Temperature (°C)",
            "#fb7185",
            out_dir / "temperature_distribution.png",
        ),
        (
            "humidity_pct",
            "Distribution of Simulated Humidity Readings",
            "Humidity (%)",
            "#38bdf8",
            out_dir / "humidity_distribution.png",
        ),
        (
            "air_quality_aqi",
            "Distribution of Simulated Air Quality (AQI) Readings",
            "Simulated Air Quality (AQI)",
            "#34d399",
            out_dir / "air_quality_distribution.png",
        ),
    ]
    for col, title, xlabel, color, path in dist_specs:
        _plot_distribution(df, col, title, xlabel, color, path)
        saved_files.append(path)

    scatter_path = out_dir / "temperature_vs_humidity.png"
    _plot_temp_vs_humidity(df, scatter_path)
    saved_files.append(scatter_path)

    heatmap_path = out_dir / "correlation_heatmap.png"
    _plot_correlation_heatmap(df, heatmap_path)
    saved_files.append(heatmap_path)

    comparison_path = out_dir / "sensor_comparison.png"
    _plot_sensor_comparison(df, comparison_path)
    saved_files.append(comparison_path)

    print("=" * 65)
    print("STEP 4: DATA VISUALIZATION GENERATION")
    print("=" * 65)
    print(f"Saved {len(saved_files)} charts to '{out_dir.resolve()}':")
    for p in saved_files:
        print(f"  - {p.name}")
    print()

    return saved_files


if __name__ == "__main__":
    generate_all_visualizations()
