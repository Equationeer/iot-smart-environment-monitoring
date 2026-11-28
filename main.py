"""
Main Pipeline Runner for the City-Wise IoT Smart Environment Monitoring System.

Executes the complete workflow end-to-end:
1. Generates simulated multi-city sensor readings -> data/iot_sensor_data.csv
2. Preprocesses and cleans raw data               -> data/cleaned_sensor_data.csv
3. Runs Exploratory Data Analysis (EDA)           -> prints metrics & insights
4. Generates all 9 visualization charts           -> visualizations/*.png
"""

from pathlib import Path
from src.data_generator import generate_iot_sensor_data
from src.data_preprocessing import preprocess_sensor_data
from src.data_analysis import run_eda
from src.visualization import generate_all_visualizations


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "iot_sensor_data.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_sensor_data.csv"
VIS_DIR = PROJECT_ROOT / "visualizations"


def main() -> None:
    """Run the full city-wise simulated IoT monitoring and analysis pipeline."""
    print("\n" + "#" * 65)
    print("  IoT-BASED SMART ENVIRONMENT MONITORING & DATA ANALYSIS SYSTEM")
    print("  Mode: SIMULATED CITY-WISE DATA (No Physical Hardware Used)")
    print("#" * 65 + "\n")

    # Step 1: Generate simulated multi-city raw sensor data (240 x 5 cities = 1,200 rows)
    generate_iot_sensor_data(
        num_readings_per_city=240,
        output_path=RAW_DATA_PATH,
    )

    # Step 2: Preprocess and clean data (keep raw and cleaned files separate)
    df_clean, _ = preprocess_sensor_data(
        raw_path=RAW_DATA_PATH,
        clean_path=CLEAN_DATA_PATH,
    )

    # Step 3: Exploratory Data Analysis
    run_eda(df=df_clean, clean_path=CLEAN_DATA_PATH)

    # Step 4: Generate and save all 9 required visualizations
    generate_all_visualizations(
        df=df_clean,
        clean_path=CLEAN_DATA_PATH,
        output_dir=VIS_DIR,
    )

    print("=" * 65)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 65)
    print("Next step — launch the interactive Streamlit dashboard:")
    print(f"  streamlit run \"{PROJECT_ROOT / 'dashboard.py'}\"")
    print()


if __name__ == "__main__":
    main()
