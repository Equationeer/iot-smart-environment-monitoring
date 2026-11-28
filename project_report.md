# Project Report: City-Wise IoT Smart Environment Monitoring and Data Analysis System Using Python

## 1. Abstract

This project presents an end-to-end, software-simulated **City-Wise IoT Smart Environment Monitoring and Data Analysis System** implemented in Python. Without requiring physical IoT hardware, realistic time-series sensor data for **Temperature (°C)**, **Humidity (%)**, and **Simulated Air Quality (AQI)** is synthetically generated at 30-minute intervals across five Indian cities (**Pune**, **Mumbai**, **Delhi**, **Bengaluru**, and **Chennai**) — producing `1,200` base readings (`240` per city over 5 days). To demonstrate real-world telemetry cleaning, the raw dataset intentionally includes duplicate records, missing values, and out-of-bounds sensor glitches. A modular preprocessing pipeline cleans data per city, followed by Exploratory Data Analysis (EDA), nine static Matplotlib/Seaborn charts, and an interactive Streamlit dashboard supporting both city-by-city views (e.g., **Pune**) and multi-city comparisons. All outputs explicitly mark simulated readings (`data_source = "SIMULATED"`).

---

## 2. Project Objectives

1. Simulate realistic city-wise IoT environmental telemetry (Temperature, Humidity, Simulated AQI) with timestamps and save raw data to `data/iot_sensor_data.csv`.
2. Build a preprocessing pipeline that separates raw and cleaned datasets (`data/cleaned_sensor_data.csv`), removes duplicates, flags faulty sensor spikes, and interpolates missing values independently per city.
3. Perform Exploratory Data Analysis (EDA) across all cities and per city (average, median, standard deviation, min/max timestamps, and correlations).
4. Generate 9 readable visualizations saved in `visualizations/`.
5. Provide an interactive Streamlit dashboard featuring city selection (e.g., Pune), live simulated reading injection, date/time filters, interactive charts, and CSV export.

---

## 3. City-Wise Simulation Profiles & Hardware Distinction

Every row includes `city`, `device_id` (e.g., `SIM-PUNE-01`), and `data_source = "SIMULATED"`.

| City | Simulated Node ID | Temperature Baseline | Humidity Baseline | Simulated AQI Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **Pune** | `SIM-PUNE-01` | Moderate (`~26.5 °C`, diurnal `5.8 °C`) | Moderate (`~52%`) | Moderate (`~56` + rush-hour/episode peaks) |
| **Mumbai** | `SIM-MUMBAI-01` | Warm coastal (`~29.2 °C`, diurnal `3.2 °C`) | High (`~74%`) | Moderate-elevated (`~70`) |
| **Delhi** | `SIM-DELHI-01` | Wide swing (`~25.2 °C`, diurnal `6.8 °C`) | Lower (`~46%`) | Elevated (`~115` + stronger evening spike) |
| **Bengaluru** | `SIM-BLR-01` | Mild plateau (`~23.8 °C`, diurnal `4.8 °C`) | Moderate (`~60%`) | Lower (`~46`) |
| **Chennai** | `SIM-CHN-01` | Hot coastal (`~30.8 °C`, diurnal `3.5 °C`) | High (`~72%`) | Moderate (`~62`) |

> **Important Limitation:** Simulated AQI values are synthetic approximations for educational modeling only and **must not** be interpreted as real-world CPCB/SAFAR air safety measurements.

---

## 4. Data Preprocessing Results

Running `src/data_preprocessing.py` on `data/iot_sensor_data.csv` produced:

- **Raw records read:** `1,205` (`1,200` base + `5` duplicates)
- **Duplicate records removed:** `5`
- **Missing sensor cells before cleaning:** `18` (`6` Temperature, `6` Humidity, `6` Simulated AQI)
- **Out-of-bounds faulty readings detected and repaired:** `6`
  - `[Chennai] 2025-03-05 10:00:00` | Temperature = `118.4 °C` (valid `[-10.0, 60.0]`)
  - `[Delhi] 2025-03-05 07:00:00` | Temperature = `-45.5 °C` (valid `[-10.0, 60.0]`)
  - `[Bengaluru] 2025-03-03 01:30:00` | Humidity = `148.5 %` (valid `[0.0, 100.0]`)
  - `[Delhi] 2025-03-01 14:00:00` | Humidity = `-12.0 %` (valid `[0.0, 100.0]`)
  - `[Delhi] 2025-03-04 11:00:00` | Simulated AQI = `-18.0` (valid `[0.0, 500.0]`)
  - `[Mumbai] 2025-03-02 05:00:00` | Simulated AQI = `780.0` (valid `[0.0, 500.0]`)
- **Missing cells after per-city linear interpolation:** `0`
- **Final clean records saved:** `1,200` (`240` per city, spanning `2025-03-01 00:00:00` to `2025-03-05 23:30:00`)

---

## 5. Exploratory Data Analysis (EDA) Findings

### 5.1 City-Wise Simulated Summary (`240` readings per city)

| City | Avg Temp (°C) | Min–Max Temp (°C) | Avg Humidity (%) | Avg Simulated AQI | Peak Simulated AQI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Delhi** | `24.85` | `16.28 – 34.17` | `46.01` | `140.20` | `207.1` |
| **Mumbai** | `29.05` | `23.83 – 34.74` | `74.43` | `88.10` | `136.8` |
| **Chennai** | `30.98` | `24.66 – 36.21` | `71.50` | `79.02` | `121.1` |
| **Pune** | `26.63` | `18.97 – 34.40` | `52.22` | `75.05` | `122.7` |
| **Bengaluru** | `23.65` | `16.42 – 30.79` | `59.99` | `61.39` | `107.2` |

### 5.2 Overall Dataset Summary (`1,200` clean readings)

- **Temperature (°C):** Mean `27.03`, Median `27.71`, Std `4.63`, Min `16.28` (`Delhi`), Max `36.21` (`Chennai`)
- **Humidity (%):** Mean `60.83`, Median `62.06`, Std `13.61`, Min `22.98` (`Delhi`), Max `88.63` (`Mumbai`)
- **Simulated AQI:** Mean `88.75`, Median `80.6`, Std `32.35`, Min `32.2` (`Bengaluru`), Max `207.1` (`Delhi`)
- **Cross-City Correlations:** Temperature vs. Humidity `r = -0.093`, Temperature vs. Simulated AQI `r = 0.025`, Humidity vs. Simulated AQI `r = -0.363` (note: pooling humid coastal cities with drier high-AQI cities reduces the global Temp–Humidity correlation compared to within-city diurnal inverse correlation).

---

## 6. Visualizations & Dashboard

- All 9 charts in `visualizations/` (`temperature_analysis.png`, `humidity_analysis.png`, `air_quality_analysis.png`, `temperature_distribution.png`, `humidity_distribution.png`, `air_quality_distribution.png`, `temperature_vs_humidity.png`, `correlation_heatmap.png`, `sensor_comparison.png`) visualize the multi-city telemetry.
- `dashboard.py` provides interactive city selection (**All Cities**, **Pune**, **Mumbai**, **Delhi**, **Bengaluru**, **Chennai**, or **Custom Multi-City**), `+1 Live Reading` simulation, zoomable Altair charts, hourly AQI profiles, and CSV export.

---

## 7. Conclusion & Future Scope

This project demonstrates a complete simulated city-wise IoT environment monitoring and analytics workflow in Python. For real-world deployment, simulated generators can be replaced with physical sensor nodes (e.g., ESP32 + DHT22 + PMS5003) per city publishing via MQTT/HTTP, or connected to official live APIs with appropriate attribution.
