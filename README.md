# IoT-Based Smart Environment Monitoring and Data Analysis System

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=for-the-badge&logo=streamlit)](https://iot-smart-environment-monitoring-b88tnyswbpseq2ezbedrcz.streamlit.app/)

A beginner-friendly, college-level Python & Data Analysis project that simulates an IoT environmental monitoring node collecting **Temperature (°C)**, **Humidity (%)**, and **Air Quality (Simulated AQI)** readings. The project demonstrates the complete workflow from simulated sensor ingestion and CSV storage to data cleaning, exploratory data analysis (EDA), Matplotlib/Seaborn visualization, and an interactive Streamlit dashboard.

> **Important Simulation Notice:**
> No physical IoT hardware is required or connected. All sensor readings are programmatically generated (`data_source = "SIMULATED"`) using realistic diurnal and statistical patterns. These simulated values are strictly for learning and demonstration and **must not** be used to evaluate real-world air quality or safety.

---

## Project Folder Structure

```text
iot-smart-environment-monitoring/
│
├── data/
│   ├── iot_sensor_data.csv           # Raw simulated data (with missing/abnormal values & duplicates)
│   └── cleaned_sensor_data.csv       # Preprocessed, clean time-series dataset
│
├── visualizations/
│   ├── temperature_analysis.png      # Temperature vs. Time line chart
│   ├── humidity_analysis.png         # Humidity vs. Time line chart
│   ├── air_quality_analysis.png      # Simulated AQI vs. Time line chart
│   ├── temperature_distribution.png  # Temperature histogram + KDE
│   ├── humidity_distribution.png     # Humidity histogram + KDE
│   ├── air_quality_distribution.png  # Simulated AQI histogram + KDE
│   ├── temperature_vs_humidity.png   # Scatter plot + trendline
│   ├── correlation_heatmap.png       # Pearson correlation heatmap
│   └── sensor_comparison.png         # Synchronized 3-sensor comparison chart
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py             # Generates >= 500 simulated sensor readings
│   ├── data_preprocessing.py         # Cleans duplicates, anomalies, & missing values
│   ├── data_analysis.py              # Computes descriptive stats, correlations, & insights
│   └── visualization.py              # Saves all 9 Matplotlib/Seaborn charts
│
├── dashboard.py                      # Interactive Streamlit dashboard
├── main.py                           # End-to-end pipeline script
├── requirements.txt                  # Python package dependencies
├── README.md                         # Setup & execution guide
└── project_report.md                 # Complete college project report
```

---

## Technology Stack

- **Python 3**
- **NumPy** – numerical simulation and synthetic sensor wave generation
- **Pandas** – CSV I/O, datetime parsing, data cleaning, and statistical analysis
- **Matplotlib** – time-series line plots, scatter plots, and multi-panel comparisons
- **Seaborn** – distribution histograms with KDE curves and correlation heatmaps
- **Streamlit** – interactive web dashboard with filters and CSV export
- **CSV** – lightweight storage for raw and cleaned IoT datasets

---

## Windows & VS Code Setup Instructions

### 1. Open the Project in VS Code
1. Open **Visual Studio Code**.
2. Click **File → Open Folder...** and select `iot-smart-environment-monitoring`.
3. Open the VS Code integrated terminal using ``Ctrl + ` `` (or **Terminal → New Terminal**).

### 2. Create & Activate a Virtual Environment

#### Option A: Using `uv` (Fastest, pre-configured if `uv` is installed)
```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

#### Option B: Using Standard Python (`python.org` installer)
If you do not have Python installed yet, download **Python 3.11+** from [python.org/downloads](https://www.python.org/downloads/) and **check "Add python.exe to PATH"** during installation.

> **Note for Windows users:** If typing `python` opens the Microsoft Store, disable the App Execution Alias in **Windows Settings → Apps → Advanced app settings → App execution aliases** (turn off `python.exe` and `python3.exe`), or use the `.venv\Scripts\python.exe` path directly.

Then run inside the project folder:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(If PowerShell blocks script activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)*

---

## How to Run the Project

### Step 1: Run the Full Data Pipeline
Run `main.py` to generate `data/iot_sensor_data.csv`, clean it into `data/cleaned_sensor_data.csv`, print the EDA report, and generate all 9 charts in `visualizations/`:

```powershell
python main.py
```

You can also run each module individually if you want to inspect one stage at a time:
```powershell
python -m src.data_generator
python -m src.data_preprocessing
python -m src.data_analysis
python -m src.visualization
```

### Step 2: Launch the Interactive Streamlit Dashboard
Start the web dashboard from your activated virtual environment:

```powershell
streamlit run dashboard.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) and open it automatically in your browser. Press `Ctrl + C` in the terminal to stop the dashboard server.


<!-- 
cd C:\Users\ADMIN\OneDrive\Desktop\IOT\iot-smart-environment-monitoring; .\.venv\Scripts\streamlit.exe run dashboard.py -->
