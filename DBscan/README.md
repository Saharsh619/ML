# GeoSentinel
### Unusual Geographic Activity Detection Using DBSCAN

GeoSentinel is a GPS trajectory analysis project that identifies **potentially unusual geographic observations and movement patterns**. It combines spatial clustering with DBSCAN and a speed-based screening rule calculated from consecutive GPS observations.

> **Important:** GeoSentinel is an exploratory anomaly-detection project. Its flagged observations are potential anomalies, not confirmed incidents. The dataset does not provide ground-truth anomaly labels for validating detection accuracy.

## Project Objectives

- Explore and preprocess GPS trajectory data.
- Identify spatially isolated GPS observations using DBSCAN.
- Calculate distances between consecutive GPS observations.
- Estimate movement speed from distance and elapsed time.
- Flag potentially unusual speeds using a percentile-based threshold.
- Combine spatial and movement signals into one set of potential anomalies.

## Dataset

The project uses the **GPS Trajectories** dataset from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/354/gps%2Btrajectories

The project uses two CSV files:

| File | Description |
|---|---|
| `go_track_trackspoints.csv` | GPS observations, including latitude, longitude, track ID and timestamp |
| `go_track_tracks.csv` | Track-level information and journey metadata |

The GPS points file contains **18,107 observations** in the version used for this project. The original data covers September 2014 to January 2016.

## Project Structure

```text
GeoSentinel/
│
├── data/
│   ├── go_track_trackspoints.csv
│   ├── go_track_tracks.csv
│   ├── cleaned_gps_data.csv
│   ├── dbscan_results.csv
│   └── final_anomaly_results.csv
│
├── 01_data_understanding.ipynb
├── 02_data_preprocessing.ipynb
├── 03_model_training.ipynb
├── 04_model_testing.ipynb
├── dbscan_model.pkl
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Methodology

### 1. Data Understanding

The dataset is explored to understand its structure, columns, data types, missing values, duplicate records, coordinate ranges, track distribution and timestamps. Geographic observations and individual trajectories are visualised.

### 2. Data Preprocessing

The preprocessing workflow includes:

- Loading the GPS observations.
- Converting timestamps to datetime values.
- Checking and removing rows with missing required GPS fields.
- Removing duplicate rows.
- Checking latitude and longitude ranges.
- Sorting observations by track ID and timestamp.
- Preparing latitude and longitude coordinates for spatial analysis.

### 3. Spatial Anomaly Detection with DBSCAN

DBSCAN groups geographically dense observations and labels observations that do not belong to a sufficiently dense region as noise.

The model uses the Haversine distance metric. Latitude and longitude are converted from degrees to radians before fitting.

| Parameter | Selected value |
|---|---:|
| Algorithm | DBSCAN |
| Distance metric | Haversine |
| `eps` | `0.00005` radians |
| Approximate `eps` distance | 318.55 metres |
| `min_samples` | 5 |

The `eps` value was selected after comparing several candidate values and examining the resulting cluster and noise counts. It is an experimental choice, not a proven optimal parameter.

DBSCAN assigns the label `-1` to observations classified as spatial noise.

### 4. Movement Analysis

The Haversine formula is used to estimate the distance between consecutive GPS observations within each track.

Movement speed is calculated using:

```text
Speed (km/h) = Distance (km) / Time (seconds) × 3600
```

The first observation in each track has no preceding observation, so its distance and speed are undefined.

### 5. Speed-Based Screening

The 99th percentile of the calculated speeds is used as an initial high-speed screening threshold.

| Metric | Observed value |
|---|---:|
| 99th-percentile speed threshold | 84.0647 km/h |
| Maximum calculated speed | 1,134.7486 km/h |
| Average calculated speed | 22.6427 km/h |
| Median calculated speed | 15.0439 km/h |
| Observations above threshold | 180 |

Speeds above the threshold are flagged as potential movement anomalies. This percentile-based rule is a heuristic: it does not establish that a journey is physically impossible or abnormal.

### 6. Combined Detection

Two Boolean indicators are created:

- `spatial_anomaly`: DBSCAN assigned the observation to noise (`cluster == -1`).
- `movement_anomaly`: The calculated speed exceeds the 99th-percentile threshold.

An observation is marked as a `potential_anomaly` when either indicator is true.

## Experimental Results

The following results were obtained in the project run on 18,107 GPS observations.

### DBSCAN Results

| Result | Count |
|---|---:|
| Total GPS observations | 18,107 |
| Spatial clusters (excluding noise) | 8 |
| Spatial noise observations | 17 |

### Combined Anomaly Results

| Category | Observations |
|---|---:|
| Spatial only | 13 |
| Movement only | 176 |
| Flagged by both methods | 4 |
| **Total potential anomalies** | **193** |
| Observations not flagged | 17,914 |

The combined method flagged approximately **1.066%** of the GPS observations.

These counts describe the output of the selected rules on this dataset. They are not precision, recall or accuracy measurements because no ground-truth anomaly labels were available.

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/Saharsh619/ML.git
cd ML
```

If the repository contains multiple projects, navigate into the `GeoSentinel` directory.

### 2. Create and Activate a Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not present yet, install the packages used by the notebooks:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### 4. Run the Notebooks in Order

1. `01_data_understanding.ipynb`
2. `02_data_preprocessing.ipynb`
3. `03_model_training.ipynb`
4. `04_model_testing.ipynb`

Run the cells sequentially. The notebooks expect the source CSV files to be available in the `data/` directory.

## Output Files

| File | Purpose |
|---|---|
| `data/cleaned_gps_data.csv` | Preprocessed GPS observations |
| `dbscan_model.pkl` | Saved fitted DBSCAN model |
| `data/dbscan_results.csv` | GPS observations with DBSCAN cluster labels |
| `data/final_anomaly_results.csv` | GPS observations with spatial, movement and combined anomaly indicators |

The saved scikit-learn DBSCAN model is the fitted clustering model. Standard scikit-learn DBSCAN does not provide a general-purpose `predict()` method for assigning labels to arbitrary unseen observations. New observations require an explicitly designed assignment or re-fitting strategy.

## Limitations and Future Improvements

### Current Limitations

- **No ground-truth labels:** The project cannot calculate validated classification metrics such as precision, recall or F1-score.
- **Spatial density is not behaviour:** A DBSCAN noise point is geographically isolated under the selected parameters; it is not necessarily suspicious activity.
- **Percentile threshold is data-dependent:** The 99th-percentile speed rule flags the upper tail of this dataset and is not a universal speed limit.
- **GPS errors and time gaps:** Position inaccuracies, irregular sampling intervals and long gaps can create misleading speed estimates.
- **Short trajectories:** Tracks with very few observations may be classified as noise because they do not contain enough points to form a dense cluster.
- **Repeated observations:** Identical or overlapping records across tracks should be investigated before interpreting them as independent events.
- **Global spatial clustering:** The current DBSCAN model does not learn each track's normal movement behaviour or account for different transport modes.

### Future Improvements

- Investigate duplicate and overlapping trajectories.
- Examine time gaps and GPS measurement quality before calculating speed anomalies.
- Use transport-mode-aware or context-aware speed thresholds.
- Analyse each trajectory's movement patterns over time.
- Explore trajectory-based anomaly-detection methods.
- Validate detections against labelled data or expert-reviewed examples.
- Add an interactive map to visualise tracks, clusters and potential anomalies.

## Author

**Saharsh Anand**

B.Tech Computer Science and Engineering

GitHub: [Saharsh619](https://github.com/Saharsh619)

---

*GeoSentinel is an educational and exploratory machine-learning project. Its outputs should not be used as the sole basis for safety, enforcement or other high-stakes decisions.*