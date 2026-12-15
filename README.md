# ISS Orbit Intelligence

**A scientifically rigorous ISS flight dynamics and space environment operations platform**

> Orbital tracking · Historical TLE analysis · NASA space weather · AI anomaly detection · Ground-station visibility

---

## Project Attribution & Team

### Developers & Orbital Mechanics Architects
**Revaa M**, **Rishitha R**, **Harini S**
- Complete architecture conception and software engineering
- SGP4 orbital mechanics and topocentric visibility algorithms via Skyfield
- NASA OMNI2 space-weather parsing pipeline with fill-value masking
- Unsupervised Isolation Forest anomaly screening (12-feature model)
- Interactive aerospace mission control UI/UX design and dynamic telemetry system

---

## Autonomous Architecture (No Database / File-Based Storage)

ISS Orbit Intelligence is engineered as an entirely self-contained aerospace analytics platform:
- **No Snowflake, Supabase, or External SQL Required:** All SGP4 orbit propagations, topocentric look-angle computations, NASA space weather evaluations, and Scikit-learn anomaly scoring execute locally on the host machine using file-based storage (`data/processed/`, `models/`).
- **File-Based Execution:** Runs completely on local compute using Python, Skyfield, SGP4, and NumPy/Pandas without external database engines.
- **Telemetry Disabled:** Streamlit analytics and telemetry collection are disabled (`gatherUsageStats = false`).

---

## Overview

ISS Orbit Intelligence is a Python/Streamlit web application that integrates:

| Feature | Implementation | Dynamic Capabilities |
|---|---|---|
| Live ISS Tracking | SGP4 propagation via Skyfield + CelesTrak TLE | Real-time position, altitude delta vs mean orbit, dynamic horizon & projections |
| Orbital Analytics | 936 historical TLE epoch records (1998–1999) | Non-uniform time interval normalization, correlation matrices, dynamic date window |
| AI Anomaly Detection | Isolation Forest (scikit-learn), 12-feature model | Dynamic score threshold cutoff slider, interactive 2D feature projection inspector |
| Space Weather | NASA OMNI2 daily data, 276 records | L1 solar wind, F10.7 EUV proxy, Kp, Ap, Dst ring current storm analysis |
| Ground-Station Passes | Topocentric elevation/azimuth geometry | Supports Bengaluru and global presets + custom station coordinates; pass picker |
| Historical Data Explorer | 936 TLE epochs & 276 weather records | Renamed to Historical TLE & Orbital Data Explorer; inspect raw TLEs and joined CSVs |
| Interactive Dashboard | Streamlit + Plotly | Aerospace mission-control layout with zero unnecessary emojis |

---

## Quick Start

### 1. Prerequisites

- Python 3.10+ (tested on Python 3.14.6)
- Internet access for live TLE fetch (gracefully falls back to local reference cache when offline)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Build data pipeline and train model

```bash
python bootstrap.py
```

This will:
- Parse NASA OMNI2 space-weather data (276 records) with fill values replaced by NaN
- Validate historical TLE file (1000 TLE pairs, 936 unique epochs)
- Build rate-normalized orbital features dataset
- Merge orbital and weather data by UTC calendar date (100% match rate)
- Train and persist the Isolation Forest pipeline to `models/isolation_forest.joblib`

### 4. Start the dashboard

**Option A (1-Click Launcher - Recommended):**
- Double-click `run.bat` (Windows Command Prompt) or run `.\run.ps1` in PowerShell.

**Option B (Manual Terminal Command):**
```bash
python -m streamlit run app.py
```

The application will launch and automatically open in your default browser at:
`http://localhost:8501`

To stop the local server at any time, press `Ctrl + C` in your terminal window.

---

## Project Structure

```
ISS-AI-Project/
├── app.py                            # Streamlit dashboard (8 operations modules)
├── bootstrap.py                      # Automated data pipeline + model trainer
├── requirements.txt                  # Pinned dependencies
├── README.md                         # Architecture and documentation
├── data/
│   ├── raw/
│   │   ├── historical_tle/
│   │   │   ├── iss_historical_tle.txt   # 1000 TLE pairs (1998–1999)
│   │   │   └── current_tle/             # Cached live TLE and metadata
│   │   └── space_weather/
│   │       └── nasa_omni_data..txt      # NASA OMNI2 source file
│   └── processed/
│       ├── space_weather_daily.csv      # Parsed OMNI2 (276 records)
│       ├── iss_historical_orbit.csv     # 936 TLE-epoch orbital records
│       ├── iss_historical_features.csv  # Feature-engineered dataset
│       ├── iss_combined_dataset.csv     # Orbital + weather joined
│       └── iss_orbital_candidates.csv  # ML anomaly candidates
├── models/
│   ├── isolation_forest.joblib         # Trained IF pipeline
│   └── model_metadata.json            # Training metadata + limitations
├── src/
│   ├── __init__.py
│   ├── orbit_engine.py               # TLE fetch, SGP4 propagation, pass calculator
│   ├── space_weather.py              # OMNI2 parsing with fill-value masking
│   ├── ml_engine.py                  # Isolation Forest training and scoring
│   └── data_pipeline.py             # Pipeline orchestration & UTC merge
└── tests/
    └── test_all.py                   # 37-test validation suite (all pass)
```

---

## Data Sources & Provenance

| Dataset | Source | Coverage |
|---|---|---|
| Current ISS TLE | [CelesTrak](https://celestrak.org/) | Live General Perturbations (NORAD 25544) |
| Historical ISS TLE | [Space-Track](https://www.space-track.org/) | 1998-11-20 to 1999-08-22 (Early Assembly) |
| Space Weather (OMNI2) | [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/) | 1998-11-20 to 1999-08-22 (Sun-Earth L1 in situ + ground observatories) |

---

## Scientific Audit & Mathematical Formulations

1. **Historical Orbital Altitude Minimum (183.17 km):**
   - The reported historical altitude minimum of 183.17 km corresponds to the very first cataloged TLE epoch: November 20, 1998 at 06:50:00 UTC (NORAD 25544, epoch 98324.28472222).
   - This represents the authentic post-launch insertion state of the Zarya (FGB) module launched from Baikonur Cosmodrome on a Proton-K rocket (initial insertion orbit: perigee 177.19 km, apogee 343.64 km, inclination 51.59°). SGP4 propagates this epoch with status code 0. Subsequent autonomous circularization burns raised the operational orbit above 350 km.

2. **Epoch Count & Train/Holdout Alignment (936 Epochs vs. 935 Scored Records):**
   - The archive contains 936 independent TLE epochs.
   - Computing inter-epoch rate derivatives (altitude rate $\Delta h/\Delta t$, velocity rate $\Delta v/\Delta t$) requires two consecutive observations. The initial boundary epoch has no preceding state, generating `NaN` for rate features.
   - Dropping this single boundary row leaves exactly 935 complete feature vectors.
   - An 80/20 chronological partition produces 748 training records (80%) and 187 holdout validation records (20%), where $748 + 187 = 935$.

3. **Candidate Anomaly Flags (56 Candidates):**
   - Fitted on the 748 training records with a contamination parameter of 5% (0.05).
   - Across the full timeline: 38 candidates in the training set (5.08%) + 18 candidates in the holdout set (9.62%) = 56 total statistical candidates.
   - These indicate mathematical outliers in orbital element space (e.g., reboost burns, post-insertion maneuvers, sensor estimation gaps) and must never be interpreted as spacecraft structural damage or hardware failures.

4. **NASA OMNI2 Composite Provenance:**
   - OMNI2 combines Sun-Earth L1 in situ measurements (solar wind speed, proton density, IMF $|B|$, $B_z$ from ACE and Wind time-shifted to the bow shock) with worldwide ground-based observatory networks (planetary $Kp$ and $ap$ from 13 sub-auroral ground magnetometer stations via GFZ Potsdam, $Dst$ ring current from 4 low-latitude stations via Kyoto University, and $F_{10.7}$ solar radio flux from the Penticton DRAO telescope in Canada).

---

## Dynamic Calculations & Formulations

1. **Orbital Keplerian Elements:**
   - Semi-Major Axis ($a$): Derived from Kozai mean motion ($n$) using $\mu = 398600.4418 \text{ km}^3/\text{s}^2$ where $a = (\mu / n^2)^{1/3}$.
   - Orbital Period ($T$): Computed dynamically as $T = 1440.0 / n$ in minutes.
   - Perigee and Apogee: Calculated from $a(1-e) - R_E$ and $a(1+e) - R_E$ ($R_E = 6378.137 \text{ km}$).
   - Altitude Residual: Dynamic $\Delta$ vs. current mean orbit altitude.

2. **Topocentric Pass Prediction:**
   - Evaluates true line-of-sight topocentric vectors from the ground station to the satellite at 10-second intervals.
   - Detects Acquisition of Signal (AOS), Peak Elevation, Loss of Signal (LOS), and Azimuth bearings.
   - Supports both built-in presets (Bengaluru, Houston JSC, Moscow TsUP) and user-defined custom coordinates.

3. **Machine Learning Anomaly Screening:**
   - Unsupervised Isolation Forest model (200 trees, 5% contamination).
   - Features: altitude, speed, inclination, eccentricity, mean motion, BSTAR, rate derivatives, Kp, Dst, F10.7, solar wind speed.
   - Interactive slider enables dynamic threshold tuning on the decision function residual.

---

## Running the Automated Test Suite

```bash
python -m pytest tests/test_all.py -v
```

37 tests covering:
- OMNI2 data quality (record count, date range, fill values, Kp conversion)
- Historical TLE validity (line count, altitude/speed/inclination ranges)
- Combined dataset integrity (match rate, date alignment)
- Orbital mechanics (SGP4 propagation, coordinate bounds)
- ML model (load, predict, metadata fields, limitations)
- Pass calculations (elevation thresholds, duration positivity)

---

## Scientific Limitations

1. **TLE Fidelity:** TLEs represent mean orbital elements averaged over secular perturbations. True vehicle position oscillates around TLE states by approximately 1 to 5 km.
2. **Ground Station Pass Predictions:** Pass computations represent strict geometric line-of-sight. Multipath propagation, RF atmospheric refraction, local horizon mask obstruction, and transmitter link margins must be independently evaluated for communications closure.
3. **Space Weather Context:** L1 solar wind measurements require 30 to 60 minutes of propagation delay to reach Earth's magnetopause, and geomagnetic heating of the thermosphere has a 12-to-24 hour thermal inertia delay before altering satellite drag.
4. **Anomaly Screening:** Statistical anomaly candidates in TLE-derived data indicate sudden orbital element shifts (reboosts, deorbit burns, attitude changes, or sensor estimation jumps) and do not represent internal spacecraft hardware malfunctions.

---

*ISS Orbit Intelligence is an educational and monitoring prototype developed by Revaa M, Rishitha R, and Harini S. It does not command or control the ISS.*
