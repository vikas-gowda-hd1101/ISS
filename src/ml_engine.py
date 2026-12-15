"""
ML Engine Module — Isolation Forest Anomaly Detection
======================================================
Trains an Isolation Forest on historical ISS orbital features,
merged with NASA OMNI2 space-weather context.
Saves the trained model and metadata. Provides explainable results.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime, timezone
from typing import Optional, Dict, List, Tuple
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Setting the shape on a NumPy array.*")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = str(BASE_DIR / "models" / "isolation_forest.joblib")
META_PATH  = str(BASE_DIR / "models" / "model_metadata.json")
CANDIDATES_PATH = str(BASE_DIR / "data" / "processed" / "iss_orbital_candidates.csv")
COMBINED_PATH   = str(BASE_DIR / "data" / "processed" / "iss_combined_dataset.csv")

# ---------------------------------------------------------------------------
# Feature configuration
# ---------------------------------------------------------------------------

# Primary orbital features (from TLE-derived data)
ORBITAL_FEATURES = [
    "altitude_km",
    "velocity_kmh",
    "inclination_deg",
    "eccentricity",
    "mean_motion_rev_day",
    "bstar",
]

# Rate features (require time-gap normalization)
RATE_FEATURES = [
    "altitude_rate_km_day",
    "speed_rate_kmh_day",
    "time_gap_days",
]

# Space-weather features (optional, from OMNI2 join)
WEATHER_FEATURES = [
    "Kp",
    "F10_7_sfu",
    "Dst_nT",
    "solar_wind_speed_km_s",
]

# All candidate features (will be pruned based on availability and missingness)
ALL_CANDIDATE_FEATURES = ORBITAL_FEATURES + RATE_FEATURES


def load_training_data(combined_path: str = COMBINED_PATH) -> Optional[pd.DataFrame]:
    """Load combined orbital + space-weather dataset if it exists."""
    if not os.path.exists(combined_path):
        return None
    df = pd.read_csv(combined_path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def select_features(df: pd.DataFrame, max_missing_frac: float = 0.3) -> List[str]:
    """
    Select features available in df with acceptable missingness.
    Returns list of feature column names.
    """
    candidates = [f for f in ALL_CANDIDATE_FEATURES if f in df.columns]

    # Also add weather features if present
    for f in WEATHER_FEATURES:
        if f in df.columns:
            candidates.append(f)

    # Drop features with too many missing values
    selected = []
    for col in candidates:
        missing_frac = df[col].isna().mean()
        if missing_frac <= max_missing_frac:
            selected.append(col)
        else:
            print(f"[ml_engine] Excluding {col}: {missing_frac:.1%} missing")

    return selected


def prepare_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.Index]:
    """
    Prepare feature matrix: select columns, drop rows with any NaN.
    Returns (feature_df, valid_index).
    """
    X = df[feature_cols].copy()
    valid_mask = X.notna().all(axis=1)
    X_clean = X[valid_mask]
    return X_clean, df.index[valid_mask]


def statistical_baseline(df: pd.DataFrame, feature_cols: List[str]) -> pd.Series:
    """
    Simple statistical baseline: Z-score based flagging.
    Returns a boolean series True where any feature is >3 sigma from median.
    Uses median/MAD for robustness.
    """
    flags = pd.Series(False, index=df.index)
    for col in feature_cols:
        col_data = df[col].dropna()
        if len(col_data) < 10:
            continue
        median = col_data.median()
        mad = (col_data - median).abs().median()
        if mad == 0:
            continue
        modified_z = 0.6745 * (df[col] - median) / mad
        flags = flags | (modified_z.abs() > 3.5)
    return flags


def train_isolation_forest(
    features_path: str = "data/processed/iss_historical_features.csv",
    combined_path: str = COMBINED_PATH,
    contamination: float = 0.05,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Optional[Dict]:
    """
    Train Isolation Forest on available data.
    Uses combined dataset if available, falls back to features-only.
    Implements chronological train/holdout split.
    Returns dict with model, metadata, results.
    """
    # Load data: prefer combined
    df = load_training_data(combined_path)
    if df is None:
        if os.path.exists(features_path):
            df = pd.read_csv(features_path, parse_dates=["timestamp"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            print("[ml_engine] Using features-only dataset (no weather merge)")
        else:
            print("[ml_engine] No training data available.")
            return None

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Drop first row (NaN change features)
    df = df.iloc[1:].reset_index(drop=True)

    # Select features
    feature_cols = select_features(df)
    if len(feature_cols) < 3:
        print(f"[ml_engine] Too few usable features: {feature_cols}")
        return None

    print(f"[ml_engine] Training features: {feature_cols}")
    print(f"[ml_engine] Total records: {len(df)}")

    # Prepare features
    X_df, valid_idx = prepare_features(df, feature_cols)
    df_valid = df.loc[valid_idx].copy()

    if len(X_df) < 20:
        print(f"[ml_engine] Too few clean records ({len(X_df)}) for training.")
        return None

    # Chronological split: 80% train, 20% holdout
    split_point = int(len(X_df) * 0.80)
    X_train = X_df.iloc[:split_point]
    X_hold  = X_df.iloc[split_point:]
    df_train = df_valid.iloc[:split_point]
    df_hold  = df_valid.iloc[split_point:]

    print(f"[ml_engine] Train records: {len(X_train)}, Holdout: {len(X_hold)}")

    # Pipeline: scaler + IsolationForest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train.values)

    # Score full dataset
    all_scores = pipeline.decision_function(X_df.values)
    all_preds  = pipeline.predict(X_df.values)  # -1=anomaly, 1=normal

    df_valid = df_valid.copy()
    df_valid["anomaly_score"] = all_scores
    df_valid["anomaly_flag"] = (all_preds == -1).astype(int)
    df_valid["split"] = "train"
    df_valid.iloc[split_point:, df_valid.columns.get_loc("split")] = "holdout"

    # Statistical baseline comparison
    baseline_flags = statistical_baseline(df_valid, feature_cols)
    df_valid["baseline_flag"] = baseline_flags.astype(int)

    # Count candidate anomalies
    n_train_anomalies = (df_valid[df_valid["split"] == "train"]["anomaly_flag"] == 1).sum()
    n_hold_anomalies  = (df_valid[df_valid["split"] == "holdout"]["anomaly_flag"] == 1).sum()
    n_baseline = baseline_flags.sum()

    print(f"[ml_engine] Anomaly candidates — Train: {n_train_anomalies}, Holdout: {n_hold_anomalies}")
    print(f"[ml_engine] Statistical baseline candidates: {n_baseline}")

    # Save candidates
    candidates = df_valid[df_valid["anomaly_flag"] == 1].copy()
    candidates = candidates.sort_values("anomaly_score")  # most anomalous first

    os.makedirs("data/processed", exist_ok=True)
    candidates.to_csv(CANDIDATES_PATH, index=False)
    print(f"[ml_engine] Candidates saved to {CANDIDATES_PATH}")

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    # Save metadata
    metadata = {
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "IsolationForest",
        "n_estimators": n_estimators,
        "contamination": contamination,
        "random_state": random_state,
        "feature_names": feature_cols,
        "n_training_records": int(len(X_train)),
        "n_holdout_records": int(len(X_hold)),
        "n_total_scored": int(len(df_valid)),
        "n_train_anomalies": int(n_train_anomalies),
        "n_hold_anomalies": int(n_hold_anomalies),
        "n_baseline_anomalies": int(n_baseline),
        "data_date_range": {
            "start": str(df_valid["timestamp"].min()),
            "end": str(df_valid["timestamp"].max()),
        },
        "limitations": [
            "Unsupervised model — no labeled ground truth available.",
            "Anomaly scores indicate statistical deviation, not spacecraft faults.",
            "Model trained on orbital estimation data (TLE), not telemetry.",
            "Space-weather features are daily averages, not epoch-exact measurements.",
            "Early ISS assembly period (1998-1999) includes planned manoeuvres.",
        ],
    }

    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[ml_engine] Model saved to {MODEL_PATH}")
    print(f"[ml_engine] Metadata saved to {META_PATH}")

    return {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "df_results": df_valid,
        "candidates": candidates,
        "metadata": metadata,
    }


def load_model() -> Optional[Tuple[Pipeline, List[str], Dict]]:
    """
    Load a saved Isolation Forest pipeline and metadata.
    Returns (pipeline, feature_names, metadata) or None.
    """
    if not os.path.exists(MODEL_PATH):
        return None

    pipeline = joblib.load(MODEL_PATH)

    metadata = {}
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            metadata = json.load(f)

    feature_cols = metadata.get("feature_names", [])
    return pipeline, feature_cols, metadata


def score_new_records(
    df_new: pd.DataFrame,
    pipeline: Pipeline,
    feature_cols: List[str],
) -> pd.DataFrame:
    """
    Apply a saved model to new records.
    Returns df_new with anomaly_score and anomaly_flag columns appended.
    """
    df = df_new.copy()
    available = [c for c in feature_cols if c in df.columns]
    if len(available) < len(feature_cols):
        missing = set(feature_cols) - set(available)
        print(f"[ml_engine] Warning: missing features for scoring: {missing}")

    X = df[available].dropna()
    if len(X) == 0:
        df["anomaly_score"] = np.nan
        df["anomaly_flag"] = np.nan
        return df

    scores = pipeline.decision_function(X.values)
    preds = pipeline.predict(X.values)

    df.loc[X.index, "anomaly_score"] = scores
    df.loc[X.index, "anomaly_flag"] = (preds == -1).astype(int)

    return df


def load_candidates() -> Optional[pd.DataFrame]:
    """Load saved anomaly candidate results."""
    if not os.path.exists(CANDIDATES_PATH):
        return None
    df = pd.read_csv(CANDIDATES_PATH, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


if __name__ == "__main__":
    result = train_isolation_forest()
    if result:
        print("\nTop candidates:")
        print(result["candidates"][["timestamp", "altitude_km", "anomaly_score"]].head(10))
