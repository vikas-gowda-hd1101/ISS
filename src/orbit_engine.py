"""
Orbit Engine Module
===================
Handles all orbital mechanics using Skyfield + SGP4:
- Fetching current ISS TLE from CelesTrak
- Propagating ISS position (current and historical)
- Computing ground-station visibility passes
- Loading historical TLE file and building orbital datasets
"""

import os
import json
import math
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Tuple

# Skyfield imports
from skyfield.api import load, EarthSatellite, Topos, wgs84
from skyfield.timelib import Time

# ---------------------------------------------------------------------------
# Constants & Robust Absolute Path Resolution
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
CELESTRAK_STATIONS_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
WHERETHEISS_TLE_URL = "https://api.wheretheiss.at/v1/satellites/25544/tles"
ISS_NORAD_ID = 25544

CURRENT_TLE_PATH = str(BASE_DIR / "data" / "raw" / "historical_tle" / "current_tle" / "iss_current.tle")
FALLBACK_TLE_PATH = str(BASE_DIR / "data" / "iss_tle.txt")
HISTORICAL_TLE_PATH = str(BASE_DIR / "data" / "raw" / "historical_tle" / "iss_historical_tle.txt")
HISTORICAL_ORBIT_PATH = str(BASE_DIR / "data" / "processed" / "iss_historical_orbit.csv")
HISTORICAL_FEATURES_PATH = str(BASE_DIR / "data" / "processed" / "iss_historical_features.csv")


# ---------------------------------------------------------------------------
# TLE Fetching
# ---------------------------------------------------------------------------

def fetch_current_tle(save_path: str = CURRENT_TLE_PATH, timeout: int = 6) -> Optional[Tuple[str, str, str]]:
    """
    Fetch the current ISS TLE from authoritative sources:
    1. CelesTrak GP API (NORAD 25544)
    2. CelesTrak Space Stations list
    3. WhereTheISS.at REST API
    Saves the TLE to disk with a retrieval timestamp.
    """
    headers = {"User-Agent": "ISSOrientationIntel/1.0 (Aerospace Dashboard)"}
    
    # 1. Primary: CelesTrak Direct GP
    try:
        resp = requests.get(CELESTRAK_GP_URL, headers=headers, timeout=timeout)
        if resp.status_code == 200 and "1 25544" in resp.text:
            lines = [l.strip() for l in resp.text.strip().splitlines() if l.strip()]
            name, line1, line2 = None, None, None
            for i, line in enumerate(lines):
                if line.startswith("1 25544"):
                    line1 = line
                    if i + 1 < len(lines) and lines[i+1].startswith("2 25544"):
                        line2 = lines[i+1]
                    if i > 0:
                        name = lines[i-1]
                    break
            if line1 and line2:
                name = name or "ISS (ZARYA)"
                _save_tle(save_path, name, line1, line2, CELESTRAK_GP_URL)
                return name, line1, line2
    except Exception:
        pass

    # 2. Secondary: WhereTheISS.at TLE
    try:
        resp = requests.get(WHERETHEISS_TLE_URL, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            line1 = data.get("line1", "").strip()
            line2 = data.get("line2", "").strip()
            name = data.get("header", "ISS (ZARYA)").strip()
            if line1.startswith("1 25544") and line2.startswith("2 25544"):
                _save_tle(save_path, name, line1, line2, WHERETHEISS_TLE_URL)
                return name, line1, line2
    except Exception:
        pass

    # 3. Tertiary: CelesTrak Space Stations group
    try:
        resp = requests.get(CELESTRAK_STATIONS_URL, headers=headers, timeout=timeout)
        if resp.status_code == 200 and "1 25544" in resp.text:
            lines = [l.strip() for l in resp.text.strip().splitlines() if l.strip()]
            for i, line in enumerate(lines):
                if line.startswith("1 25544") and i + 1 < len(lines) and lines[i+1].startswith("2 25544"):
                    name = lines[i-1] if i > 0 else "ISS (ZARYA)"
                    _save_tle(save_path, name, line, lines[i+1], CELESTRAK_STATIONS_URL)
                    return name, line, lines[i+1]
    except Exception:
        pass

    return None


def _save_tle(save_path: str, name: str, line1: str, line2: str, source_url: str):
    """Helper to persist fetched TLE and metadata to disk."""
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(f"{name}\n{line1}\n{line2}\n")
        meta_path = save_path.replace(".tle", "_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "source_url": source_url,
                "name": name,
            }, f, indent=2)
    except Exception:
        pass


def load_tle_from_file(path: str) -> Optional[Tuple[str, str, str]]:
    """Load TLE from a saved file. Returns (name, line1, line2) or None."""
    try:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        if len(lines) >= 2:
            name, line1, line2 = None, None, None
            for i, line in enumerate(lines):
                if line.startswith("1 ") and len(line) >= 69:
                    line1 = line
                    if i + 1 < len(lines) and lines[i+1].startswith("2 "):
                        line2 = lines[i+1]
                    name = lines[i-1] if i > 0 else "ISS (ZARYA)"
                    break
            if line1 and line2:
                return name, line1, line2
    except Exception:
        pass
    return None


def get_current_tle() -> Tuple[Optional[Tuple[str, str, str]], str]:
    """
    Get current ISS TLE with graceful multi-tier fallback:
    1. Fresh network fetch (CelesTrak / WhereTheISS)
    2. Primary cached TLE (data/raw/historical_tle/current_tle/iss_current.tle)
    3. Secondary local reference TLE (data/iss_tle.txt)
    4. Latest available epoch from historical archive (data/raw/historical_tle/iss_historical_tle.txt)
    Returns (tle_tuple, source_description). Never leaves the system without ephemeris.
    """
    # 1. Try network
    result = fetch_current_tle()
    if result:
        return result, "CelesTrak Space-Track GP (Live)"

    # 2. Try primary cached file
    if os.path.exists(CURRENT_TLE_PATH):
        result = load_tle_from_file(CURRENT_TLE_PATH)
        if result:
            meta_path = CURRENT_TLE_PATH.replace(".tle", "_meta.json")
            age_str = ""
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    retrieved = datetime.fromisoformat(meta["retrieved_utc"])
                    age_hours = (datetime.now(timezone.utc) - retrieved).total_seconds() / 3600
                    age_str = f" [{age_hours:.1f}h ago]"
                except Exception:
                    pass
            return result, f"Local Cache ({CURRENT_TLE_PATH}){age_str}"

    # 3. Try fallback local reference
    if os.path.exists(FALLBACK_TLE_PATH):
        result = load_tle_from_file(FALLBACK_TLE_PATH)
        if result:
            return result, f"Local Reference Archive ({FALLBACK_TLE_PATH})"

    # 4. Ultimate fallback: last epoch from historical TLE archive
    if os.path.exists(HISTORICAL_TLE_PATH):
        try:
            with open(HISTORICAL_TLE_PATH, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            if len(lines) >= 2:
                for idx in range(len(lines) - 1, 0, -1):
                    if lines[idx].startswith("2 25544") and lines[idx-1].startswith("1 25544"):
                        return ("ISS (ZARYA)", lines[idx-1], lines[idx]), "Historical Archive Epoch (Offline)"
        except Exception:
            pass

    return None, "Unavailable"


# ---------------------------------------------------------------------------
# Orbit Propagation
# ---------------------------------------------------------------------------

def build_satellite(name: str, line1: str, line2: str) -> EarthSatellite:
    """Create a Skyfield EarthSatellite from TLE lines."""
    ts = load.timescale()
    return EarthSatellite(line1, line2, name, ts)


def get_tle_epoch(sat: EarthSatellite) -> datetime:
    """Return TLE epoch as a UTC datetime."""
    epoch_tt = sat.epoch.tt
    t = sat.epoch.utc_datetime()
    return t


def propagate_position(sat: EarthSatellite, dt: datetime) -> Dict:
    """
    Propagate the satellite to a given UTC datetime.
    Returns dict with lat, lon, alt_km, speed_kmh.
    """
    ts = load.timescale()
    t = ts.from_datetime(dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt)
    geocentric = sat.at(t)
    subpoint = wgs84.subpoint(geocentric)
    velocity = geocentric.velocity.km_per_s
    speed_kmh = float(np.linalg.norm(velocity)) * 3600.0

    return {
        "timestamp": dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt,
        "latitude": float(subpoint.latitude.degrees),
        "longitude": float(subpoint.longitude.degrees),
        "altitude_km": float(subpoint.elevation.km),
        "velocity_kmh": speed_kmh,
    }


def compute_orbit_track(
    sat: EarthSatellite,
    start_dt: datetime,
    duration_minutes: int = 95,
    step_seconds: int = 60,
) -> pd.DataFrame:
    """
    Compute ground track for the orbit.
    Returns DataFrame with timestamp, lat, lon, alt_km, speed_kmh.
    """
    ts = load.timescale()
    records = []
    current = start_dt
    end = start_dt + timedelta(minutes=duration_minutes)

    while current <= end:
        t = ts.from_datetime(current)
        geocentric = sat.at(t)
        subpoint = wgs84.subpoint(geocentric)
        velocity = geocentric.velocity.km_per_s
        speed_kmh = float(np.linalg.norm(velocity)) * 3600.0
        records.append({
            "timestamp": current,
            "latitude": float(subpoint.latitude.degrees),
            "longitude": float(subpoint.longitude.degrees),
            "altitude_km": float(subpoint.elevation.km),
            "velocity_kmh": speed_kmh,
        })
        current += timedelta(seconds=step_seconds)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Historical TLE Processing
# ---------------------------------------------------------------------------

def parse_historical_tle_file(path: str = HISTORICAL_TLE_PATH) -> List[Dict]:
    """
    Parse a multi-TLE file into a list of records.
    Each record contains TLE epoch and all orbital parameters.
    Uses SGP4/Skyfield to propagate position at each TLE's own epoch.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Historical TLE file not found: {path}")

    ts = load.timescale()
    with open(path) as f:
        raw_lines = f.readlines()

    # Collect line pairs (some files have no name line)
    satellites = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i].strip()
        if line.startswith("1 ") and len(line) >= 69:
            line1 = line
            if i + 1 < len(raw_lines):
                line2 = raw_lines[i+1].strip()
                if line2.startswith("2 "):
                    name = raw_lines[i-1].strip() if i > 0 and not raw_lines[i-1].strip().startswith(("1 ", "2 ")) else "ISS (ZARYA)"
                    try:
                        sat = EarthSatellite(line1, line2, name, ts)
                        satellites.append({
                            "sat": sat,
                            "line1": line1,
                            "line2": line2,
                            "name": name,
                        })
                    except Exception as e:
                        pass
                    i += 2
                    continue
        i += 1

    print(f"[orbit_engine] Parsed {len(satellites)} TLE records from {path}")

    records = []
    for entry in satellites:
        sat = entry["sat"]

        # Filter to ISS NORAD ID
        try:
            norad = int(sat.model.satnum)
            if norad != ISS_NORAD_ID:
                continue
        except Exception:
            continue

        try:
            epoch_dt = sat.epoch.utc_datetime()
            geocentric = sat.at(sat.epoch)
            subpoint = wgs84.subpoint(geocentric)
            velocity = geocentric.velocity.km_per_s
            speed_kmh = float(np.linalg.norm(velocity)) * 3600.0

            model = sat.model
            inclination = math.degrees(model.inclo)
            eccentricity = model.ecco
            mean_motion = model.no_kozai * 1440.0 / (2.0 * math.pi)
            bstar = model.bstar

            records.append({
                "timestamp": epoch_dt,
                "latitude": float(subpoint.latitude.degrees),
                "longitude": float(subpoint.longitude.degrees),
                "altitude_km": float(subpoint.elevation.km),
                "velocity_kmh": speed_kmh,
                "inclination_deg": inclination,
                "eccentricity": eccentricity,
                "mean_motion_rev_day": mean_motion,
                "bstar": bstar,
                "tle_line1": entry["line1"],
                "tle_line2": entry["line2"],
            })
        except Exception as e:
            continue

    print(f"[orbit_engine] Built {len(records)} ISS orbital records")
    return records


def build_historical_orbit_csv(
    tle_path: str = HISTORICAL_TLE_PATH,
    output_path: str = HISTORICAL_ORBIT_PATH,
) -> pd.DataFrame:
    """
    Parse historical TLE file and produce one row per TLE epoch.
    Deduplicates by timestamp, sorts chronologically, saves CSV.
    """
    records = parse_historical_tle_file(tle_path)
    df = pd.DataFrame(records)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Validate altitude range: ISS was between ~150-450 km in this era
    n_before = len(df)
    # Keep rows with physically plausible altitudes (100-500 km)
    df = df[(df["altitude_km"] > 100) & (df["altitude_km"] < 500)]
    n_after = len(df)
    if n_before != n_after:
        print(f"[orbit_engine] Removed {n_before - n_after} records with implausible altitudes")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[orbit_engine] Saved {len(df)} records to {output_path}")
    print(f"[orbit_engine] Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def build_historical_features(
    orbit_path: str = HISTORICAL_ORBIT_PATH,
    output_path: str = HISTORICAL_FEATURES_PATH,
) -> pd.DataFrame:
    """
    Compute inter-TLE change features.
    Changes are normalized by elapsed time to handle irregular intervals.
    """
    df = pd.read_csv(orbit_path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Compute time gap in days
    df["time_gap_days"] = df["timestamp"].diff().dt.total_seconds() / 86400.0

    # Absolute changes
    for col in ["altitude_km", "velocity_kmh", "inclination_deg",
                "eccentricity", "mean_motion_rev_day", "bstar"]:
        df[f"{col.split('_')[0]}_change"] = df[col].diff()

    # Rename for clarity
    rename_map = {
        "altitude_change": "altitude_change_km",
        "velocity_change": "speed_change_kmh",
        "inclination_change": "inclination_change_deg",
        "eccentricity_change": "eccentricity_change",
        "mean_change": "mean_motion_change",
        "bstar_change": "bstar_change",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Rate-normalized features (change per day)
    # Guard against division by zero (identical timestamps)
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = df["time_gap_days"].replace(0, np.nan)
        df["altitude_rate_km_day"] = df["altitude_change_km"] / gap
        df["speed_rate_kmh_day"] = df["speed_change_kmh"] / gap
        df["inclination_rate_deg_day"] = df["inclination_change_deg"] / gap

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[orbit_engine] Features saved to {output_path}")
    return df


# ---------------------------------------------------------------------------
# Ground-Station Visibility
# ---------------------------------------------------------------------------

GROUND_STATIONS = {
    "Bengaluru": {
        "lat": 12.9716,
        "lon": 77.5946,
        "elevation_m": 920,
        "description": "Bengaluru (Bangalore), India",
    },
    "Houston (JSC)": {
        "lat": 29.5597,
        "lon": -95.0890,
        "elevation_m": 19,
        "description": "NASA Johnson Space Center, Houston TX",
    },
    "Moscow (TsUP)": {
        "lat": 55.7522,
        "lon": 37.6156,
        "elevation_m": 156,
        "description": "Mission Control Center, Korolyov, Russia",
    },
}


def calculate_visibility_passes(
    sat: EarthSatellite,
    station: object = "Bengaluru",
    start_dt: Optional[datetime] = None,
    duration_hours: int = 24,
    min_elevation_deg: float = 10.0,
    time_step_seconds: int = 10,
) -> pd.DataFrame:
    """
    Calculate ISS geometric visibility windows above a ground station.
    Accepts station name (string in GROUND_STATIONS) or a station dictionary with
    keys: lat, lon, elevation_m, and optional name/description.

    Returns DataFrame with columns:
    rise_time, set_time, duration_min, max_elevation_deg,
    az_at_rise_deg, az_at_max_deg, az_at_set_deg.
    """
    if isinstance(station, dict):
        station_info = station
        station_name = station.get("name", "Custom Station")
    elif isinstance(station, str) and station in GROUND_STATIONS:
        station_info = GROUND_STATIONS[station]
        station_name = station
    else:
        raise ValueError(f"Unknown station: {station}. Available presets: {list(GROUND_STATIONS.keys())}")

    if start_dt is None:
        start_dt = datetime.now(timezone.utc)

    ts = load.timescale()
    station_loc = wgs84.latlon(
        float(station_info["lat"]),
        float(station_info["lon"]),
        elevation_m=float(station_info.get("elevation_m", 0.0)),
    )

    end_dt = start_dt + timedelta(hours=duration_hours)

    # Scan over time
    current = start_dt
    step = timedelta(seconds=time_step_seconds)
    end = end_dt

    passes = []
    in_pass = False
    rise_time = None
    max_el = 0.0
    az_rise = 0.0
    az_max = 0.0
    elevations = []

    while current <= end:
        t = ts.from_datetime(current)
        difference = sat - station_loc
        topocentric = difference.at(t)
        alt, az, distance = topocentric.altaz()
        el_deg = alt.degrees
        az_deg = az.degrees

        if el_deg >= min_elevation_deg:
            if not in_pass:
                in_pass = True
                rise_time = current
                az_rise = az_deg
            max_el = max(max_el, el_deg)
            if el_deg == max_el:
                az_max = az_deg
            elevations.append((current, el_deg, az_deg))
        else:
            if in_pass:
                # Pass ended
                set_time = current
                duration_min = (set_time - rise_time).total_seconds() / 60.0

                # Find true max elevation point
                if elevations:
                    best = max(elevations, key=lambda x: x[1])
                    max_time_actual = best[0]
                    max_el_actual = best[1]
                    az_max_actual = best[2]
                    az_set = az_deg
                else:
                    max_time_actual = rise_time
                    max_el_actual = max_el
                    az_max_actual = az_max
                    az_set = az_deg

                passes.append({
                    "station": station_name,
                    "rise_time_utc": rise_time,
                    "max_time_utc": max_time_actual,
                    "set_time_utc": set_time,
                    "duration_min": round(duration_min, 2),
                    "max_elevation_deg": round(max_el_actual, 1),
                    "az_at_rise_deg": round(az_rise, 1),
                    "az_at_max_deg": round(az_max_actual, 1),
                    "az_at_set_deg": round(az_set, 1),
                })

                in_pass = False
                max_el = 0.0
                elevations = []

        current += step

    # Handle pass in progress at end
    if in_pass and elevations:
        set_time = current
        duration_min = (set_time - rise_time).total_seconds() / 60.0
        best = max(elevations, key=lambda x: x[1])
        passes.append({
            "station": station_name,
            "rise_time_utc": rise_time,
            "max_time_utc": best[0],
            "set_time_utc": set_time,
            "duration_min": round(duration_min, 2),
            "max_elevation_deg": round(best[1], 1),
            "az_at_rise_deg": round(az_rise, 1),
            "az_at_max_deg": round(best[2], 1),
            "az_at_set_deg": round(az_deg, 1),
        })

    return pd.DataFrame(passes)


def compute_elevation_profile(
    sat: EarthSatellite,
    station: object,
    rise_time: datetime,
    set_time: datetime,
    step_seconds: int = 20,
) -> pd.DataFrame:
    """
    Compute detailed elevation/azimuth profile for a single pass.
    Accepts station name (string in GROUND_STATIONS) or a station dictionary.
    """
    if isinstance(station, dict):
        station_info = station
    elif isinstance(station, str) and station in GROUND_STATIONS:
        station_info = GROUND_STATIONS[station]
    else:
        raise ValueError(f"Unknown station: {station}")

    ts = load.timescale()
    station_loc = wgs84.latlon(
        float(station_info["lat"]),
        float(station_info["lon"]),
        elevation_m=float(station_info.get("elevation_m", 0.0)),
    )

    records = []
    current = rise_time - timedelta(seconds=60)
    end = set_time + timedelta(seconds=60)
    step = timedelta(seconds=step_seconds)

    while current <= end:
        t = ts.from_datetime(current)
        difference = sat - station_loc
        topocentric = difference.at(t)
        alt, az, dist = topocentric.altaz()
        records.append({
            "time_utc": current,
            "elevation_deg": round(alt.degrees, 2),
            "azimuth_deg": round(az.degrees, 2),
            "range_km": round(dist.km, 1),
        })
        current += step

    return pd.DataFrame(records)

    records = []
    current = rise_time - timedelta(seconds=60)
    end = set_time + timedelta(seconds=60)
    step = timedelta(seconds=step_seconds)

    while current <= end:
        t = ts.from_datetime(current)
        difference = sat - station
        topocentric = difference.at(t)
        alt, az, dist = topocentric.altaz()
        records.append({
            "time_utc": current,
            "elevation_deg": round(alt.degrees, 2),
            "azimuth_deg": round(az.degrees, 2),
            "range_km": round(dist.km, 1),
        })
        current += step

    return pd.DataFrame(records)


if __name__ == "__main__":
    # Quick self-test
    result = build_historical_orbit_csv()
    print(result[["timestamp", "altitude_km", "inclination_deg"]].head())
