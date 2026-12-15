"""
Bootstrap script — run data pipeline and train ML model.
Run once before starting the Streamlit app.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("ISS ORBIT INTELLIGENCE — DATA PIPELINE BOOTSTRAP")
print("=" * 60)

from src.data_pipeline import run_full_pipeline, get_pipeline_status
from src.ml_engine import train_isolation_forest

print("\n[1/2] Running data pipeline...")
status = run_full_pipeline(force_reprocess=False)
for step, msg in status.items():
    print(f"  {step}: {msg}")

print("\n[2/2] Training Isolation Forest model...")
result = train_isolation_forest()
if result:
    meta = result["metadata"]
    print(f"  Model trained on {meta['n_training_records']} records")
    print(f"  Anomaly candidates: {meta['n_train_anomalies']} (train), {meta['n_hold_anomalies']} (holdout)")
else:
    print("  Model training skipped — insufficient data.")

print("\n[STATUS] Final file inventory:")
file_status = get_pipeline_status()
for label, msg in file_status.items():
    print(f"  {label}: {msg}")

print("\nBootstrap complete. Run: streamlit run app.py")
