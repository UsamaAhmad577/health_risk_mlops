# filepath: c:\Users\Usama\Desktop\health_risk_mlops\pipelines\data_pipeline.py
"""
Simple data pipeline: simulate nodes producing CSVs and write to data/<node>
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "data"

def simulate_node_data(node_id: str, n=100):
    timestamps = pd.date_range("2025-01-01", periods=n, freq="H")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "heart_rate": np.random.normal(70, 10, size=n).astype(int),
        "respiration": np.random.normal(16, 2, size=n),
        "pm2_5": np.abs(np.random.normal(12, 8, size=n)),
        "temperature": np.random.normal(20, 5, size=n),
        "label_risk": np.random.choice([0, 1], size=n, p=[0.95, 0.05])
    })
    node_dir = DATA_DIR / node_id
    node_dir.mkdir(parents=True, exist_ok=True)
    file_path = node_dir / "data.csv"
    df.to_csv(file_path, index=False)
    return file_path

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for i in range(3):
        p = simulate_node_data(f"node_{i+1}", n=500)
        print("Wrote:", p)