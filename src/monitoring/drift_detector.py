# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\monitoring\drift_detector.py
"""
Compute simple PSI (Population Stability Index) per numeric column between baseline and current.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict

def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    expected_perc = np.histogram(expected, bins=breakpoints)[0] / expected.size
    actual_perc = np.histogram(actual, bins=breakpoints)[0] / actual.size
    expected_perc = np.where(expected_perc == 0, 1e-6, expected_perc)
    actual_perc = np.where(actual_perc == 0, 1e-6, actual_perc)
    return float(np.sum((expected_perc - actual_perc) * np.log(expected_perc / actual_perc)))

def compute_psi_for_folder(data_folder: str) -> Dict[str, float]:
    p = Path(data_folder)
    node_dirs = [d for d in p.iterdir() if d.is_dir()] if p.exists() else []
    psi_report = {}
    numeric_cols = ["heart_rate", "respiration", "pm2_5", "temperature"]
    if not node_dirs:
        return {}
    baseline_df = pd.concat([pd.read_csv(node_dirs[0]/"data.csv")], ignore_index=True)
    for node in node_dirs[1:]:
        current_df = pd.read_csv(node/"data.csv")
        for col in numeric_cols:
            try:
                val = psi(baseline_df[col].dropna().values, current_df[col].dropna().values)
            except Exception:
                val = float("nan")
            psi_report[f"{node.name}.{col}"] = float(val)
    return psi_report