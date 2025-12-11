# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\data\ingestion.py
"""
Ingestion helpers for node-local data. Provide a simple loader for client training.
"""
from pathlib import Path
import pandas as pd
from typing import List

def list_node_files(node_dir: str):
    p = Path(node_dir)
    return list(p.glob("*.csv"))

def load_node_data(node_dir: str):
    files = list_node_files(node_dir)
    dfs = [pd.read_csv(f) for f in files]
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()