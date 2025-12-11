# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\serving\dashboard_prep.py
"""
Helpers to aggregate data for dashboards (aggregations, heatmaps).
"""
import pandas as pd
from pathlib import Path

def aggregate_node(node_dir: str):
    p = Path(node_dir)
    df = pd.read_csv(p / "data.csv")
    summary = df.groupby(pd.to_datetime(df["timestamp"]).dt.date).agg({
        "pm2_5": ["mean", "max"],
        "heart_rate": "mean",
        "label_risk": "sum"
    })
    summary.columns = ["_".join(c) for c in summary.columns]
    return summary.reset_index()

def aggregate_all(data_root: str = "./data"):
    p = Path(data_root)
    summaries = {}
    if not p.exists():
        return summaries
    for node in [d for d in p.iterdir() if d.is_dir()]:
        summaries[node.name] = aggregate_node(str(node))
    return summaries