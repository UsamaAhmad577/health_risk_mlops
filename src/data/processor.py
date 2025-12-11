# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\data\processor.py
"""
Simple preprocessing utilities.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = ["heart_rate", "respiration", "pm2_5", "temperature"]

def preprocess(df: pd.DataFrame):
    df = df.copy()
    df = df.dropna(subset=NUMERIC_FEATURES + ["label_risk"])
    X = df[NUMERIC_FEATURES].astype(float)
    y = df["label_risk"].astype(int)
    return X, y

def split(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)