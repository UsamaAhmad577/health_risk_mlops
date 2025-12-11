# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\model\model_def.py
"""
Model definition and utilities (scikit-learn).
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

def build_model(n_estimators=100, random_state=42):
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=1))
    ])
    return clf

def save_model(model, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(path: str):
    return joblib.load(path)