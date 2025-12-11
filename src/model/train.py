# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\model\train.py
"""
Local training script for development and unit tests.
"""
from src.data.ingestion import load_node_data
from src.data.processor import preprocess, split
from src.model.model_def import build_model, save_model
from pathlib import Path

def train_local(data_path: str, model_out: str):
    df = load_node_data(data_path)
    X, y = preprocess(df)
    if X.shape[0] == 0:
        raise ValueError("No data to train on")
    X_train, X_val, y_train, y_val = split(X, y)
    model = build_model()
    model.fit(X_train, y_train)
    save_model(model, model_out)
    return {"train_samples": len(X_train), "val_samples": len(X_val)}

if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    print(train_local("./data/node_1", "models/model.joblib"))