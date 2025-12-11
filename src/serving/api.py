# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\serving\api.py
"""
FastAPI serving endpoints for prediction and health checks.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
import os
from src.data.schema import PredictRequest
from src.model.model_def import load_model
import pandas as pd

app = FastAPI(title="Health Risk API")

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
_model = None

@app.on_event("startup")
def load():
    global _model
    if os.path.exists(MODEL_PATH):
        _model = load_model(MODEL_PATH)

@app.get("/")
def root():
    return {"message": "Health Risk API", "health": "/health", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": bool(_model)}

@app.get("/favicon.ico")
def favicon():
    # return 204 No Content for favicon requests
    return Response(status_code=204)

@app.post("/predict")
def predict(req: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    records = [r.dict() for r in req.records]
    df = pd.DataFrame(records)
    features = ["heart_rate", "respiration", "pm2_5", "temperature"]
    X = df[features].astype(float)
    preds = _model.predict_proba(X)[:,1] if hasattr(_model, "predict_proba") else _model.predict(X)
    return {"predictions": preds.tolist()}