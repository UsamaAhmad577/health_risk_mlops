# filepath: c:\Users\Usama\Desktop\health_risk_mlops\src\data\schema.py
"""
Pydantic schemas for API and data objects.
"""
from pydantic import BaseModel
from typing import List
from datetime import datetime

class SensorRecord(BaseModel):
    timestamp: datetime
    heart_rate: int
    respiration: float
    pm2_5: float
    temperature: float

class PredictRequest(BaseModel):
    records: List[SensorRecord]