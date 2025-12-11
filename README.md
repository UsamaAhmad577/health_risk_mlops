# filepath: c:\Users\Usama\Desktop\health_risk_mlops\README.md
# Health Risk MLOps (Federated Learning)

Minimal scaffold for an end-to-end MLOps system using federated learning.
Contains:
- data ingestion simulation
- federated training (Flower placeholders)
- model definition and training utilities
- FastAPI serving and simple monitoring utilities
- CI/CD and k8s manifest examples

Quick run (dev):
1. Create virtualenv and install: `pip install -r requirements.txt`
2. Start API: `uvicorn src.serving.api:app --reload`
3. See /health and /predict endpoints.