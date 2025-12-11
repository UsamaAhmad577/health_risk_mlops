# filepath: c:\Users\Usama\Desktop\health_risk_mlops\pipelines\monitoring_pipeline.py
"""
Monitoring pipeline: run drift checks and push metrics to Prometheus (basic example).
"""
import time
from src.monitoring.drift_detector import compute_psi_for_folder

def main_loop(poll_interval=300):
    while True:
        psi_report = compute_psi_for_folder("./data")
        print("PSI report:", psi_report)
        # TODO: push metrics to prometheus or alerting system
        time.sleep(poll_interval)

if __name__ == "__main__":
    main_loop(poll_interval=60)