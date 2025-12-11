# filepath: c:\Users\Usama\Desktop\health_risk_mlops\pipelines\fl_train_pipeline.py
"""
Lightweight federated training pipeline using Flower (flwr).
This script demonstrates starting a server and local clients for testing.
"""
import threading
import time
import flwr as fl
from pathlib import Path

ROOT = Path(__file__).parents[1]

def start_server():
    strategy = fl.server.strategy.FedAvg(min_available_clients=2)
    fl.server.start_server(server_address="127.0.0.1:8080", config=fl.server.ServerConfig(num_rounds=3), strategy=strategy)

def start_client(client_id: int):
    from src.model.federated_client import FlowerClient
    client = FlowerClient(client_id=str(client_id))
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)

if __name__ == "__main__":
    t = threading.Thread(target=start_server, daemon=True)
    t.start()
    time.sleep(1)
    for cid in [1,2]:
        threading.Thread(target=start_client, args=(cid,), daemon=True).start()
    time.sleep(30)