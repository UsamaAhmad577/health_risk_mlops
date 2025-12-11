# src/model/federated_client.py (UPDATED MODEL ARCHITECTURE)

import flwr as fl
import torch
import torch.nn as nn
from flwr.common import Scalar
from flwr.client import NumPyClient
from collections import OrderedDict
from typing import Dict, Tuple, Optional
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# 🛑 FIX: Import List from typing 🛑
from typing import Dict, Tuple, Optional, List
# --- 1. Model Definition (UPDATED TO MLP) ---
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: 4 features 
        self.fc1 = nn.Linear(4, 32)  # First hidden layer: 4 -> 32 nodes
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)  # Output layer: 32 -> 1 node (for regression)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# --- 2. Utility Functions (Unchanged) ---
def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Sets the PyTorch model parameters from a list of NumPy arrays."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)

def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Returns the PyTorch model parameters as a list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def train(model, trainloader, epochs: int):
    """Train the model on the client's local data."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    for _ in range(epochs):
        for X, y in trainloader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

def test(model, testloader):
    """Evaluate the model on the client's local data."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.MSELoss()
    total_loss = 0.0
    
    with torch.no_grad():
        for X, y in testloader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = criterion(outputs, y)
            total_loss += loss.item() * X.size(0)

    num_examples = len(testloader.dataset)
    avg_loss = total_loss / num_examples
    return avg_loss, num_examples

# --- 3. Data Loading ---
def load_data(node_id: int):
    """Load local data for a specific client node."""
    try:
        # Load the data file corresponding to the node ID
        data = pd.read_csv(f"data/node_{node_id}/data.csv", header=0)
        
        if 'timestamp' in data.columns:
            data = data.drop(columns=['timestamp'])
            
        X = data.iloc[:, :-1].values.astype(np.float32) 
        y = data.iloc[:, -1:].values.astype(np.float32) 

        # Scaling
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        # Split into train and test sets (80/20 split)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        trainloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
            batch_size=32, shuffle=True
        )
        testloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
            batch_size=32, shuffle=False
        )

        return trainloader, testloader
        
    except FileNotFoundError:
        sys.exit(f"Error: Data for node_{node_id} not found.")


# --- 4. Flower Client (Unchanged) ---
class HealthRiskClient(NumPyClient):
    def __init__(self, model, trainloader, testloader):
        self.model = model
        self.trainloader = trainloader
        self.testloader = testloader

    def get_parameters(self, config: Dict[str, Scalar]) -> List[np.ndarray]:
        return get_parameters(self.model)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, Scalar]) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        train(self.model, self.trainloader, epochs=1) # Train for 1 local epoch
        return get_parameters(self.model), len(self.trainloader.dataset), {}

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, Scalar]) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        loss, num_examples = test(self.model, self.testloader)
        return loss, num_examples, {"client_loss": loss}


# --- 5. Main Execution ---
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python federated_client.py <node_id>")
        sys.exit(1)

    NODE_ID = int(sys.argv[1])
    
    trainloader, testloader = load_data(NODE_ID)
    model = SimpleModel()
    
    fl.client.start_client(
        server_address="127.0.0.1:8081", # Standard address
        client=HealthRiskClient(model, trainloader, testloader).to_client(),
    )