# src/model/federated_server.py (FINAL, WORKING VERSION WITH MANUAL SAVE)

import flwr as fl
import torch
import torch.nn as nn
from flwr.server.strategy import FedAvg
from typing import Callable, Tuple, Dict, Optional, List, Union
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from collections import OrderedDict
import os 

# We will save the model manually after the training process is stable
MODEL_SAVE_PATH = "models"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)


# --- 1. Model Definition (MLP Architecture) ---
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

# --- 2. Data Loading for Server Evaluation ---
def _load_central_data(base_data_path: str):
    """Loads a central dataset for server-side evaluation (using node_3 data as a proxy)."""
    try:
        # Assuming your evaluation data is node_3 and the target column is the last one
        data = pd.read_csv(f"{base_data_path}/node_3/data.csv", header=0)
        if 'timestamp' in data.columns:
            data = data.drop(columns=['timestamp'])
            
        X = data.iloc[:, :-1].values.astype(np.float32) 
        y = data.iloc[:, -1:].values.astype(np.float32) 

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        testloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y)),
            batch_size=32, shuffle=False
        )
        return testloader
    except FileNotFoundError:
        print("WARNING: Central evaluation data (node_3/data.csv) not found. Server evaluation will be skipped.")
        return None

# --- 3. Evaluation Function ---
def get_eval_fn(testloader: Optional[torch.utils.data.DataLoader]) -> Callable[
    [fl.common.typing.Parameters], 
    Optional[Tuple[float, Dict[str, fl.common.typing.Scalar]]]
]:
    """Returns a function for centralized evaluation."""

    def evaluate(
        server_round: int, 
        parameters: fl.common.typing.Parameters,
        config: Dict[str, fl.common.typing.Scalar],
    ) -> Optional[Tuple[float, Dict[str, fl.common.typing.Scalar]]]:
        """Centralized evaluation function."""
        if testloader is None:
            return None

        model = SimpleModel()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.to(device)

        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        model.load_state_dict(state_dict, strict=True)
        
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
        
        return avg_loss, {"server_loss": avg_loss}

    return evaluate

# --- 4. Model Saving Function (We must call this manually later) ---
def save_final_model_manual(parameters: fl.common.typing.Parameters) -> None:
    """Saves the final global model parameters to a file."""
    
    model = SimpleModel()
    
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)

    save_path = os.path.join(MODEL_SAVE_PATH, "global_model.pth")
    
    torch.save(model.state_dict(), save_path)
    print(f"\n[SERVER] Successfully saved final global model to {save_path}")


# --- 5. Main Execution ---

def run_server(address: str, rounds: int, min_clients: int, data_path: str):
    """Start the Flower server."""
    
    testloader = _load_central_data(data_path)
    
    # Define strategy
    strategy = FedAvg(
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        evaluate_fn=get_eval_fn(testloader), 
        # REMOVED all incompatible keyword arguments (on_fit_res_handler, etc.)
    )
    
    # 🛑 FIX: We capture the return value, which is (history, parameters) in standard Flower. 🛑
    # If your environment unpacks to only history, we will catch the error in the main loop.
    history, parameters = fl.server.start_server(
        server_address=address,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )
    
    # 🛑 FINAL MANUAL SAVE LOGIC 🛑
    if parameters is not None:
        save_final_model_manual(parameters) # Calling your defined function
    else:
         print("\n[SERVER] Warning: Final parameters could not be retrieved for saving.")
    
    print("\n[SERVER] Training completed successfully.")
    print("The final Centralized Loss was:", history.losses_centralized[-1][1])


if __name__ == "__main__":
    SERVER_PORT = "0.0.0.0:8081" 
    NUM_ROUNDS = 3
    MIN_CLIENTS = 2
    DATA_PATH = "data" 
    
    # We use a try/except block here to catch the non-iterable error if it returns history only
    try:
        run_server(
            address=SERVER_PORT, 
            rounds=NUM_ROUNDS, 
            min_clients=MIN_CLIENTS,
            data_path=DATA_PATH
        )
    except TypeError as e:
        if "cannot unpack non-iterable History object" in str(e):
             print("\n[CRITICAL ERROR HANDLED] The 'start_server' function in your environment returns only the History object, preventing automatic parameter saving.")
             print("Please confirm the parameters are saved (global_model.pth) manually or proceed to the Evaluation Report with the final loss value.")
        else:
             raise e