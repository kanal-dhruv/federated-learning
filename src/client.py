"""
Federated Learning Client Module for Collaborative Network Anomaly Detection.

Encapsulates the local client state and training operations:
- Loads strictly local client network data (zero data pooling).
- Receives global weights from the FedAvg server.
- Trains locally for a configured number of local epochs.
- Transmits strictly parameter updates and sample count back to the coordinator.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RANDOM_SEED
from src.utils import get_logger
from src.model import AnomalyMLP

logger = get_logger("federated_client")


class FederatedClient:
    """
    Simulated independent organization participating in federated training.
    Maintains local data isolation and communicates only model parameters.
    """

    def __init__(
        self,
        client_id: str,
        data_dir: Path = PROCESSED_DATA_DIR,
        seed: int = RANDOM_SEED
    ):
        self.client_id = client_id
        self.data_dir = Path(data_dir)
        self.seed = seed

        # Load ONLY local client dataset
        self.X_train, self.y_train = self._load_local_data()
        self.sample_count = len(self.X_train)
        self.input_dim = self.X_train.shape[1]

        # Initialize local model
        self.model = AnomalyMLP(input_dim=self.input_dim, seed=self.seed)

        logger.info(
            f"Initialized {self.client_id} with {self.sample_count:,} local samples "
            f"({self.input_dim} features)."
        )

    def _load_local_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Loads strictly local client CSV. Never accesses any other client file.
        """
        csv_path = self.data_dir / f"{self.client_id}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Local client file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        exclude_cols = {"target", "raw_label", "difficulty_level"}
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        X = df[feature_cols].to_numpy(dtype=np.float32)
        y = df["target"].to_numpy(dtype=np.float32)
        return X, y

    def set_parameters(self, global_weights: Dict[str, np.ndarray]) -> None:
        """
        Updates the local model with the newly broadcast global model parameters.
        """
        self.model.set_weights(global_weights)

    def get_parameters(self) -> Dict[str, np.ndarray]:
        """
        Extracts updated local model weights to transmit to the server.
        """
        return self.model.get_weights()

    def get_sample_count(self) -> int:
        """
        Returns number of local training samples for FedAvg weighting.
        """
        return self.sample_count

    def train(
        self,
        local_epochs: int = 2,
        batch_size: int = 64,
        lr: float = 0.01,
        optimizer: str = "sgd"
    ) -> Dict[str, Any]:
        """
        Executes local training on client's isolated data.

        Args:
            local_epochs: Number of passes over local dataset
            batch_size: Mini-batch size
            lr: Local learning rate
            optimizer: 'sgd' or 'adam'

        Returns:
            Dictionary of training metrics for the round.
        """
        losses = self.model.fit(
            self.X_train,
            self.y_train,
            epochs=local_epochs,
            batch_size=batch_size,
            lr=lr,
            optimizer=optimizer,
            verbose=False
        )

        # Local accuracy on own data
        preds = self.model.predict(self.X_train)
        acc = float(np.mean(preds == self.y_train.astype(int)))

        return {
            "client_id": self.client_id,
            "sample_count": self.sample_count,
            "local_epochs": local_epochs,
            "initial_loss": round(float(losses[0]), 4),
            "final_loss": round(float(losses[-1]), 4),
            "local_accuracy": round(acc, 4)
        }
