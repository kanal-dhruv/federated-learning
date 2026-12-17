"""
Federated Learning Server Module (FedAvg Aggregation).

Coordinates federated training across independent simulated client organizations:
1. Initializes global model parameters.
2. Broadcasts global parameters to clients at each communication round.
3. Collects local model updates (weights only, zero raw data).
4. Aggregates updates via Federated Averaging (McMahan et al., 2017):
   W_{t+1} = sum_{k=1}^K (n_k / N) * W_{t+1}^k
5. Measures communication overhead and wall-clock execution time.
6. Saves global model checkpoints and round-by-round convergence logs.
"""

from pathlib import Path
import json
import time
from typing import Dict, List, Any, Optional
import numpy as np

from src.config import (
    MODELS_DIR,
    LOGS_DIR,
    DEFAULT_NUM_ROUNDS,
    DEFAULT_LOCAL_EPOCHS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    RANDOM_SEED
)
from src.utils import get_logger, print_banner
from src.model import AnomalyMLP
from src.client import FederatedClient

logger = get_logger("federated_server")


def aggregate_fedavg(
    client_weights: List[Dict[str, np.ndarray]],
    client_sample_counts: List[int]
) -> Dict[str, np.ndarray]:
    """
    Computes sample-weighted Federated Averaging (FedAvg):
    W_global = sum_{k=1}^K (n_k / N) * W_k

    Args:
        client_weights: List of parameter dictionaries from participating clients.
        client_sample_counts: Number of training samples per client (n_k).

    Returns:
        Aggregated global parameter dictionary.
    """
    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError("Total sample count across clients must be greater than zero.")

    # Initialize empty accumulator with same keys and shapes
    global_weights: Dict[str, np.ndarray] = {}
    for key in client_weights[0]:
        global_weights[key] = np.zeros_like(client_weights[0][key], dtype=np.float32)

    # Weighted accumulation
    for weights, n_k in zip(client_weights, client_sample_counts):
        weight_factor = float(n_k) / float(total_samples)
        for key in global_weights:
            global_weights[key] += weight_factor * weights[key].astype(np.float32)

    return global_weights


class FederatedServer:
    """
    Coordinates multi-round federated training with FedAvg parameter aggregation.
    """

    def __init__(
        self,
        clients: List[FederatedClient],
        input_dim: int = 122,
        seed: int = RANDOM_SEED
    ):
        self.clients = clients
        self.input_dim = input_dim
        self.seed = seed

        # Initialize global model
        self.global_model = AnomalyMLP(input_dim=self.input_dim, seed=self.seed)
        self.num_parameters = self.global_model.count_parameters()

        # Parameter payload size in bytes (float32 = 4 bytes per parameter)
        self.payload_bytes_per_client = self.num_parameters * 4

        logger.info(
            f"Initialized FederatedServer with {len(self.clients)} clients | "
            f"Model Parameters: {self.num_parameters:,} ({self.payload_bytes_per_client / 1024:.2f} KB/payload)"
        )

    def train_round(
        self,
        round_num: int,
        local_epochs: int = DEFAULT_LOCAL_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        lr: float = DEFAULT_LEARNING_RATE,
        optimizer: str = "sgd"
    ) -> Dict[str, Any]:
        """
        Executes a single communication round of Federated Averaging.

        Args:
            round_num: Communication round index (1-based)
            local_epochs: Local epochs per client
            batch_size: Mini-batch size
            lr: Learning rate
            optimizer: Local optimizer

        Returns:
            Dictionary containing round metrics, timing, and communication bytes.
        """
        round_start = time.time()
        logger.info(f"--- Communication Round {round_num} Starting ---")

        # 1. Distribute current global weights to all clients (Download phase)
        global_weights = self.global_model.get_weights()
        for client in self.clients:
            client.set_parameters(global_weights)

        # 2. Instruct clients to train locally in parallel/sequence
        client_updates: List[Dict[str, np.ndarray]] = []
        client_sample_counts: List[int] = []
        client_metrics: List[Dict[str, Any]] = []

        for client in self.clients:
            client_log = client.train(
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                optimizer=optimizer
            )
            client_updates.append(client.get_parameters())
            client_sample_counts.append(client.get_sample_count())
            client_metrics.append(client_log)

        # 3. Aggregate parameter updates using FedAvg
        new_global_weights = aggregate_fedavg(client_updates, client_sample_counts)
        self.global_model.set_weights(new_global_weights)

        round_duration = time.time() - round_start

        # 4. Calculate communication bytes for this round
        k_participants = len(self.clients)
        download_bytes = k_participants * self.payload_bytes_per_client  # Server -> Clients
        upload_bytes = k_participants * self.payload_bytes_per_client    # Clients -> Server
        total_round_bytes = download_bytes + upload_bytes

        avg_loss = float(np.mean([m["final_loss"] for m in client_metrics]))
        avg_acc = float(np.mean([m["local_accuracy"] for m in client_metrics]))

        round_summary = {
            "round": round_num,
            "duration_seconds": round(round_duration, 3),
            "participating_clients": k_participants,
            "total_samples": sum(client_sample_counts),
            "client_losses": {m["client_id"]: m["final_loss"] for m in client_metrics},
            "client_accuracies": {m["client_id"]: m["local_accuracy"] for m in client_metrics},
            "avg_client_loss": round(avg_loss, 4),
            "avg_client_accuracy": round(avg_acc, 4),
            "download_bytes": download_bytes,
            "upload_bytes": upload_bytes,
            "round_bytes": total_round_bytes
        }

        logger.info(
            f"Round {round_num} Finished in {round_duration:.2f}s | "
            f"Avg Client Loss: {avg_loss:.4f} | Avg Client Acc: {avg_acc * 100:.2f}% | "
            f"Round Comm: {total_round_bytes / 1024:.1f} KB"
        )
        return round_summary

    def fit(
        self,
        num_rounds: int = DEFAULT_NUM_ROUNDS,
        local_epochs: int = DEFAULT_LOCAL_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        lr: float = DEFAULT_LEARNING_RATE,
        optimizer: str = "sgd"
    ) -> Dict[str, Any]:
        """
        Executes full federated learning training across multiple communication rounds.
        """
        print_banner(f"MODULE 3: FEDERATED LEARNING (FedAvg, {num_rounds} ROUNDS)")
        total_start = time.time()

        history: List[Dict[str, Any]] = []
        cumulative_bytes = 0

        for r in range(1, num_rounds + 1):
            round_stats = self.train_round(
                round_num=r,
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                optimizer=optimizer
            )
            cumulative_bytes += round_stats["round_bytes"]
            round_stats["cumulative_bytes"] = cumulative_bytes
            history.append(round_stats)

        total_duration = time.time() - total_start

        # Save global model checkpoint
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        global_model_file = MODELS_DIR / "global_federated_model.joblib"
        self.global_model.save(global_model_file)

        # Save full federated history
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        history_file = LOGS_DIR / "federated_history.json"
        federated_results = {
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "optimizer": optimizer,
            "total_duration_seconds": round(total_duration, 3),
            "total_communication_bytes": cumulative_bytes,
            "total_communication_kb": round(cumulative_bytes / 1024.0, 2),
            "total_communication_mb": round(cumulative_bytes / (1024.0 * 1024.0), 3),
            "rounds_history": history
        }

        with open(history_file, "w") as f:
            json.dump(federated_results, f, indent=2)

        logger.info(f"Saved federated training log -> {history_file}")
        logger.info(f"Saved global model -> {global_model_file}")

        return federated_results
