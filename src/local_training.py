"""
Local Model Training Module for Federated Network Anomaly Detection.

Trains independent local neural network models on each client's heterogeneous
partition without exchanging raw data or communicating with other clients.
"""

from pathlib import Path
import json
import time
from typing import Dict, List, Any
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    LOGS_DIR,
    NUM_CLIENTS,
    RANDOM_SEED
)
from src.utils import get_logger, print_banner
from src.model import AnomalyMLP

logger = get_logger("local_training")


def load_client_dataset(client_id: str, data_dir: Path = PROCESSED_DATA_DIR) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Loads and validates a client's preprocessed CSV dataset.

    Args:
        client_id: Identifier e.g. 'client_1'
        data_dir: Directory containing processed client CSVs

    Returns:
        Tuple of (X feature matrix, y binary targets, list of feature column names)
    """
    csv_path = data_dir / f"{client_id}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Client dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "target" not in df.columns:
        raise ValueError(f"Dataset {csv_path} is missing required 'target' column.")

    # Exclude metadata columns
    exclude_cols = {"target", "raw_label", "difficulty_level"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)

    return X, y, feature_cols


def load_test_dataset(data_dir: Path = PROCESSED_DATA_DIR) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Loads the held-out test dataset for post-training benchmark evaluation.
    """
    test_path = data_dir / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Held-out test dataset not found: {test_path}")

    df = pd.read_csv(test_path)
    exclude_cols = {"target", "raw_label", "difficulty_level"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)

    return X, y, feature_cols


def train_isolated_client(
    client_id: str,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 0.01,
    optimizer: str = "sgd",
    seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Trains a single client model in complete isolation.

    Args:
        client_id: Client identifier e.g. 'client_1'
        epochs: Number of local training epochs
        batch_size: Mini-batch size
        lr: Learning rate
        optimizer: 'adam' or 'sgd'
        seed: Random seed

    Returns:
        Dictionary containing client training results and metadata.
    """
    X_train, y_train, feature_cols = load_client_dataset(client_id)
    input_dim = X_train.shape[1]

    logger.info(
        f"Training {client_id} independently: {len(X_train):,} samples, "
        f"{input_dim} features, {epochs} epochs (lr={lr}, batch_size={batch_size})..."
    )

    model = AnomalyMLP(input_dim=input_dim, seed=seed)

    start_time = time.time()
    loss_history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        optimizer=optimizer,
        verbose=False
    )
    training_time = time.time() - start_time

    # Save checkpoint
    checkpoint_path = MODELS_DIR / f"local_{client_id}.joblib"
    model.save(checkpoint_path)

    # Compute train accuracy
    y_pred = model.predict(X_train)
    train_acc = float(np.mean(y_pred == y_train.astype(int)))

    result = {
        "client_id": client_id,
        "sample_count": len(X_train),
        "normal_count": int(np.sum(y_train == 0)),
        "attack_count": int(np.sum(y_train == 1)),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "training_time_seconds": round(training_time, 3),
        "final_loss": round(float(loss_history[-1]), 4),
        "loss_history": [round(l, 4) for l in loss_history],
        "train_accuracy": round(train_acc, 4),
        "checkpoint_path": str(checkpoint_path)
    }

    logger.info(
        f"[{client_id}] Complete: Final Loss = {result['final_loss']:.4f} | "
        f"Train Acc = {result['train_accuracy'] * 100:.2f}% | "
        f"Time = {result['training_time_seconds']:.2f}s"
    )
    return result


def train_all_local_clients(
    num_clients: int = NUM_CLIENTS,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 0.01,
    optimizer: str = "sgd",
    seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Trains all client models independently and saves comprehensive histories.

    Args:
        num_clients: Number of clients (default: 4)
        epochs: Local training epochs per client
        batch_size: Mini-batch size
        lr: Learning rate
        optimizer: 'adam' or 'sgd'
        seed: Random seed

    Returns:
        Dictionary of all client training outcomes.
    """
    print_banner(f"MODULE 2: LOCAL CLIENT TRAINING ({num_clients} INDEPENDENT ORGANIZATIONS)")
    logger.info(f"Initiating isolated local model training for {num_clients} organizations...")

    all_results = {}
    for i in range(1, num_clients + 1):
        client_id = f"client_{i}"
        client_res = train_isolated_client(
            client_id=client_id,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            optimizer=optimizer,
            seed=seed + i
        )
        all_results[client_id] = client_res

    # Save history log to results/logs/
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    history_file = LOGS_DIR / "local_training_history.json"
    with open(history_file, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"Saved local training history to {history_file}")
    return all_results
