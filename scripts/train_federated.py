"""
Module 3 Execution Script: Standalone Federated Learning (FedAvg).

Coordinates multi-round federated training across 4 simulated organizations
using Federated Averaging without exchanging raw datasets.

Run via:
    python scripts/train_federated.py --rounds 5 --local-epochs 2 --lr 0.01
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    NUM_CLIENTS,
    DEFAULT_NUM_ROUNDS,
    DEFAULT_LOCAL_EPOCHS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    RANDOM_SEED
)
from src.client import FederatedClient
from src.server import FederatedServer


def main():
    parser = argparse.ArgumentParser(description="Module 3: Federated Learning (FedAvg)")
    parser.add_argument("--rounds", type=int, default=DEFAULT_NUM_ROUNDS, help="Communication rounds (default: 5)")
    parser.add_argument("--local-epochs", type=int, default=DEFAULT_LOCAL_EPOCHS, help="Local epochs per round (default: 2)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"], help="Optimizer (default: sgd)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed (default: 42)")
    args = parser.parse_args()

    # Initialize independent clients
    print("\nInitializing simulated independent client organizations...")
    clients = [
        FederatedClient(client_id=f"client_{i}", seed=args.seed + i)
        for i in range(1, NUM_CLIENTS + 1)
    ]

    # Initialize FedAvg server
    server = FederatedServer(clients=clients, input_dim=clients[0].input_dim, seed=args.seed)

    # Run federated training
    results = server.fit(
        num_rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer
    )

    print("\n" + "=" * 76)
    print("FEDERATED TRAINING (FedAvg) SUMMARY:")
    print(f"{'Round':<8} | {'Duration (s)':<14} | {'Avg Client Loss':<18} | {'Avg Client Acc':<16} | {'Comm (KB)':<10}")
    print("-" * 76)
    for r in results["rounds_history"]:
        print(
            f"{r['round']:<8} | {r['duration_seconds']:<14.2f} | "
            f"{r['avg_client_loss']:<18.4f} | {r['avg_client_accuracy']*100:<15.2f}% | "
            f"{r['round_bytes']/1024:<10.1f}"
        )
    print("=" * 76)
    print(f"Total Federated Training Time: {results['total_duration_seconds']:.2f} seconds")
    print(f"Total Network Data Exchanged: {results['total_communication_kb']:.1f} KB ({results['total_communication_mb']:.3f} MB)")
    print("Trained Global Model Saved: models/global_federated_model.joblib\n")


if __name__ == "__main__":
    main()
