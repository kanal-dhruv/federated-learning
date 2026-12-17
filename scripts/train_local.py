"""
Module 2 Execution Script: Standalone Local Client Training.

Trains independent models for each of the 4 simulated organizations
using only local data, and reports loss convergence and local accuracy.

Run via:
    python scripts/train_local.py --epochs 3 --lr 0.005 --batch-size 64
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NUM_CLIENTS, RANDOM_SEED
from src.local_training import train_all_local_clients


def main():
    parser = argparse.ArgumentParser(description="Module 2: Train Local Models Independently")
    parser.add_argument("--epochs", type=int, default=3, help="Local epochs per client (default: 3)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["adam", "sgd"], help="Optimizer (default: sgd)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed (default: 42)")
    args = parser.parse_args()

    results = train_all_local_clients(
        num_clients=NUM_CLIENTS,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        optimizer=args.optimizer,
        seed=args.seed
    )

    print("\n" + "=" * 76)
    print("LOCAL CLIENT TRAINING SUMMARY:")
    print(f"{'Client ID':<12} | {'Samples':<10} | {'Epochs':<8} | {'Final Loss':<12} | {'Train Acc':<10} | {'Time (s)':<8}")
    print("-" * 76)
    for cid, r in results.items():
        print(
            f"{cid:<12} | {r['sample_count']:<10,d} | {r['epochs']:<8} | "
            f"{r['final_loss']:<12.4f} | {r['train_accuracy']*100:<9.2f}% | {r['training_time_seconds']:<8.2f}"
        )
    print("=" * 76)
    print("Local client models saved in models/local_client_*.joblib\n")


if __name__ == "__main__":
    main()
