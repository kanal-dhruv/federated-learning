"""
Module 5 Execution Script: Centralized Baseline Training.

Trains a single centralized model on the pooled client data
as a theoretical benchmark upper bound.

Run via:
    python scripts/train_centralized.py --epochs 3 --lr 0.01
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import train_centralized_model


def main():
    parser = argparse.ArgumentParser(description="Module 5: Train Centralized Baseline Model")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")
    args = parser.parse_args()

    res = train_centralized_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

    print("\n" + "=" * 60)
    print("CENTRALIZED BASELINE TRAINING COMPLETE:")
    print(f"  - Total Training Samples: {res['sample_count']:,}")
    print(f"  - Training Epochs:        {res['epochs']}")
    print(f"  - Training Time:          {res['duration_seconds']:.2f} seconds")
    print(f"  - Final BCE Loss:         {res['final_loss']:.4f}")
    print(f"  - Checkpoint Saved:       {res['checkpoint_path']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
