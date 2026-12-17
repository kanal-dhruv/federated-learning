"""
Module 5 Execution Script: Run Full Multi-Paradigm Comparison.

Generates the research comparison between:
1. Isolated Local Training (Mean across organizations)
2. Best Isolated Local Client
3. Federated Learning (FedAvg Global)
4. Centralized Baseline (Upper Bound)

Run via:
    python scripts/run_comparison.py
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import generate_baseline_comparison_report


def main():
    df_comp = generate_baseline_comparison_report()

    print("\n" + "=" * 105)
    print("RESEARCH COMPARISON TABLE: ISOLATED vs. FEDERATED vs. CENTRALIZED")
    print("=" * 105)
    print(f"{'Paradigm':<40} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'FPR':<8} | {'ROC-AUC':<8}")
    print("-" * 105)
    for _, row in df_comp.iterrows():
        print(
            f"{row['Paradigm']:<40} | {row['Accuracy']:<10} | {row['Precision']:<10} | "
            f"{row['Recall']:<10} | {row['F1-Score']:<10} | {row['FPR']:<8} | {row['ROC-AUC']:<8}"
        )
    print("=" * 105)
    print("Comparison table saved to results/metrics/baseline_comparison.csv\n")


if __name__ == "__main__":
    main()
