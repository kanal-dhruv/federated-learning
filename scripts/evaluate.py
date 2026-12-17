"""
Module 4 Execution Script: Standalone Model Evaluation.

Evaluates the global federated model and all local client models on the
shared held-out KDDTest+ benchmark dataset and generates formatted reports.

Run via:
    python scripts/evaluate.py
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluate_all_saved_models


def main():
    metrics = evaluate_all_saved_models()

    print("\n" + "=" * 90)
    print("HELD-OUT TEST SET EVALUATION BENCHMARK (KDDTest+, 22,544 samples):")
    print(f"{'Model Architecture / Setup':<28} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'FPR':<8} | {'ROC-AUC':<8}")
    print("-" * 90)
    for name, m in metrics.items():
        roc_str = f"{m['roc_auc']:.4f}" if m['roc_auc'] is not None else "N/A"
        print(
            f"{name:<28} | {m['accuracy']*100:<9.2f}% | {m['precision']*100:<9.2f}% | "
            f"{m['recall']*100:<9.2f}% | {m['f1_score']*100:<9.2f}% | {m['false_positive_rate']*100:<7.2f}% | {roc_str:<8}"
        )
    print("=" * 90)
    print("Metrics saved to results/metrics/evaluation_summary.csv and evaluation_report.json\n")


if __name__ == "__main__":
    main()
