"""
Comprehensive Evaluation Module for Federated Network Anomaly Detection.

Evaluates global and local models on the shared held-out KDDTest+ benchmark.
Computes:
- Confusion Matrix (TN, FP, FN, TP)
- Accuracy, Precision, Recall, F1-Score
- False Positive Rate (FPR = FP / (FP + TN))
- ROC-AUC (Area Under Receiver Operating Characteristic Curve)

Convention:
- 0 = Normal
- 1 = Attack
"""

from pathlib import Path
import json
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    METRICS_DIR,
    NUM_CLIENTS
)
from src.utils import get_logger, print_banner
from src.model import AnomalyMLP

logger = get_logger("evaluation")


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Computes exact Area Under the ROC Curve (ROC-AUC) using Mann-Whitney U rank statistic.
    Handles ties and requires zero external C-dependencies.
    """
    y_true = y_true.astype(int)
    pos_mask = (y_true == 1)
    neg_mask = (y_true == 0)
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Rank probabilities
    ranks = np.argsort(np.argsort(y_prob)) + 1
    sum_ranks_pos = np.sum(ranks[pos_mask])
    u_stat = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = float(u_stat / (n_pos * n_neg))
    return round(float(auc), 4)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Calculates binary classification performance metrics with safe zero-division handling.

    Args:
        y_true: Ground truth binary targets (0=Normal, 1=Attack)
        y_pred: Predicted binary labels (0 or 1)
        y_prob: Predicted anomaly probabilities [0, 1] (optional for ROC-AUC)

    Returns:
        Dictionary of metrics including confusion matrix counts and rate metrics.
    """
    y_true = y_true.astype(int).flatten()
    y_pred = y_pred.astype(int).flatten()

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = len(y_true)
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    auc = compute_roc_auc(y_true, y_prob) if y_prob is not None else None

    return {
        "total_test_samples": total,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": auc
    }


def evaluate_model_on_test(
    model: AnomalyMLP,
    test_csv_path: Path = PROCESSED_DATA_DIR / "test.csv"
) -> Dict[str, Any]:
    """
    Evaluates any fitted AnomalyMLP model on the held-out test dataset.
    """
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test dataset not found at: {test_csv_path}")

    df_test = pd.read_csv(test_csv_path)
    exclude_cols = {"target", "raw_label", "difficulty_level"}
    feature_cols = [c for c in df_test.columns if c not in exclude_cols]

    X_test = df_test[feature_cols].to_numpy(dtype=np.float32)
    y_test = df_test["target"].to_numpy(dtype=np.float32)

    probs = model.predict_proba(X_test)
    preds = (probs >= 0.5).astype(int)

    metrics = compute_binary_metrics(y_true=y_test, y_pred=preds, y_prob=probs)
    return metrics


def evaluate_all_saved_models() -> Dict[str, Dict[str, Any]]:
    """
    Evaluates all local client models, the global federated model,
    and (if present) the centralized baseline model on the exact same held-out test set.
    """
    print_banner("MODULE 4: STANDARDIZED HELD-OUT BENCHMARK EVALUATION")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics: Dict[str, Dict[str, Any]] = {}
    test_path = PROCESSED_DATA_DIR / "test.csv"

    # 1. Global Federated Model
    global_model_path = MODELS_DIR / "global_federated_model.joblib"
    if global_model_path.exists():
        logger.info("Evaluating Global Federated Model on KDDTest+...")
        m_fed = AnomalyMLP.load(global_model_path)
        all_metrics["Federated (FedAvg Global)"] = evaluate_model_on_test(m_fed, test_path)

    # 2. Centralized Baseline (if trained)
    cent_model_path = MODELS_DIR / "centralized_model.joblib"
    if cent_model_path.exists():
        logger.info("Evaluating Centralized Baseline Model on KDDTest+...")
        m_cent = AnomalyMLP.load(cent_model_path)
        all_metrics["Centralized Baseline"] = evaluate_model_on_test(m_cent, test_path)

    # 3. Isolated Local Client Models
    for i in range(1, NUM_CLIENTS + 1):
        cid = f"client_{i}"
        local_path = MODELS_DIR / f"local_{cid}.joblib"
        if local_path.exists():
            logger.info(f"Evaluating Isolated Local Model ({cid}) on KDDTest+...")
            m_local = AnomalyMLP.load(local_path)
            all_metrics[f"Isolated Local ({cid})"] = evaluate_model_on_test(m_local, test_path)

    # Save JSON report
    report_file = METRICS_DIR / "evaluation_report.json"
    with open(report_file, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Build and save comparison DataFrame
    rows = []
    for model_name, m in all_metrics.items():
        rows.append({
            "Model": model_name,
            "Accuracy": f"{m['accuracy'] * 100:.2f}%",
            "Precision": f"{m['precision'] * 100:.2f}%",
            "Recall": f"{m['recall'] * 100:.2f}%",
            "F1-Score": f"{m['f1_score'] * 100:.2f}%",
            "FPR": f"{m['false_positive_rate'] * 100:.2f}%",
            "ROC-AUC": f"{m['roc_auc']:.4f}" if m['roc_auc'] is not None else "N/A",
            "TN": m["true_negatives"],
            "FP": m["false_positives"],
            "FN": m["false_negatives"],
            "TP": m["true_positives"]
        })

    df_summary = pd.DataFrame(rows)
    csv_file = METRICS_DIR / "evaluation_summary.csv"
    df_summary.to_csv(csv_file, index=False)

    logger.info(f"Saved evaluation metrics JSON -> {report_file}")
    logger.info(f"Saved evaluation summary CSV  -> {csv_file}")

    return all_metrics
