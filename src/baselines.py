"""
Baseline Comparison Module for Federated Network Anomaly Detection.

Implements the three core experimental paradigms required for rigorous research:
1. Isolated Local Training: Each organization trains exclusively on its local non-IID partition.
2. Centralized Training: The theoretical upper bound where all data is pooled centrally.
3. Federated Learning (FedAvg): Collaborative learning with zero raw data sharing.

Ensures strict parity across architectures, feature schemas, and test evaluation.
"""

from pathlib import Path
import json
import time
from typing import Dict, Any, List
import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    METRICS_DIR,
    NUM_CLIENTS,
    RANDOM_SEED
)
from src.utils import get_logger, print_banner
from src.model import AnomalyMLP
from src.evaluation import evaluate_model_on_test

logger = get_logger("baselines")


def train_centralized_model(
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 0.01,
    optimizer: str = "sgd",
    seed: int = RANDOM_SEED
) -> Dict[str, Any]:
    """
    Trains a centralized baseline model on the pooled training records.

    NOTE: This is strictly a benchmark control representing the theoretical
    centralized upper bound. This pooled dataset is NEVER accessed by the federated server.
    """
    logger.info("Preparing pooled training dataset for Centralized Baseline...")

    # Pool client datasets
    dfs = []
    for i in range(1, NUM_CLIENTS + 1):
        p = PROCESSED_DATA_DIR / f"client_{i}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing client file: {p}")
        dfs.append(pd.read_csv(p))

    df_all = pd.concat(dfs, ignore_index=True)
    exclude_cols = {"target", "raw_label", "difficulty_level"}
    feature_cols = [c for c in df_all.columns if c not in exclude_cols]

    X_train = df_all[feature_cols].to_numpy(dtype=np.float32)
    y_train = df_all["target"].to_numpy(dtype=np.float32)

    logger.info(
        f"Training Centralized Baseline on {len(X_train):,} total samples "
        f"for {epochs} epochs (batch_size={batch_size}, lr={lr})..."
    )

    model = AnomalyMLP(input_dim=X_train.shape[1], seed=seed)

    start_time = time.time()
    loss_history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        optimizer=optimizer,
        verbose=True
    )
    duration = time.time() - start_time

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_DIR / "centralized_model.joblib"
    model.save(save_path)

    logger.info(
        f"Centralized model training complete in {duration:.2f}s | "
        f"Final Loss: {loss_history[-1]:.4f} -> Saved {save_path}"
    )

    return {
        "model_type": "Centralized Baseline",
        "sample_count": len(X_train),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "duration_seconds": round(duration, 3),
        "final_loss": round(float(loss_history[-1]), 4),
        "loss_history": [round(l, 4) for l in loss_history],
        "checkpoint_path": str(save_path)
    }


def generate_baseline_comparison_report() -> pd.DataFrame:
    """
    Evaluates Isolated, Centralized, and Federated paradigms on KDDTest+
    and constructs a unified research comparison table.
    """
    print_banner("MODULE 5: MULTI-PARADIGM BASELINE RESEARCH COMPARISON")
    test_path = PROCESSED_DATA_DIR / "test.csv"

    # Ensure centralized model exists
    cent_path = MODELS_DIR / "centralized_model.joblib"
    if not cent_path.exists():
        logger.info("Centralized model not found. Training centralized baseline now...")
        train_centralized_model(epochs=3, lr=0.01)

    # 1. Centralized Baseline
    m_cent = AnomalyMLP.load(cent_path)
    metrics_cent = evaluate_model_on_test(m_cent, test_path)

    # 2. Federated Global Model
    fed_path = MODELS_DIR / "global_federated_model.joblib"
    if not fed_path.exists():
        raise FileNotFoundError(f"Federated global model not found at {fed_path}. Run federated training first.")
    m_fed = AnomalyMLP.load(fed_path)
    metrics_fed = evaluate_model_on_test(m_fed, test_path)

    # 3. Isolated Local Client Models
    isolated_metrics = []
    for i in range(1, NUM_CLIENTS + 1):
        loc_path = MODELS_DIR / f"local_client_{i}.joblib"
        if loc_path.exists():
            m_loc = AnomalyMLP.load(loc_path)
            res = evaluate_model_on_test(m_loc, test_path)
            res["client_id"] = f"client_{i}"
            isolated_metrics.append(res)

    # Average isolated client performance
    avg_iso_acc = float(np.mean([m["accuracy"] for m in isolated_metrics]))
    avg_iso_prec = float(np.mean([m["precision"] for m in isolated_metrics]))
    avg_iso_rec = float(np.mean([m["recall"] for m in isolated_metrics]))
    avg_iso_f1 = float(np.mean([m["f1_score"] for m in isolated_metrics]))
    avg_iso_fpr = float(np.mean([m["false_positive_rate"] for m in isolated_metrics]))
    avg_iso_auc = float(np.mean([m["roc_auc"] for m in isolated_metrics]))

    # Best isolated client
    best_iso = max(isolated_metrics, key=lambda m: m["f1_score"])

    # Build clean comparative rows
    rows = [
        {
            "Paradigm": "1. Isolated Local (Mean across clients)",
            "Data Location": "Client local only",
            "Privacy": "Complete local retention",
            "Accuracy": f"{avg_iso_acc * 100:.2f}%",
            "Precision": f"{avg_iso_prec * 100:.2f}%",
            "Recall": f"{avg_iso_rec * 100:.2f}%",
            "F1-Score": f"{avg_iso_f1 * 100:.2f}%",
            "FPR": f"{avg_iso_fpr * 100:.2f}%",
            "ROC-AUC": f"{avg_iso_auc:.4f}"
        },
        {
            "Paradigm": f"2. Best Isolated Local ({best_iso['client_id']})",
            "Data Location": "Client local only",
            "Privacy": "Complete local retention",
            "Accuracy": f"{best_iso['accuracy'] * 100:.2f}%",
            "Precision": f"{best_iso['precision'] * 100:.2f}%",
            "Recall": f"{best_iso['recall'] * 100:.2f}%",
            "F1-Score": f"{best_iso['f1_score'] * 100:.2f}%",
            "FPR": f"{best_iso['false_positive_rate'] * 100:.2f}%",
            "ROC-AUC": f"{best_iso['roc_auc']:.4f}"
        },
        {
            "Paradigm": "3. Federated Learning (FedAvg Global)",
            "Data Location": "Client local (Weights exchanged)",
            "Privacy": "Raw data isolated, weights shared",
            "Accuracy": f"{metrics_fed['accuracy'] * 100:.2f}%",
            "Precision": f"{metrics_fed['precision'] * 100:.2f}%",
            "Recall": f"{metrics_fed['recall'] * 100:.2f}%",
            "F1-Score": f"{metrics_fed['f1_score'] * 100:.2f}%",
            "FPR": f"{metrics_fed['false_positive_rate'] * 100:.2f}%",
            "ROC-AUC": f"{metrics_fed['roc_auc']:.4f}"
        },
        {
            "Paradigm": "4. Centralized Baseline (Upper Bound)",
            "Data Location": "Central server (Pooled CSVs)",
            "Privacy": "Zero privacy (Raw data pooled)",
            "Accuracy": f"{metrics_cent['accuracy'] * 100:.2f}%",
            "Precision": f"{metrics_cent['precision'] * 100:.2f}%",
            "Recall": f"{metrics_cent['recall'] * 100:.2f}%",
            "F1-Score": f"{metrics_cent['f1_score'] * 100:.2f}%",
            "FPR": f"{metrics_cent['false_positive_rate'] * 100:.2f}%",
            "ROC-AUC": f"{metrics_cent['roc_auc']:.4f}"
        }
    ]

    df_comp = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = METRICS_DIR / "baseline_comparison.csv"
    df_comp.to_csv(out_csv, index=False)

    out_json = METRICS_DIR / "baseline_comparison.json"
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    logger.info(f"Saved baseline comparison table to {out_csv}")
    logger.info(f"Saved baseline comparison JSON to {out_json}")
    return df_comp
