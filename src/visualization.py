"""
Visualization Module for Federated Network Anomaly Detection.

Generates research-grade figures based strictly on real experimental results:
1. Client non-IID class distributions (Dirichlet label skew)
2. Federated round-by-round convergence (Loss & Accuracy)
3. Confusion matrices for Global Federated vs Centralized vs Isolated models
4. Baseline comparison across metrics (Accuracy, Precision, Recall, F1, FPR)
5. Communication overhead and bandwidth savings
"""

from pathlib import Path
import json
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script environments
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    PLOTS_DIR,
    METRICS_DIR,
    LOGS_DIR,
    PROCESSED_DATA_DIR,
    NUM_CLIENTS
)
from src.utils import get_logger, print_banner

logger = get_logger("visualization")

# Set consistent publication style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.titlesize": 14,
    "figure.dpi": 300
})


def plot_client_class_distributions(output_path: Path = PLOTS_DIR / "client_class_distributions.png") -> None:
    """
    Plots the heterogeneous class distributions across the simulated client organizations.
    """
    data = []
    for i in range(1, NUM_CLIENTS + 1):
        p = PROCESSED_DATA_DIR / f"client_{i}.csv"
        if p.exists():
            df = pd.read_csv(p)
            n_norm = int((df["target"] == 0).sum())
            n_att = int((df["target"] == 1).sum())
            tot = len(df)
            data.append({
                "Client": f"Client {i}",
                "Normal": n_norm,
                "Attack": n_att,
                "Total": tot,
                "Normal_Pct": (n_norm / tot) * 100.0,
                "Attack_Pct": (n_att / tot) * 100.0
            })

    if not data:
        logger.warning("No client datasets found for class distribution plot.")
        return

    df_plot = pd.DataFrame(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Absolute sample counts
    x = np.arange(len(df_plot))
    width = 0.35
    ax1.bar(x - width/2, df_plot["Normal"], width, label="Normal Traffic", color="#2b5c8f", edgecolor="black")
    ax1.bar(x + width/2, df_plot["Attack"], width, label="Attack Traffic", color="#d95f02", edgecolor="black")
    ax1.set_title("Absolute Record Counts per Client Organization")
    ax1.set_xlabel("Simulated Organization")
    ax1.set_ylabel("Number of Samples")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_plot["Client"])
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Percentage breakdown (showing Non-IID label skew)
    ax2.bar(df_plot["Client"], df_plot["Normal_Pct"], label="Normal %", color="#2b5c8f", edgecolor="black")
    ax2.bar(df_plot["Client"], df_plot["Attack_Pct"], bottom=df_plot["Normal_Pct"], label="Attack %", color="#d95f02", edgecolor="black")
    ax2.set_title("Non-IID Label Skew Proportions (Dirichlet alpha=0.5)")
    ax2.set_xlabel("Simulated Organization")
    ax2.set_ylabel("Traffic Proportion (%)")
    ax2.set_ylim(0, 100)
    for idx, row in df_plot.iterrows():
        ax2.text(idx, row["Normal_Pct"] / 2, f"{row['Normal_Pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        ax2.text(idx, row["Normal_Pct"] + row["Attack_Pct"] / 2, f"{row['Attack_Pct']:.1f}%", ha="center", va="center", color="white", fontweight="bold")
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Client Data Heterogeneity Under Dirichlet Label Skew", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot -> {output_path}")


def plot_federated_convergence(output_path: Path = PLOTS_DIR / "federated_convergence.png") -> None:
    """
    Plots the convergence of average client training loss and accuracy across FedAvg rounds.
    """
    history_file = LOGS_DIR / "federated_history.json"
    if not history_file.exists():
        logger.warning("No federated history found for convergence plot.")
        return

    with open(history_file, "r") as f:
        data = json.load(f)

    rounds = [r["round"] for r in data["rounds_history"]]
    losses = [r["avg_client_loss"] for r in data["rounds_history"]]
    accuracies = [r["avg_client_accuracy"] * 100.0 for r in data["rounds_history"]]

    fig, ax1 = plt.subplots(figsize=(9, 5.5))

    # Loss curve
    color_loss = "#d95f02"
    ax1.set_xlabel("Communication Round", fontweight="bold")
    ax1.set_ylabel("Average Client BCE Loss", color=color_loss, fontweight="bold")
    line1 = ax1.plot(rounds, losses, marker="o", linewidth=2.5, markersize=8, color=color_loss, label="Training Loss")
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.set_xticks(rounds)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Accuracy curve on secondary axis
    ax2 = ax1.twinx()
    color_acc = "#2b5c8f"
    ax2.set_ylabel("Average Client Accuracy (%)", color=color_acc, fontweight="bold")
    line2 = ax2.plot(rounds, accuracies, marker="s", linewidth=2.5, markersize=8, color=color_acc, linestyle="--", label="Training Accuracy")
    ax2.tick_params(axis="y", labelcolor=color_acc)
    ax2.set_ylim(min(accuracies) - 2.0, 100.0)

    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right")

    plt.title("Federated Learning Convergence (FedAvg over 4 Heterogeneous Organizations)")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot -> {output_path}")


def plot_confusion_matrices(output_path: Path = PLOTS_DIR / "confusion_matrices.png") -> None:
    """
    Plots confusion matrices for Federated Global, Centralized Baseline, and Isolated Local models.
    """
    report_file = METRICS_DIR / "evaluation_report.json"
    if not report_file.exists():
        logger.warning("No evaluation report found for confusion matrix plot.")
        return

    with open(report_file, "r") as f:
        data = json.load(f)

    models_to_plot = [
        ("Federated (FedAvg Global)", "Federated Global Model"),
        ("Centralized Baseline", "Centralized Baseline"),
        ("Isolated Local (client_1)", "Isolated Local (Client 1 - Biased)")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for ax, (key, title) in zip(axes, models_to_plot):
        if key in data:
            m = data[key]
            cm = np.array([
                [m["true_negatives"], m["false_positives"]],
                [m["false_negatives"], m["true_positives"]]
            ])
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred Normal", "Pred Attack"],
                yticklabels=["True Normal", "True Attack"],
                annot_kws={"size": 12, "weight": "bold"}
            )
            ax.set_title(f"{title}\nAccuracy: {m['accuracy']*100:.1f}% | FPR: {m['false_positive_rate']*100:.1f}%")
        else:
            ax.text(0.5, 0.5, f"{title}\n(Not Found)", ha="center", va="center")
            ax.axis("off")

    plt.suptitle("Confusion Matrix Comparison on Held-Out KDDTest+ (22,544 Records)", y=1.03)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot -> {output_path}")


def plot_baseline_metrics_comparison(output_path: Path = PLOTS_DIR / "baseline_metrics_comparison.png") -> None:
    """
    Plots a grouped bar chart comparing performance metrics across the experimental paradigms.
    """
    comp_file = METRICS_DIR / "baseline_comparison.csv"
    if not comp_file.exists():
        logger.warning("No baseline comparison CSV found.")
        return

    df = pd.read_csv(comp_file)

    # Parse percentages to floats
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]
    for m in metrics:
        df[m + "_val"] = df[m].str.rstrip("%").astype(float)

    labels = [p.split("(")[0].strip().replace("1. ", "").replace("3. ", "").replace("4. ", "") for p in df["Paradigm"]]
    # Keep key paradigms: Isolated Mean, Federated, Centralized
    indices = [0, 2, 3] if len(df) >= 4 else list(range(len(df)))
    df_sub = df.iloc[indices]
    clean_labels = [labels[i] for i in indices]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(metrics))
    width = 0.25

    colors = ["#7570b3", "#2b5c8f", "#1b9e77"]
    for i, (_, row) in enumerate(df_sub.iterrows()):
        vals = [row[m + "_val"] for m in metrics]
        ax.bar(x + (i - 1) * width, vals, width, label=clean_labels[i], color=colors[i], edgecolor="black")

    ax.set_title("Multi-Paradigm Performance Benchmark on Held-Out Test Data")
    ax.set_ylabel("Metric Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot -> {output_path}")


def plot_communication_overhead(output_path: Path = PLOTS_DIR / "communication_overhead.png") -> None:
    """
    Plots communication bytes per round and visualizes bandwidth savings vs raw data pooling.
    """
    comm_json = METRICS_DIR / "communication_overhead.json"
    if not comm_json.exists():
        logger.warning("No communication metrics found.")
        return

    with open(comm_json, "r") as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Round communication breakdown
    rounds = list(range(1, data["num_communication_rounds"] + 1))
    dl_kb = data["download_bytes_per_round"] / 1024.0
    ul_kb = data["upload_bytes_per_round"] / 1024.0

    ax1.bar(rounds, [dl_kb]*len(rounds), label="Download (Server -> Clients)", color="#2b5c8f", edgecolor="black")
    ax1.bar(rounds, [ul_kb]*len(rounds), bottom=[dl_kb]*len(rounds), label="Upload (Clients -> Server)", color="#d95f02", edgecolor="black")
    ax1.set_title("Network Payload Exchanged per Federated Round")
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Payload Transferred (KB)")
    ax1.set_xticks(rounds)
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Right: Federated vs Centralized Raw Dataset Transfer
    paradigms = ["Raw Dataset Transfer\n(Centralized Pooling)", f"Federated Learning\n({data['num_communication_rounds']} Rounds FedAvg)"]
    megabytes = [data["raw_dataset_transfer_mb"], data["total_federated_mb"]]
    colors = ["#e7298a", "#1b9e77"]

    bars = ax2.bar(paradigms, megabytes, color=colors, edgecolor="black", width=0.5)
    ax2.set_title(f"Total Bandwidth Comparison ({data['bandwidth_savings_percentage']:.1f}% Bandwidth Reduction)")
    ax2.set_ylabel("Total Transferred Data (Megabytes)")
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.2f} MB", ha="center", va="bottom", fontweight="bold")
    ax2.set_ylim(0, max(megabytes) * 1.15)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Federated Communication Efficiency Analysis", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot -> {output_path}")


def generate_all_plots() -> None:
    """
    Generates all five research visualization plots.
    """
    print_banner("MODULE 6: GENERATING RESEARCH VISUALIZATIONS")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_client_class_distributions()
    plot_federated_convergence()
    plot_confusion_matrices()
    plot_baseline_metrics_comparison()
    plot_communication_overhead()

    logger.info(f"All research plots successfully generated in {PLOTS_DIR.resolve()}")
