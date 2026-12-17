"""
Communication Overhead Analysis Module for Federated Network Anomaly Detection.

Calculates and analyzes communication costs during federated training:
- Exact parameter payload size
- Upload and download bandwidth per round
- Total cumulative bytes across communication rounds
- Comparison against centralized raw dataset transmission
"""

from pathlib import Path
import json
from typing import Dict, Any
import pandas as pd

from src.config import (
    LOGS_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    NUM_CLIENTS
)
from src.utils import get_logger, print_banner

logger = get_logger("communication")


def analyze_communication_overhead() -> Dict[str, Any]:
    """
    Parses federated training logs, calculates exact bandwidth metrics,
    and compares federated payload costs against raw dataset transmission.
    """
    print_banner("MODULE 6: COMMUNICATION OVERHEAD & BANDWIDTH ANALYSIS")

    history_file = LOGS_DIR / "federated_history.json"
    if not history_file.exists():
        raise FileNotFoundError(f"Federated history not found: {history_file}. Run federated training first.")

    with open(history_file, "r") as f:
        fed_data = json.load(f)

    rounds_history = fed_data["rounds_history"]
    num_rounds = fed_data["num_rounds"]

    # Calculate actual size of raw client CSVs
    raw_csv_bytes = sum(
        (PROCESSED_DATA_DIR / f"client_{i}.csv").stat().st_size
        for i in range(1, NUM_CLIENTS + 1)
        if (PROCESSED_DATA_DIR / f"client_{i}.csv").exists()
    )
    raw_csv_mb = raw_csv_bytes / (1024.0 * 1024.0)

    # Federated model payload size
    # 9,985 float32 parameters = 39,940 bytes per client transmission
    sample_round = rounds_history[0]
    round_bytes = sample_round["round_bytes"]
    total_fed_bytes = fed_data["total_communication_bytes"]
    total_fed_mb = fed_data["total_communication_mb"]

    # Bandwidth savings vs centralized raw data transfer
    bandwidth_savings_pct = ((raw_csv_bytes - total_fed_bytes) / raw_csv_bytes) * 100.0 if raw_csv_bytes > 0 else 0.0

    comm_summary = {
        "num_communication_rounds": num_rounds,
        "participating_clients": NUM_CLIENTS,
        "model_parameter_count": 9985,
        "payload_bytes_per_client": 9985 * 4,
        "payload_kb_per_client": round((9985 * 4) / 1024.0, 2),
        "download_bytes_per_round": sample_round["download_bytes"],
        "upload_bytes_per_round": sample_round["upload_bytes"],
        "total_bytes_per_round": round_bytes,
        "total_kb_per_round": round(round_bytes / 1024.0, 2),
        "total_federated_bytes": total_fed_bytes,
        "total_federated_kb": fed_data["total_communication_kb"],
        "total_federated_mb": total_fed_mb,
        "total_federated_time_seconds": fed_data["total_duration_seconds"],
        "raw_dataset_transfer_bytes": raw_csv_bytes,
        "raw_dataset_transfer_mb": round(raw_csv_mb, 2),
        "bandwidth_savings_percentage": round(bandwidth_savings_pct, 2)
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = METRICS_DIR / "communication_overhead.json"
    with open(out_json, "w") as f:
        json.dump(comm_summary, f, indent=2)

    # Save round-by-round breakdown CSV
    rows = []
    cum_bytes = 0
    for r in rounds_history:
        cum_bytes += r["round_bytes"]
        rows.append({
            "Round": r["round"],
            "Duration (s)": r["duration_seconds"],
            "Clients": r["participating_clients"],
            "Download (KB)": round(r["download_bytes"] / 1024.0, 2),
            "Upload (KB)": round(r["upload_bytes"] / 1024.0, 2),
            "Round Total (KB)": round(r["round_bytes"] / 1024.0, 2),
            "Cumulative (KB)": round(cum_bytes / 1024.0, 2)
        })

    df_comm = pd.DataFrame(rows)
    out_csv = METRICS_DIR / "communication_overhead.csv"
    df_comm.to_csv(out_csv, index=False)

    logger.info(f"Saved communication metrics JSON -> {out_json}")
    logger.info(f"Saved communication breakdown CSV -> {out_csv}")

    return comm_summary
