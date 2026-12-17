"""
Client partitioning module for Privacy-Preserving Federated Network Anomaly Detection.

Simulates 4 distinct organizations (clients) with non-IID (heterogeneous) traffic:
- Client 1: Enterprise Corporate Network (predominantly normal traffic, low attack rate)
- Client 2: University / Mixed Campus Network (moderate traffic, balanced distribution)
- Client 3: Public Web / DMZ Server Network (elevated scan and intrusion attempts)
- Client 4: High-Threat Perimeter / Honeypot (heavy attack concentration)

The partitioning uses label-skew with Dirichlet distribution / controlled non-IID sampling
to reflect realistic enterprise traffic while ensuring all clients have sufficient samples
for local model convergence.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.config import (
    NUM_CLIENTS,
    RANDOM_SEED,
    PROCESSED_DATA_DIR
)
from src.utils import get_logger, compute_distribution_stats

logger = get_logger("partition")


def partition_non_iid(
    df: pd.DataFrame,
    num_clients: int = NUM_CLIENTS,
    alpha: float = 0.5,
    strategy: str = "dirichlet",
    random_state: int = RANDOM_SEED
) -> Dict[str, pd.DataFrame]:
    """
    Partitions the training dataset into `num_clients` non-IID client subsets.

    Supports two verified strategies:
    1. 'dirichlet': Genuine Dirichlet distribution sampling per class with concentration parameter alpha.
       Lower alpha = higher label heterogeneity (non-IID skew).
    2. 'controlled': Fixed realistic enterprise profile ratios (HQ, Campus, DMZ, Honeypot).

    Args:
        df: Preprocessed training DataFrame containing 'target' column.
        num_clients: Number of simulated clients (default: 4).
        alpha: Dirichlet concentration parameter (default: 0.5).
        strategy: 'dirichlet' or 'controlled'.
        random_state: Seed for deterministic reproducibility.

    Returns:
        Dictionary mapping client names ('client_1', ...) to their local DataFrames.
    """
    rng = np.random.default_rng(random_state)
    logger.info(
        f"Partitioning {len(df):,} training records across {num_clients} clients "
        f"[Strategy: '{strategy}', alpha={alpha}, seed={random_state}]..."
    )

    # Separate normal (0) and attack (1) record indices
    normal_indices = df[df["target"] == 0].index.to_numpy().copy()
    attack_indices = df[df["target"] == 1].index.to_numpy().copy()

    # Deterministically shuffle indices
    rng.shuffle(normal_indices)
    rng.shuffle(attack_indices)

    n_norm = len(normal_indices)
    n_att = len(attack_indices)

    if strategy.lower() == "dirichlet":
        # Genuine Dirichlet distribution: sample independent proportions for each class
        # Hsu et al., 2019: Measuring the Effects of Non-Identical Data Distribution for Federated Learning
        norm_proportions = rng.dirichlet([alpha] * num_clients)
        att_proportions = rng.dirichlet([alpha] * num_clients)

        # Convert proportions to discrete counts guaranteeing sum == total records
        norm_counts = np.floor(norm_proportions * n_norm).astype(int)
        norm_counts[:(n_norm - norm_counts.sum())] += 1

        att_counts = np.floor(att_proportions * n_att).astype(int)
        att_counts[:(n_att - att_counts.sum())] += 1
    elif strategy.lower() == "controlled":
        # Realistic fixed enterprise profile ratios
        # Client 1: Enterprise HQ (Low attack frequency, predominantly normal)
        # Client 2: Mixed Academic / Campus Network (Balanced traffic)
        # Client 3: Public Web / E-Commerce DMZ (High scan / probe traffic)
        # Client 4: Security Perimeter / Honeypot (Heavy attack concentration)
        norm_proportions = np.array([0.38, 0.28, 0.20, 0.14])
        att_proportions = np.array([0.10, 0.22, 0.32, 0.36])

        norm_counts = np.floor(norm_proportions * n_norm).astype(int)
        norm_counts[:(n_norm - norm_counts.sum())] += 1

        att_counts = np.floor(att_proportions * n_att).astype(int)
        att_counts[:(n_att - att_counts.sum())] += 1
    else:
        raise ValueError(f"Unknown partitioning strategy '{strategy}'. Use 'dirichlet' or 'controlled'.")

    # Strict integrity checks: every single record must be assigned exactly once
    assert norm_counts.sum() == n_norm, "Normal record count mismatch in partition."
    assert att_counts.sum() == n_att, "Attack record count mismatch in partition."

    # Convert counts to slice boundaries
    norm_splits = np.cumsum(norm_counts)[:-1]
    att_splits = np.cumsum(att_counts)[:-1]

    client_normal_indices = np.split(normal_indices, norm_splits)
    client_attack_indices = np.split(attack_indices, att_splits)

    client_datasets: Dict[str, pd.DataFrame] = {}
    assigned_total = 0

    for i in range(num_clients):
        client_id = f"client_{i + 1}"
        combined_idx = np.concatenate([client_normal_indices[i], client_attack_indices[i]])
        rng.shuffle(combined_idx)

        client_df = df.loc[combined_idx].copy().reset_index(drop=True)
        client_datasets[client_id] = client_df
        assigned_total += len(client_df)

        stats = compute_distribution_stats(client_df, "target")
        logger.info(
            f"[{client_id}] Records: {stats['total']:,} | "
            f"Normal: {stats['normal']:,} ({stats['normal_pct']:.1f}%) | "
            f"Attack: {stats['attack']:,} ({stats['attack_pct']:.1f}%)"
        )

    assert assigned_total == len(df), f"Partition assignment error: assigned {assigned_total} != total {len(df)}"
    return client_datasets


def save_processed_datasets(
    client_datasets: Dict[str, pd.DataFrame],
    df_test: pd.DataFrame,
    output_dir: Path = PROCESSED_DATA_DIR
) -> Dict[str, Path]:
    """
    Saves partitioned client datasets and the shared test dataset as CSVs.

    Args:
        client_datasets: Dictionary of client DataFrames
        df_test: Preprocessed held-out test DataFrame
        output_dir: Destination directory (data/processed/)

    Returns:
        Dictionary mapping dataset name to saved file path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}

    for client_name, client_df in client_datasets.items():
        file_path = output_dir / f"{client_name}.csv"
        client_df.to_csv(file_path, index=False)
        saved_paths[client_name] = file_path
        logger.info(f"Saved {client_name} dataset -> {file_path}")

    # Save shared held-out test dataset
    test_path = output_dir / "test.csv"
    df_test.to_csv(test_path, index=False)
    saved_paths["test"] = test_path
    logger.info(f"Saved shared held-out test dataset -> {test_path}")

    return saved_paths
