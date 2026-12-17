"""
Utility functions for Privacy-Preserving Federated Network Anomaly Detection.

Provides structured console output formatting, logging configuration,
and distribution statistics calculators.
"""

import logging
import sys
from typing import Dict, Any
import pandas as pd


def get_logger(name: str = "federated_nids") -> logging.Logger:
    """
    Returns a configured logger that outputs clean, timestamped messages.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


def print_banner(title: str, width: int = 50) -> None:
    """
    Prints a clear, academic console header banner.
    """
    print("=" * width)
    print(title.center(width))
    print("=" * width)


def compute_distribution_stats(df: pd.DataFrame, label_col: str = "target") -> Dict[str, Any]:
    """
    Computes distribution statistics (counts, percentages) for binary anomaly labels.
    
    Args:
        df: DataFrame containing the dataset
        label_col: Column name of binary target (0=normal, 1=attack)
        
    Returns:
        Dictionary containing counts and percentages.
    """
    total_samples = len(df)
    if total_samples == 0:
        return {
            "total": 0,
            "normal": 0,
            "attack": 0,
            "normal_pct": 0.0,
            "attack_pct": 0.0
        }
    
    # Target 0 is normal, 1 is attack
    normal_count = int((df[label_col] == 0).sum())
    attack_count = int((df[label_col] == 1).sum())
    normal_pct = (normal_count / total_samples) * 100.0
    attack_pct = (attack_count / total_samples) * 100.0
    
    return {
        "total": total_samples,
        "normal": normal_count,
        "attack": attack_count,
        "normal_pct": normal_pct,
        "attack_pct": attack_pct
    }
