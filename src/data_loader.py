"""
Data loading module for NSL-KDD dataset.

Handles loading raw NSL-KDD training and test files, assigning standard column
names, inspecting data integrity, checking for missing values, and isolating
metadata (such as the difficulty score) from the network traffic features.
"""

from pathlib import Path
import shutil
from typing import Tuple, Dict, Any
import pandas as pd

from src.config import (
    RAW_TRAIN_FILE,
    RAW_TEST_FILE,
    FALLBACK_DATA_DIR,
    RAW_COLUMN_NAMES,
    TARGET_COLUMN,
    DIFFICULTY_COLUMN,
    RAW_DATA_DIR
)
from src.utils import get_logger

logger = get_logger("data_loader")


def ensure_raw_data_exists() -> Tuple[Path, Path]:
    """
    Ensures that KDDTrain+.txt and KDDTest+.txt exist in data/raw/.
    If they are missing from data/raw/, searches in the fallback archive
    directory and copies them over to maintain project portability.
    
    Returns:
        Tuple of (train_filepath, test_filepath)
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check train file
    if not RAW_TRAIN_FILE.exists():
        fallback_train = FALLBACK_DATA_DIR / "KDDTrain+.txt"
        if fallback_train.exists():
            logger.info(f"Copying {fallback_train} -> {RAW_TRAIN_FILE}")
            shutil.copy(fallback_train, RAW_TRAIN_FILE)
        else:
            raise FileNotFoundError(
                f"KDDTrain+.txt not found at {RAW_TRAIN_FILE} or {fallback_train}"
            )
            
    # Check test file
    if not RAW_TEST_FILE.exists():
        fallback_test = FALLBACK_DATA_DIR / "KDDTest+.txt"
        if fallback_test.exists():
            logger.info(f"Copying {fallback_test} -> {RAW_TEST_FILE}")
            shutil.copy(fallback_test, RAW_TEST_FILE)
        else:
            raise FileNotFoundError(
                f"KDDTest+.txt not found at {RAW_TEST_FILE} or {fallback_test}"
            )
            
    return RAW_TRAIN_FILE, RAW_TEST_FILE


def load_raw_dataset(filepath: Path) -> pd.DataFrame:
    """
    Loads a raw NSL-KDD comma-separated file and assigns standard feature names.
    
    Args:
        filepath: Path to the raw NSL-KDD file (.txt)
        
    Returns:
        DataFrame with standard column names.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {filepath}")
        
    logger.info(f"Loading raw dataset from {filepath.name}...")
    df = pd.read_csv(filepath, names=RAW_COLUMN_NAMES, header=None)
    logger.info(f"Loaded {len(df):,} records with {df.shape[1]} raw columns.")
    return df


def inspect_dataset_integrity(df: pd.DataFrame, dataset_name: str = "Dataset") -> Dict[str, Any]:
    """
    Inspects missing values, record counts, and raw label distribution.
    
    Args:
        df: DataFrame to inspect
        dataset_name: Human-readable label for reporting
        
    Returns:
        Dictionary containing inspection metrics.
    """
    missing_count = int(df.isnull().sum().sum())
    total_records = len(df)
    num_columns = df.shape[1]
    
    # Check label distribution
    label_counts = df[TARGET_COLUMN].value_counts().to_dict()
    normal_count = int(label_counts.get("normal", 0))
    attack_count = total_records - normal_count
    
    summary = {
        "dataset_name": dataset_name,
        "total_records": total_records,
        "num_columns": num_columns,
        "missing_values": missing_count,
        "normal_records": normal_count,
        "attack_records": attack_count,
        "normal_pct": (normal_count / total_records) * 100.0 if total_records > 0 else 0.0,
        "attack_pct": (attack_count / total_records) * 100.0 if total_records > 0 else 0.0,
        "unique_attack_types": len(label_counts) - (1 if "normal" in label_counts else 0)
    }
    
    logger.info(
        f"[{dataset_name}] Records: {total_records:,} | Missing: {missing_count} | "
        f"Normal: {normal_count:,} ({summary['normal_pct']:.1f}%) | "
        f"Attack: {attack_count:,} ({summary['attack_pct']:.1f}%)"
    )
    return summary


def get_raw_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function that ensures raw files exist and loads both
    the training and test datasets.
    
    Returns:
        Tuple of (df_train, df_test)
    """
    train_path, test_path = ensure_raw_data_exists()
    df_train = load_raw_dataset(train_path)
    df_test = load_raw_dataset(test_path)
    return df_train, df_test
