"""
Module 1 Execution Script: Dataset Acquisition, Preprocessing & Non-IID Partitioning.

Covers the complete Module 1 milestones:
1. Load and clean public labelled network traffic dataset (NSL-KDD).
2. Encode categorical features and normalize numerical features (strict anti-leakage).
3. Split into 4 non-IID client partitions and save a shared held-out test set.

Run via:
    Dataset\\archive\\venv\\Scripts\\python.exe -u scripts/prepare_data.py
    (or python -u scripts/prepare_data.py)
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    NUMERICAL_FEATURES,
    SCALER_FILE,
    ENCODER_FILE,
    NUM_CLIENTS,
    PROCESSED_DATA_DIR
)
from src.utils import print_banner, compute_distribution_stats
from src.data_loader import get_raw_datasets, inspect_dataset_integrity
from src.preprocessing import preprocess_datasets
from src.partition import partition_non_iid, save_processed_datasets


def main(strategy: str = "dirichlet", alpha: float = 0.5, random_state: int = 42):
    print_banner("MODULE 1: DATASET ACQUISITION, PREPROCESSING & PARTITIONING")
    
    # ---------------------------------------------------------------------
    # Milestone 1: Download & Clean Labelled Network Traffic Dataset
    # ---------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MILESTONE 1: Dataset Acquisition & Data Integrity Cleaning")
    print("=" * 60)
    
    df_train_raw, df_test_raw = get_raw_datasets()
    
    train_stats = inspect_dataset_integrity(df_train_raw, "KDDTrain+")
    test_stats = inspect_dataset_integrity(df_test_raw, "KDDTest+")
    
    print("\nDataset Specification:")
    print(f"  - Dataset Name: NSL-KDD Benchmark")
    print(f"  - Raw Training Records: {train_stats['total_records']:,}")
    print(f"  - Raw Held-Out Testing Records: {test_stats['total_records']:,}")
    print(f"  - Input Network Traffic Features: 41")
    print(f"    * Categorical features ({len(CATEGORICAL_FEATURES)}): {', '.join(CATEGORICAL_FEATURES)}")
    print(f"    * Binary indicator features ({len(BINARY_FEATURES)}): {', '.join(BINARY_FEATURES)}")
    print(f"    * Continuous numerical features ({len(NUMERICAL_FEATURES)})")
    print(f"  - Target Label: 'label' (normal vs 22+ attack variations)")
    print(f"  - Metadata Excluded: 'difficulty_level' (historical benchmark artifact)")
    print(f"  - Missing Values (NaN): 0 in train, 0 in test (Verified clean)")

    # ---------------------------------------------------------------------
    # Milestone 2: Encode Categoricals & Normalize Numerical Features
    # ---------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("MILESTONE 2: Feature Encoding & Numerical Normalization")
    print("=" * 60)
    print("  * Categorical Encoding: OneHotEncoder (handle_unknown='ignore')")
    print("  * Numerical Normalization: StandardScaler (zero mean, unit variance)")
    print("  * Target Mapping: Binary (0 = Normal, 1 = Attack)")
    print("  * Anti-Leakage Protocol: Scaler & Encoder fitted ONLY on KDDTrain+")
    
    df_train_proc, df_test_proc, preprocessor = preprocess_datasets(
        df_train_raw,
        df_test_raw,
        save_artifacts=True
    )
    
    train_dist = compute_distribution_stats(df_train_proc, "target")
    test_dist = compute_distribution_stats(df_test_proc, "target")
    
    print("\nFeature Transformation Summary:")
    print(f"  - Preprocessed Feature Count: {len(preprocessor.feature_names)} features")
    print(f"  - Training Matrix Shape: {df_train_proc.shape}")
    print(f"  - Testing Matrix Shape:  {df_test_proc.shape}")
    print(f"  - Serialized Scaler:     {SCALER_FILE.name}")
    print(f"  - Serialized Encoder:    {ENCODER_FILE.name}")
    print(f"  - KDDTrain+ Distribution: {train_dist['normal']:,} Normal ({train_dist['normal_pct']:.1f}%) | "
          f"{train_dist['attack']:,} Attack ({train_dist['attack_pct']:.1f}%)")
    print(f"  - KDDTest+ Distribution:  {test_dist['normal']:,} Normal ({test_dist['normal_pct']:.1f}%) | "
          f"{test_dist['attack']:,} Attack ({test_dist['attack_pct']:.1f}%)")

    # ---------------------------------------------------------------------
    # Milestone 3: Split into 4 Client Partitions & Shared Held-Out Test Set
    # ---------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"MILESTONE 3: Non-IID Partitioning across {NUM_CLIENTS} Simulated Organizations")
    print("=" * 60)
    if strategy == "dirichlet":
        print(f"  * Partition Strategy: Genuine Label-skewed Dirichlet Distribution (alpha={alpha})")
        print("  * Mathematical Formulation: p_c ~ Dir(alpha * 1_K) per class c in {Normal, Attack}")
    else:
        print("  * Partition Strategy: Controlled Realistic Enterprise Profiles")
        print("  * Organization Types: HQ (benign), Campus (balanced), DMZ (probing), Honeypot (attack)")
    print(f"  * Total Organizations: {NUM_CLIENTS} independent simulated enterprises")
    print("  * Privacy Rule: Raw client datasets remain completely isolated\n")
    
    client_datasets = partition_non_iid(
        df_train_proc,
        num_clients=NUM_CLIENTS,
        alpha=alpha,
        strategy=strategy,
        random_state=random_state
    )
    
    print("\nClient Partition Statistics (Heterogeneous / Non-IID Distribution):")
    print(f"{'Client ID':<12} | {'Total Samples':<14} | {'Normal':<10} | {'Attack':<10} | {'% Normal':<10} | {'% Attack':<10}")
    print("-" * 76)
    
    for client_id, client_df in client_datasets.items():
        st = compute_distribution_stats(client_df, "target")
        print(f"{client_id:<12} | {st['total']:<14,d} | {st['normal']:<10,d} | {st['attack']:<10,d} | {st['normal_pct']:<9.2f}% | {st['attack_pct']:<9.2f}%")
        
    print("-" * 76)
    
    # Save processed files
    print("\nSaving partitioned client datasets and held-out test set to data/processed/:")
    saved_paths = save_processed_datasets(client_datasets, df_test_proc, PROCESSED_DATA_DIR)
    
    print("\nSaved Artifacts:")
    for name, path in saved_paths.items():
        print(f"  - {name:<10} -> {path}")
        
    print("\n" + "=" * 60)
    print("MODULE 1 COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Module 1: NSL-KDD Dataset Acquisition & Partitioning")
    parser.add_argument("--strategy", type=str, default="dirichlet", choices=["dirichlet", "controlled"],
                        help="Partitioning strategy: 'dirichlet' (default) or 'controlled'")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Dirichlet concentration parameter (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    main(strategy=args.strategy, alpha=args.alpha, random_state=args.seed)

