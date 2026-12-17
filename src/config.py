"""
Configuration module for Privacy-Preserving Federated Network Anomaly Detection.

This file centralizes all project-wide constants, file system paths, feature definitions,
and hyperparameters so they are not hardcoded across multiple scripts.
"""

from pathlib import Path

# -------------------------------------------------------------------------
# Base Paths
# -------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Fallback dataset search path (original archive location)
FALLBACK_DATA_DIR = PROJECT_ROOT / "Dataset" / "archive" / "nsl-kdd"

RAW_TRAIN_FILE = RAW_DATA_DIR / "KDDTrain+.txt"
RAW_TEST_FILE = RAW_DATA_DIR / "KDDTest+.txt"

# Saved transformers / artifacts
MODELS_DIR = PROJECT_ROOT / "models"
SCALER_FILE = MODELS_DIR / "scaler.joblib"
ENCODER_FILE = MODELS_DIR / "encoder.joblib"
PREPROCESSOR_INFO_FILE = MODELS_DIR / "preprocessor_info.joblib"

# Results and logs
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
LOGS_DIR = RESULTS_DIR / "logs"

# Ensure essential output directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, METRICS_DIR, PLOTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Dataset Definitions (NSL-KDD)
# -------------------------------------------------------------------------
# The NSL-KDD dataset has 41 network traffic features, followed by the
# traffic classification label and the historical difficulty level.
RAW_COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

TARGET_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty_level"

# 3 Categorical features requiring One-Hot Encoding
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

# 4 Binary indicator features already encoded as 0 or 1 in the raw data
BINARY_FEATURES = ["land", "logged_in", "is_host_login", "is_guest_login"]

# 34 Numerical continuous / count / rate features requiring standardization
NUMERICAL_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

# Total input features before encoding = 3 + 4 + 34 = 41
assert len(CATEGORICAL_FEATURES) + len(BINARY_FEATURES) + len(NUMERICAL_FEATURES) == 41

# -------------------------------------------------------------------------
# Reproducibility & Simulation Settings
# -------------------------------------------------------------------------
RANDOM_SEED = 42

# Federated learning configuration defaults
NUM_CLIENTS = 4
DEFAULT_NUM_ROUNDS = 5
DEFAULT_LOCAL_EPOCHS = 2
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 0.001
