"""
Preprocessing module for Privacy-Preserving Federated Network Anomaly Detection.

Implements strict anti-leakage preprocessing for the NSL-KDD dataset:
1. Binary target encoding (normal -> 0, attack -> 1).
2. Retention of raw attack labels for auditing/analysis.
3. Categorical encoding via OneHotEncoder (handle_unknown='ignore').
4. Numerical normalization via StandardScaler.
5. Strict anti-leakage: Transformers are fitted ONLY on training data,
   then used to transform both training and test sets.
6. Serialization of fitted transformers via joblib for reproducibility.
"""

from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

from src.config import (
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    DIFFICULTY_COLUMN,
    SCALER_FILE,
    ENCODER_FILE,
    PREPROCESSOR_INFO_FILE,
    MODELS_DIR
)
from src.utils import get_logger

logger = get_logger("preprocessing")


class NetworkDataPreprocessor:
    """
    Encapsulates the complete preprocessing pipeline for NSL-KDD network data.
    Ensures zero data leakage by enforcing fit() on training data only.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, df_train: pd.DataFrame) -> "NetworkDataPreprocessor":
        """
        Fits the scaler and encoder on the training data ONLY.
        
        Args:
            df_train: Raw training DataFrame
            
        Returns:
            self
        """
        logger.info("Fitting numerical scaler on training data...")
        self.scaler.fit(df_train[NUMERICAL_FEATURES])

        logger.info("Fitting categorical encoder on training data...")
        self.encoder.fit(df_train[CATEGORICAL_FEATURES])

        # Derive full feature names for explainability
        encoded_cat_names = list(self.encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        self.feature_names = NUMERICAL_FEATURES + BINARY_FEATURES + encoded_cat_names
        self.is_fitted = True

        logger.info(
            f"Fitted preprocessing pipeline successfully: "
            f"{len(NUMERICAL_FEATURES)} numerical + {len(BINARY_FEATURES)} binary + "
            f"{len(encoded_cat_names)} one-hot categorical = {len(self.feature_names)} total features."
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms a dataset using already-fitted transformers.
        
        Args:
            df: Raw DataFrame (train or test)
            
        Returns:
            Preprocessed DataFrame with all features, 'target' (binary), and 'raw_label'.
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted on training data before calling transform().")

        # 1. Scale numerical features
        num_scaled = self.scaler.transform(df[NUMERICAL_FEATURES])

        # 2. Extract binary features (already 0 or 1, ensure float32/int)
        bin_data = df[BINARY_FEATURES].values.astype(np.float32)

        # 3. Transform categorical features using fitted OneHotEncoder
        cat_encoded = self.encoder.transform(df[CATEGORICAL_FEATURES])

        # 4. Concatenate transformed features
        X_all = np.hstack([num_scaled, bin_data, cat_encoded])

        # Build clean output DataFrame
        df_processed = pd.DataFrame(X_all, columns=self.feature_names, index=df.index)

        # 5. Binary target encoding: normal -> 0, any attack -> 1
        df_processed["target"] = (df[TARGET_COLUMN] != "normal").astype(int)

        # 6. Retain raw attack label for analysis/auditing
        df_processed["raw_label"] = df[TARGET_COLUMN].astype(str)

        return df_processed

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """
        Convenience method to fit on training data and transform it.
        """
        return self.fit(df_train).transform(df_train)

    def save(self) -> None:
        """
        Saves the fitted scaler, encoder, and feature names to models/ directory.
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted preprocessor.")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, SCALER_FILE)
        joblib.dump(self.encoder, ENCODER_FILE)
        info = {
            "feature_names": self.feature_names,
            "numerical_features": NUMERICAL_FEATURES,
            "binary_features": BINARY_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "num_features": len(self.feature_names)
        }
        joblib.dump(info, PREPROCESSOR_INFO_FILE)
        logger.info(f"Saved fitted preprocessor artifacts to {MODELS_DIR.resolve()}")

    @classmethod
    def load(cls) -> "NetworkDataPreprocessor":
        """
        Loads fitted scaler, encoder, and feature metadata from models/ directory.
        """
        if not (SCALER_FILE.exists() and ENCODER_FILE.exists() and PREPROCESSOR_INFO_FILE.exists()):
            raise FileNotFoundError("Saved preprocessor artifacts not found in models/.")

        instance = cls()
        instance.scaler = joblib.load(SCALER_FILE)
        instance.encoder = joblib.load(ENCODER_FILE)
        info = joblib.load(PREPROCESSOR_INFO_FILE)
        instance.feature_names = info["feature_names"]
        instance.is_fitted = True
        logger.info(f"Loaded fitted preprocessor with {len(instance.feature_names)} features.")
        return instance


def preprocess_datasets(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    save_artifacts: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, NetworkDataPreprocessor]:
    """
    Executes the anti-leakage preprocessing pipeline on train and test datasets.
    
    Args:
        df_train: Raw training DataFrame (KDDTrain+)
        df_test: Raw test DataFrame (KDDTest+)
        save_artifacts: Whether to serialize scaler and encoder with joblib
        
    Returns:
        Tuple of (processed_train_df, processed_test_df, fitted_preprocessor)
    """
    preprocessor = NetworkDataPreprocessor()
    
    # 1. Fit ONLY on train, transform train
    logger.info("Transforming training dataset...")
    df_train_proc = preprocessor.fit_transform(df_train)
    
    # 2. Apply already-fitted preprocessor to test (ZERO DATA LEAKAGE)
    logger.info("Transforming test dataset using training-fitted transformers...")
    df_test_proc = preprocessor.transform(df_test)
    
    if save_artifacts:
        preprocessor.save()
        
    return df_train_proc, df_test_proc, preprocessor
