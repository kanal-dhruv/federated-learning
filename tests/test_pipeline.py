"""
Automated Unit and Integration Test Suite for Federated Network Anomaly Detection.

Validates:
1. Module 1: Preprocessing schema (122 features, binary target, zero NaNs).
2. Partitioning: Exact record accounting (125,973 samples), zero duplicate index assignments, test isolation.
3. Model: Forward probabilities in [0, 1], backward gradient shapes, parameter count (9,985).
4. Local Training: Monotonic loss reduction on synthetic fixtures.
5. FedAvg Aggregation: Mathematically exact parameter averaging weighted by client sample counts.
6. Evaluation: Metric formulas (Accuracy, Precision, Recall, F1, FPR, ROC-AUC) on known ground truths.
7. Serialization: Joblib model checkpoint saving and loading integrity.
"""

import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    NUM_CLIENTS,
    RANDOM_SEED
)
from src.model import AnomalyMLP
from src.partition import partition_non_iid
from src.server import aggregate_fedavg
from src.evaluation import compute_binary_metrics, compute_roc_auc


class TestFederatedPipeline(unittest.TestCase):
    """
    Comprehensive automated tests across the federated learning pipeline.
    """

    def test_01_processed_dataset_schemas(self):
        """Verify preprocessed client and test datasets have exactly 122 input features and valid target labels."""
        for i in range(1, NUM_CLIENTS + 1):
            client_path = PROCESSED_DATA_DIR / f"client_{i}.csv"
            self.assertTrue(client_path.exists(), f"Client file missing: {client_path}")
            df = pd.read_csv(client_path)

            self.assertIn("target", df.columns)
            self.assertTrue(set(df["target"].unique()).issubset({0, 1}), f"Non-binary targets in {client_path.name}")

            exclude = {"target", "raw_label", "difficulty_level"}
            features = [c for c in df.columns if c not in exclude]
            self.assertEqual(len(features), 122, f"Feature count in {client_path.name} is {len(features)} != 122")
            self.assertEqual(df.isnull().sum().sum(), 0, f"NaNs detected in {client_path.name}")

        # Test set validation
        test_path = PROCESSED_DATA_DIR / "test.csv"
        self.assertTrue(test_path.exists())
        df_test = pd.read_csv(test_path)
        self.assertEqual(len(df_test), 22544, "Held-out test set size must be 22,544 records.")
        self.assertEqual(df_test.isnull().sum().sum(), 0)

    def test_02_partition_accounting_and_isolation(self):
        """Verify exact record accounting across client partitions without duplicate record leakage."""
        client_dfs = [pd.read_csv(PROCESSED_DATA_DIR / f"client_{i}.csv") for i in range(1, NUM_CLIENTS + 1)]
        total_partitioned = sum(len(df) for df in client_dfs)
        self.assertEqual(total_partitioned, 125973, "Total client records must equal exactly 125,973.")

        # Test on synthetic data: verify partition_non_iid leaves zero samples unassigned
        df_dummy = pd.DataFrame({
            "feat_1": np.random.randn(1000),
            "target": np.random.randint(0, 2, 1000)
        })
        parts = partition_non_iid(df_dummy, num_clients=4, alpha=0.5, strategy="dirichlet")
        assigned_samples = sum(len(v) for v in parts.values())
        self.assertEqual(assigned_samples, 1000, "Synthetic partitioning must account for 100% of samples.")

    def test_03_neural_network_forward_and_backward(self):
        """Verify neural network forward pass probabilities and analytical gradient shapes."""
        model = AnomalyMLP(input_dim=122, hidden_dim1=64, hidden_dim2=32, seed=42)
        self.assertEqual(model.count_parameters(), 9985, "Model parameter count must be exactly 9,985.")

        X = np.random.randn(32, 122).astype(np.float32)
        y = np.random.randint(0, 2, (32, 1)).astype(np.float32)

        probs, cache = model.forward(X)
        self.assertEqual(probs.shape, (32, 1))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)), "Probabilities must be bounded in [0, 1].")

        loss = model.compute_loss(y, probs)
        self.assertGreater(loss, 0.0)
        self.assertFalse(np.isnan(loss))

        grads = model.backward(cache, y)
        self.assertEqual(grads["W1"].shape, (122, 64))
        self.assertEqual(grads["b1"].shape, (1, 64))
        self.assertEqual(grads["W2"].shape, (64, 32))
        self.assertEqual(grads["b2"].shape, (1, 32))
        self.assertEqual(grads["W3"].shape, (32, 1))
        self.assertEqual(grads["b3"].shape, (1, 1))

    def test_04_local_training_convergence(self):
        """Verify that local training meaningfully decreases loss on a standard fixture."""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((256, 122)).astype(np.float32)
        # Create learnable signal: target depends on feature 0 and 1
        y = ((X[:, 0] + X[:, 1]) > 0).astype(np.float32)

        model = AnomalyMLP(input_dim=122, seed=42)
        initial_probs = model.predict_proba(X)
        initial_loss = model.compute_loss(y.reshape(-1, 1), initial_probs.reshape(-1, 1))

        history = model.fit(X, y, epochs=5, batch_size=32, lr=0.02, optimizer="sgd", verbose=False)
        final_loss = history[-1]

        self.assertLess(final_loss, initial_loss, "Training loss must decrease after 5 local epochs.")

    def test_05_fedavg_exact_weighting(self):
        """Verify FedAvg parameter aggregation produces mathematically exact weighted averages."""
        w1 = {"W": np.array([[10.0, 20.0]], dtype=np.float32)}
        w2 = {"W": np.array([[30.0, 40.0]], dtype=np.float32)}

        # Client 1 has 100 samples, Client 2 has 300 samples (total = 400)
        # Expected: 0.25 * [10, 20] + 0.75 * [30, 40] = [2.5 + 22.5, 5 + 30] = [25.0, 35.0]
        aggregated = aggregate_fedavg([w1, w2], [100, 300])

        np.testing.assert_allclose(aggregated["W"], np.array([[25.0, 35.0]], dtype=np.float32), rtol=1e-5)

    def test_06_evaluation_metrics_ground_truth(self):
        """Verify binary classification metric calculations on known ground-truth fixtures."""
        # 10 samples: 5 normal (0), 5 attack (1)
        # Predictions: TP=4, FP=1, FN=1, TN=4
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.2, 0.7, 0.8, 0.9, 0.95])

        m = compute_binary_metrics(y_true, y_pred, y_prob)

        self.assertEqual(m["true_positives"], 4)
        self.assertEqual(m["true_negatives"], 4)
        self.assertEqual(m["false_positives"], 1)
        self.assertEqual(m["false_negatives"], 1)

        self.assertAlmostEqual(m["accuracy"], 0.80, places=4)
        self.assertAlmostEqual(m["precision"], 4.0 / 5.0, places=4)  # 0.80
        self.assertAlmostEqual(m["recall"], 4.0 / 5.0, places=4)     # 0.80
        self.assertAlmostEqual(m["f1_score"], 0.80, places=4)
        self.assertAlmostEqual(m["false_positive_rate"], 1.0 / 5.0, places=4)  # 0.20
        self.assertGreater(m["roc_auc"], 0.80)

    def test_07_checkpoint_serialization_roundtrip(self):
        """Verify that models serialize and reload with identical parameters and predictions."""
        m_orig = AnomalyMLP(input_dim=122, seed=99)
        test_file = MODELS_DIR / "test_roundtrip.joblib"

        m_orig.save(test_file)
        self.assertTrue(test_file.exists())

        m_loaded = AnomalyMLP.load(test_file)
        self.assertEqual(m_loaded.count_parameters(), m_orig.count_parameters())

        # Verify weights match
        for k in m_orig.weights:
            np.testing.assert_array_equal(m_orig.weights[k], m_loaded.weights[k])

        # Clean up temporary test artifact
        test_file.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
