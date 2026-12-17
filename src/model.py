"""
Neural Network Model Architecture for Privacy-Preserving Network Anomaly Detection.

Defines a Multi-Layer Perceptron (MLP) tailored for tabular network traffic data:
- Input layer: 122 preprocessed network features
- Hidden layer 1: 64 units, ReLU activation
- Hidden layer 2: 32 units, ReLU activation
- Output layer: 1 unit, Sigmoid activation (P(attack))

Provides:
1. AnomalyMLP: Vectorized, native NumPy implementation with analytical backpropagation,
   gradient clipping, and momentum SGD/Adam optimization.
2. Parameter extraction and loading compatible with Federated Averaging (FedAvg).
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import joblib

from src.utils import get_logger

logger = get_logger("model")


class AnomalyMLP:
    """
    Multi-Layer Perceptron (122 -> 64 -> 32 -> 1) for Binary Network Anomaly Detection.
    Optimized for tabular data and federated parameter averaging.
    """

    def __init__(
        self,
        input_dim: int = 122,
        hidden_dim1: int = 64,
        hidden_dim2: int = 32,
        seed: int = 42
    ):
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.seed = seed
        self.weights: Dict[str, np.ndarray] = {}
        self.reset_parameters(seed)

    def reset_parameters(self, seed: Optional[int] = None) -> None:
        """
        Initializes weights using He/Kaiming normal initialization for ReLU layers
        and Xavier normal for the sigmoid output layer.
        """
        if seed is None:
            seed = self.seed
        rng = np.random.default_rng(seed)

        # Layer 1: input_dim -> hidden_dim1 (He normal)
        self.weights["W1"] = (rng.standard_normal((self.input_dim, self.hidden_dim1)) * np.sqrt(2.0 / self.input_dim)).astype(np.float32)
        self.weights["b1"] = np.zeros((1, self.hidden_dim1), dtype=np.float32)

        # Layer 2: hidden_dim1 -> hidden_dim2 (He normal)
        self.weights["W2"] = (rng.standard_normal((self.hidden_dim1, self.hidden_dim2)) * np.sqrt(2.0 / self.hidden_dim1)).astype(np.float32)
        self.weights["b2"] = np.zeros((1, self.hidden_dim2), dtype=np.float32)

        # Layer 3: hidden_dim2 -> 1 (Xavier normal)
        self.weights["W3"] = (rng.standard_normal((self.hidden_dim2, 1)) * np.sqrt(1.0 / self.hidden_dim2)).astype(np.float32)
        self.weights["b3"] = np.zeros((1, 1), dtype=np.float32)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward propagation with input outlier protection.

        Args:
            X: Input matrix of shape (N, input_dim)

        Returns:
            Tuple of (probabilities, cache dictionary for backprop)
        """
        # Protect against extreme standardized outliers (> 10 standard deviations)
        X_safe = np.clip(X, -10.0, 10.0)

        # Layer 1
        Z1 = X_safe @ self.weights["W1"] + self.weights["b1"]
        A1 = np.maximum(0.0, Z1)  # ReLU

        # Layer 2
        Z2 = A1 @ self.weights["W2"] + self.weights["b2"]
        A2 = np.maximum(0.0, Z2)  # ReLU

        # Layer 3
        Z3 = A2 @ self.weights["W3"] + self.weights["b3"]
        # Numerically stable Sigmoid
        probs = 1.0 / (1.0 + np.exp(-np.clip(Z3, -25.0, 25.0)))

        cache = {
            "X": X_safe,
            "Z1": Z1,
            "A1": A1,
            "Z2": Z2,
            "A2": A2,
            "Z3": Z3,
            "probs": probs
        }
        return probs, cache

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Returns predicted probabilities of anomaly (attack).
        """
        probs, _ = self.forward(X)
        return probs.flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Returns binary classifications (0 = Normal, 1 = Attack).
        """
        return (self.predict_proba(X) >= threshold).astype(int)

    def compute_loss(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        """
        Computes Binary Cross-Entropy loss with numerical clipping.
        """
        eps = 1e-7
        p_clipped = np.clip(probs, eps, 1.0 - eps)
        bce = -np.mean(y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped))
        return float(bce)

    def backward(self, cache: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Computes analytical gradients via backpropagation.

        Args:
            cache: Cached activations from forward()
            y_true: True binary targets of shape (N, 1)

        Returns:
            Dictionary of gradients {dW1, db1, dW2, db2, dW3, db3}
        """
        N = cache["X"].shape[0]
        probs = cache["probs"]
        A2 = cache["A2"]
        Z2 = cache["Z2"]
        A1 = cache["A1"]
        Z1 = cache["Z1"]
        X = cache["X"]

        # Output layer gradient (dZ3 for BCE + Sigmoid = probs - y)
        dZ3 = (probs - y_true) / N
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        # Layer 2 gradients
        dA2 = dZ3 @ self.weights["W3"].T
        dZ2 = dA2 * (Z2 > 0.0)  # ReLU derivative
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Layer 1 gradients
        dA1 = dZ2 @ self.weights["W2"].T
        dZ1 = dA1 * (Z1 > 0.0)  # ReLU derivative
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {
            "W1": dW1, "b1": db1,
            "W2": dW2, "b2": db2,
            "W3": dW3, "b3": db3
        }

    def train_epoch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 64,
        lr: float = 0.01,
        optimizer: str = "sgd",
        momentum: float = 0.9,
        max_grad_norm: float = 1.0,
        opt_state: Optional[Dict[str, Any]] = None
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Trains model for one full epoch with mini-batch updates and gradient clipping.
        Default optimizer: SGD with momentum (McMahan et al. FedAvg standard).
        """
        N = X.shape[0]
        y_col = y.reshape(-1, 1).astype(np.float32)

        indices = np.random.permutation(N)
        X_shuffled = X[indices]
        y_shuffled = y_col[indices]

        if opt_state is None:
            opt_state = {
                "t": 0,
                "v": {k: np.zeros_like(v) for k, v in self.weights.items()},
                "m": {k: np.zeros_like(v) for k, v in self.weights.items()}
            }

        total_loss = 0.0
        batches = 0

        for start_idx in range(0, N, batch_size):
            end_idx = min(start_idx + batch_size, N)
            X_batch = X_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx]

            # Forward pass
            probs, cache = self.forward(X_batch)
            loss = self.compute_loss(y_batch, probs)
            total_loss += loss * (end_idx - start_idx)
            batches += 1

            # Backward pass
            grads = self.backward(cache, y_batch)

            # Global norm gradient clipping
            total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
            if total_norm > max_grad_norm:
                clip_coef = max_grad_norm / (total_norm + 1e-6)
                for k in grads:
                    grads[k] = grads[k] * clip_coef

            opt_state["t"] += 1
            t = opt_state["t"]

            if optimizer.lower() == "adam":
                beta1 = 0.9
                beta2 = 0.999
                eps = 1e-8
                for k in self.weights:
                    opt_state["m"][k] = beta1 * opt_state["m"][k] + (1.0 - beta1) * grads[k]
                    opt_state["v"][k] = beta2 * opt_state["v"][k] + (1.0 - beta2) * (grads[k] ** 2)
                    m_hat = opt_state["m"][k] / (1.0 - (beta1 ** t))
                    v_hat = opt_state["v"][k] / (1.0 - (beta2 ** t))
                    self.weights[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            else:
                # Standard Momentum SGD
                for k in self.weights:
                    opt_state["v"][k] = momentum * opt_state["v"][k] + (1.0 - momentum) * grads[k]
                    self.weights[k] -= lr * opt_state["v"][k]

        avg_loss = float(total_loss / N)
        return avg_loss, opt_state

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 3,
        batch_size: int = 64,
        lr: float = 0.01,
        optimizer: str = "sgd",
        verbose: bool = True
    ) -> List[float]:
        """
        Trains model over multiple epochs and returns history of losses.
        """
        history = []
        opt_state = None
        for epoch in range(1, epochs + 1):
            loss, opt_state = self.train_epoch(
                X, y, batch_size=batch_size, lr=lr, optimizer=optimizer, opt_state=opt_state
            )
            history.append(loss)
            if verbose:
                logger.info(f"Epoch {epoch}/{epochs} - Training Loss: {loss:.4f}")
        return history

    def get_weights(self) -> Dict[str, np.ndarray]:
        """
        Returns a deep copy of model parameters for federated aggregation.
        """
        return {k: v.copy() for k, v in self.weights.items()}

    def set_weights(self, new_weights: Dict[str, np.ndarray]) -> None:
        """
        Loads aggregated parameters into the model.
        """
        for k in self.weights:
            if k not in new_weights:
                raise KeyError(f"Weight key '{k}' missing from parameter dictionary.")
            if self.weights[k].shape != new_weights[k].shape:
                raise ValueError(
                    f"Shape mismatch for weight '{k}': "
                    f"expected {self.weights[k].shape}, got {new_weights[k].shape}"
                )
            self.weights[k] = new_weights[k].copy().astype(np.float32)

    def count_parameters(self) -> int:
        """
        Returns total number of trainable parameters in the neural network.
        """
        return sum(v.size for v in self.weights.values())

    def save(self, filepath: Path) -> None:
        """
        Serializes model parameters and architecture metadata using joblib.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": self.get_weights(),
            "input_dim": self.input_dim,
            "hidden_dim1": self.hidden_dim1,
            "hidden_dim2": self.hidden_dim2,
            "seed": self.seed
        }
        joblib.dump(payload, filepath)
        logger.info(f"Saved model checkpoint -> {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> "AnomalyMLP":
        """
        Loads a serialized model checkpoint.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        payload = joblib.load(filepath)
        instance = cls(
            input_dim=payload["input_dim"],
            hidden_dim1=payload["hidden_dim1"],
            hidden_dim2=payload["hidden_dim2"],
            seed=payload.get("seed", 42)
        )
        instance.set_weights(payload["weights"])
        return instance
