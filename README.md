# Privacy-Preserving Federated Learning for Network Anomaly Detection

A federated-learning research project exploring collaborative Network Intrusion Detection (NIDS) across **four simulated organizations with heterogeneous (Non-IID) traffic distributions** using the **NSL-KDD** benchmark.

Instead of pooling raw network records at a central location, participating clients train locally and share model updates for aggregation with **Federated Averaging (FedAvg)**.

## Research question

Can federated learning improve anomaly detection across data-diverse organizations, approach centralized-model performance, and reduce false alarms compared with independently trained local models—while keeping raw training data local?

## Highlights

- Simulates four decentralized organizations with distinct data distributions.
- Uses Dirichlet-based Non-IID partitioning with `alpha = 0.5`.
- Compares isolated local models, a FedAvg global model, and a centralized baseline.
- Uses training-only fitted preprocessing to avoid test-data leakage.
- Evaluates accuracy, precision, recall, F1, false positive rate (FPR), and ROC-AUC.
- Tracks model-update communication overhead and generates comparison plots.
- Includes an automated test suite.

> **Privacy note:** This implementation keeps raw client data local in the federated workflow and exchanges model weights. Federated learning alone is not a formal privacy guarantee; model updates may still leak information. Differential Privacy or Secure Aggregation would be needed for stronger formal protections.

## Results

Evaluation on the held-out **KDDTest+ set (22,544 samples)**:

| Model / Paradigm | Data access | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Isolated Local (mean) | One client's data | 67.44% | 76.09% | 79.36% | 73.21% | 48.32% | 0.8816 |
| Isolated Client 1 (skewed) | One client's data | 56.68% | 56.82% | 99.58% | 72.36% | 100.00% | 0.8180 |
| **Federated FedAvg** | **Model updates only** | **75.83%** | **91.95%** | **63.05%** | **74.81%** | **7.29%** | **0.9108** |
| Centralized baseline | Pooled training data | 76.27% | 92.22% | 63.70% | 75.35% | 7.11% | 0.9256 |

### Main observations

- FedAvg reduced the mean local-model FPR from **48.32% to 7.29%**, an approximately **84.9% relative reduction**.
- The federated model achieved **91.95% precision** and **0.9108 ROC-AUC**, close to the centralized baseline in this experiment.
- The reported model contains **9,985 parameters** with a **39.0 KB payload**. Across five rounds, reported total model-update traffic was **1.52 MB**, compared with **125.7 MB** for pooling raw CSV data—about **98.79% less bandwidth** under this comparison.

These results are specific to this experiment and benchmark; they should not be interpreted as guarantees of performance on live network traffic.

## Repository layout

```text
federated_learning/
├── .gitignore
├── README.md
├── requirements.txt
├── run_pipeline.py
├── docs/
│   └── MODULE1_EXPLANATION.md
├── models/                 # Saved model checkpoints and preprocessing objects
├── results/
│   ├── logs/               # Training histories
│   ├── metrics/            # Evaluation and comparison outputs
│   └── plots/               # Generated figures
├── scripts/                # Individual pipeline stages
├── src/                    # Core implementation
└── tests/
    └── test_pipeline.py
```

Dataset files and generated/processed data are kept locally and excluded from the Git repository. The scripts expect the NSL-KDD source files to be available in the paths configured by the project.

## Setup

Run these commands from the project root in Windows Command Prompt or PowerShell:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Make sure the NSL-KDD files (`KDDTrain+.txt` and `KDDTest+.txt`) are available in the dataset location expected by `src/config.py`.

## Run the pipeline

Run all pipeline stages:

```bash
python -u run_pipeline.py
```

Or run the stages separately:

```bash
# 1. Preprocess and partition data (Dirichlet Non-IID, alpha = 0.5)
python -u scripts/prepare_data.py --strategy dirichlet --alpha 0.5

# 2. Train independent local client models
python -u scripts/train_local.py --epochs 3 --lr 0.01

# 3. Train the federated global model with FedAvg
python -u scripts/train_federated.py --rounds 5 --local-epochs 2 --lr 0.01

# 4. Train centralized baseline
python -u scripts/train_centralized.py --epochs 3 --lr 0.01

# 5. Evaluate models on the held-out test set
python -u scripts/evaluate.py

# 6. Generate baseline comparison tables
python -u scripts/run_comparison.py

# 7. Generate communication analysis and plots
python -u scripts/plot_results.py

# 8. Run automated tests
python -m unittest tests/test_pipeline.py
```

## Pipeline overview

1. **Data preparation:** Load NSL-KDD, fit scaling and encoding on training data, then create four client partitions and a held-out test set.
2. **Local training:** Train one model independently on each client's partition.
3. **Federated training:** Broadcast global weights, train clients locally, and aggregate client updates using sample-weighted FedAvg.
4. **Evaluation:** Test the local, federated, and centralized models on the held-out benchmark.
5. **Comparison:** Produce metric tables and plots to compare performance and communication costs.

### FedAvg

At communication round \(t\), the server distributes the current global parameters \(W_t\). Client \(k\) trains locally and returns updated parameters \(W_{t+1}^{k}\). The server aggregates them using client sample counts:

\[
W_{t+1} = \sum_{k=1}^{K} \frac{n_k}{N} W_{t+1}^{k},
\qquad N = \sum_{k=1}^{K} n_k
\]

where \(n_k\) is the number of training samples held by client \(k\).

## Modules

| Module | Purpose |
|---|---|
| `src/data_loader.py` | Load dataset and validate data |
| `src/preprocessing.py` | Feature encoding and scaling |
| `src/partition.py` | Seeded Dirichlet / Non-IID partitioning |
| `src/model.py` | Neural-network model definition |
| `src/local_training.py` | Client-side model training |
| `src/client.py` | Federated client abstraction |
| `src/server.py` | Server and FedAvg aggregation |
| `src/evaluation.py` | Evaluation metrics |
| `src/baselines.py` | Local, federated, and centralized comparison |
| `src/communication.py` | Communication-size accounting |
| `src/visualization.py` | Research plots |
| `scripts/` | Executable pipeline stages |
| `tests/test_pipeline.py` | Automated unit and integration checks |

## Limitations and future work

- **Formal privacy:** Add Differential Privacy (e.g. DP-SGD) and evaluate privacy/utility trade-offs.
- **Secure aggregation:** Prevent the server from inspecting individual client updates.
- **Robustness:** Test aggregation methods such as Krum, coordinate-wise median, or trimmed mean against malicious or faulty updates.
- **Real distributed deployment:** Run clients on separate machines or virtual environments and communicate over a network using Flower/gRPC.
- **Generalization:** Evaluate on additional datasets and more realistic network environments.

## Viva / defense notes

**Why NSL-KDD?** It is a commonly used intrusion-detection benchmark designed to address issues in the original KDD'99 dataset, including redundant records.

**Why Non-IID partitions?** Different organizations can observe different traffic and attack patterns. Dirichlet partitioning with `alpha = 0.5` simulates client-level label heterogeneity.

**Does federated learning guarantee privacy?** No. It reduces the need to share raw training data, but model updates can still leak information. Formal privacy methods and secure aggregation are potential extensions.

**Why can a local model perform poorly?** A client with a heavily skewed partition may learn a biased decision boundary. Aggregating updates from clients with different distributions can improve global performance, as observed in these benchmark results.

---

## Tech stack

- Python
- NumPy / pandas / scikit-learn
- Neural-network training framework and serialization dependencies listed in `requirements.txt`
- NSL-KDD benchmark dataset
- Federated Averaging (FedAvg)

## Disclaimer

This is an experimental academic/research implementation using a benchmark dataset and simulated organizations. Results may differ on real-world network traffic. It is intended for learning and research, not as a production security system.
