# Privacy-Preserving Federated Learning for Collaborative Network Anomaly Detection Under Heterogeneous Data Distributions

A research-oriented implementation of **Federated Learning (FedAvg)** for Network Intrusion Detection (NIDS), evaluated on the **NSL-KDD** benchmark across four simulated decentralized organizations with heterogeneous (Non-IID) data distributions.

The project investigates whether organizations can collaboratively train an anomaly detector while keeping raw network records local—and how the resulting federated model compares with isolated local models and a centralized baseline.

## Project Overview

Modern enterprise and campus networks face cyber threats such as port scanning, denial of service, and privilege escalation. Conventional centralized machine-learning workflows pool network records on a central server, potentially exposing sensitive traffic and network information.

This project evaluates Federated Learning as an alternative:

- **Four simulated organizations:** Corporate Intranet, Campus, Web DMZ, and Security Perimeter.
- **Heterogeneous data:** Client partitions are generated using a Dirichlet distribution with concentration parameter $\alpha = 0.5$ to model Non-IID traffic distributions.
- **Data locality:** Raw network records remain on the simulated clients; model updates are exchanged for aggregation.
- **Comparative evaluation:** Federated, isolated local, and centralized models are evaluated on the held-out NSL-KDD `KDDTest+` benchmark.
- **Metrics:** Accuracy, precision, recall, F1-score, false-positive rate (FPR), ROC-AUC, and communication overhead.

> **Privacy note:** Federated Learning keeps raw training records local in this workflow, but does not by itself guarantee formal privacy. Model updates can potentially leak information; Differential Privacy and Secure Aggregation are possible future extensions.

## Repository Structure

```text
federated_learning/
├── Dataset/                     # Source NSL-KDD dataset (not tracked in Git)
├── data/                        # Raw/processed client data (not tracked in Git)
├── models/                      # Model checkpoints and fitted transformers
│   ├── scaler.joblib
│   ├── encoder.joblib
│   ├── preprocessor_info.joblib
│   ├── local_client_1..4.joblib
│   ├── centralized_model.joblib
│   └── global_federated_model.joblib
├── results/
│   ├── logs/                     # Training and federated-round histories
│   ├── metrics/                  # Evaluation and comparison CSV/JSON files
│   └── plots/                    # Generated result figures
├── src/                          # Core implementation
│   ├── config.py                 # Paths, schemas, and hyperparameters
│   ├── data_loader.py            # Dataset loading and integrity checks
│   ├── preprocessing.py          # Scaling and encoding
│   ├── partition.py              # Dirichlet and Non-IID partitioning
│   ├── model.py                  # AnomalyMLP architecture
│   ├── local_training.py         # Local training engine
│   ├── client.py                 # Federated client abstraction
│   ├── server.py                 # Server and FedAvg aggregation
│   ├── evaluation.py             # Evaluation metrics
│   ├── baselines.py               # Local/centralized/federated comparison
│   ├── communication.py          # Communication-cost accounting
│   ├── visualization.py           # Plot generation
│   └── utils.py                  # Logging and helper utilities
├── scripts/                       # Individual workflow stages
│   ├── prepare_data.py
│   ├── train_local.py
│   ├── train_federated.py
│   ├── train_centralized.py
│   ├── evaluate.py
│   ├── run_comparison.py
│   └── plot_results.py
├── tests/
│   └── test_pipeline.py           # Pipeline unit/integration tests
├── run_pipeline.py                # End-to-end pipeline runner
└── requirements.txt               # Python dependencies
```

## Setup and Quickstart

Run commands from the repository root. Use a Python environment in which the dependencies in `requirements.txt` are installed.

### 1. Create and activate a virtual environment (Windows CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Prepare the dataset

Place the NSL-KDD source files where the project data loader expects them (see `src/config.py`), then run:

```bash
python -u scripts/prepare_data.py --strategy dirichlet --alpha 0.5
```

### 3. Run the complete pipeline

```bash
python -u run_pipeline.py
```

The pipeline runs the project's workflow stages, trains and evaluates the models, and generates comparison outputs and plots.

### 4. Run individual stages

```bash
# Prepare data and create four Non-IID client partitions
python -u scripts/prepare_data.py --strategy dirichlet --alpha 0.5

# Train isolated local client models
python -u scripts/train_local.py --epochs 3 --lr 0.01

# Train the federated model with FedAvg
python -u scripts/train_federated.py --rounds 5 --local-epochs 2 --lr 0.01

# Train the centralized baseline
python -u scripts/train_centralized.py --epochs 3 --lr 0.01

# Evaluate on held-out KDDTest+
python -u scripts/evaluate.py

# Create comparison tables
python -u scripts/run_comparison.py

# Generate plots and communication analysis
python -u scripts/plot_results.py

# Run the test suite
python -m unittest tests/test_pipeline.py
```

## Experimental Results

### Multi-paradigm benchmark

Evaluation on the held-out `KDDTest+` test set (22,544 samples):

| Experimental paradigm | Training data access | Privacy context | Accuracy | Precision | Recall | F1-score | FPR | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Isolated Local (Mean) | Single client dataset | Data remains local | 67.44% | 76.09% | 79.36% | 73.21% | 48.32% | 0.8816 |
| Isolated Client 1 (Biased) | Client 1 only | Data remains local | 56.68% | 56.82% | 99.58% | 72.36% | 100.00% | 0.8180 |
| **Federated Learning (FedAvg)** | Client-local training; weights exchanged | Raw training data remains local | **75.83%** | **91.95%** | **63.05%** | **74.81%** | **7.29%** | **0.9108** |
| Centralized Baseline | Pooled global dataset | Data centralized | 76.27% | 92.22% | 63.70% | 75.35% | 7.11% | 0.9256 |

### Main findings

1. **Lower false-positive rate:** The mean isolated-local FPR is reported as 48.32%, while FedAvg's FPR is 7.29%—an approximately 84.9% relative reduction.
2. **Comparable centralized performance:** FedAvg reports 75.83% accuracy, 91.95% precision, and 0.9108 ROC-AUC; the centralized baseline reports 76.27% accuracy, 92.22% precision, and 0.9256 ROC-AUC.
3. **Communication savings:** The reported model has 9,985 parameters and a 39.0 KB weight payload. Across five rounds, the reported total model-update traffic is 1.52 MB, compared with 125.7 MB for pooling raw CSV data, corresponding to a reported 98.79% bandwidth saving.

These values are the project's recorded experimental results. Re-run the pipeline to reproduce or independently verify them in your environment.

## Model and Methodology

### Data preparation and partitioning

The workflow loads `KDDTrain+.txt` (125,973 records) and `KDDTest+.txt` (22,544 records). Scaling and One-Hot Encoding are fitted on training data only, then the training records are partitioned across four clients using Dirichlet sampling with $\alpha = 0.5$.

- **Inputs:** Raw NSL-KDD files.
- **Outputs:** `data/processed/client_1..4.csv`, `data/processed/test.csv`, `models/scaler.joblib`, and `models/encoder.joblib`.
- **Leakage prevention:** Test-set statistics are not used to fit the preprocessing transformations.

### Local model architecture

The `AnomalyMLP` model uses 122 input features, two hidden layers of 64 and 32 units, and a single sigmoid output.

The forward pass is described by:

$$
Z_1 = X W_1 + b_1, \quad A_1 = \max(0, Z_1)
$$

$$
Z_2 = A_1 W_2 + b_2, \quad A_2 = \max(0, Z_2)
$$

$$
\hat{y} = \sigma(A_2 W_3 + b_3)
$$

The Binary Cross-Entropy loss is:

$$
\mathcal{L}_{BCE} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \ln(\hat{y}_i) + (1-y_i)\ln(1-\hat{y}_i) \right]
$$

### Federated Averaging (FedAvg)

At round $t$, the server broadcasts the global weights $W_t$ to the participating clients. Each client trains locally and returns its updated parameters $W_{t+1}^{k}$. The server aggregates client updates using sample-count weighting:

$$
W_{t+1} = \sum_{k=1}^{K} \frac{n_k}{N} W_{t+1}^{k}, \quad \text{where } N = \sum_{k=1}^{K} n_k
$$

Here, $n_k$ is the number of training samples held by client $k$, and $N$ is the total number of samples across clients.

### Evaluation

Models are evaluated on the held-out `KDDTest+` set using:

- Accuracy, Precision, Recall, and F1-score
- False Positive Rate: $FPR = \frac{FP}{FP + TN}$
- ROC-AUC (reported as Mann-Whitney ROC-AUC)
- Communication payload and bandwidth accounting

### Workflow modules

| Module | Purpose | Main output |
|---|---|---|
| 1. Dataset acquisition & partitioning | Load, preprocess, and create four Non-IID client partitions | Processed client/test CSVs and fitted transformers |
| 2. Local model training | Train independent client models | `models/local_client_1..4.joblib` |
| 3. Federated learning | Train and aggregate client models with FedAvg | `models/global_federated_model.joblib` and training history |
| 4. Benchmark evaluation | Evaluate trained models on held-out test data | Evaluation report and summary |
| 5. Baseline comparison | Compare local, federated, and centralized approaches | `results/metrics/baseline_comparison.csv` |
| 6. Communication & visualization | Calculate communication overhead and create plots | Communication metrics and `results/plots/` figures |

## Viva / Defense Notes

### Why NSL-KDD instead of the original KDD'99 dataset?
The project rationale is that KDD'99 contains substantial duplicate records that can bias evaluation. NSL-KDD removes duplicate records and provides a more manageable benchmark for intrusion-detection experiments.

### Why use Non-IID partitions?
Different organizations can observe different traffic and attack patterns. Dirichlet sampling with $\alpha = 0.5$ creates heterogeneous client label distributions instead of assuming every client has an identical data mix.

### How does FedAvg work?
The server distributes the current global parameters, clients train locally, and the server averages the returned parameters with weights proportional to each client's sample count:

$$
W_{t+1} = \sum_{k=1}^{K} \frac{n_k}{N} W_{t+1}^{k}
$$

### Does Federated Learning guarantee complete privacy?
No. This implementation keeps raw records on the clients, but model updates may still expose information. Differential Privacy and Secure Aggregation are possible methods for adding stronger privacy protections.

### Why can a highly skewed local client perform poorly?
A client trained on a strongly imbalanced partition may learn a biased decision boundary. Federated aggregation can incorporate information from clients with different distributions, potentially improving generalization; the project's benchmark results illustrate this effect for the simulated clients.

## Limitations and Future Work

1. **Formal privacy:** Add Differential Privacy techniques such as DP-SGD with calibrated noise.
2. **Secure aggregation:** Implement SecAgg so the server does not inspect individual client updates.
3. **Robust aggregation:** Evaluate Krum, coordinate-wise median, or trimmed mean to address malicious or corrupted client updates.
4. **Real distributed deployment:** Run clients on separate physical devices or virtual machines and communicate through a network protocol such as gRPC/Flower.
5. **Broader evaluation:** Test additional datasets, partition settings, and repeated random seeds to assess robustness and reproducibility.

## License and Dataset

Add a project license before reuse or redistribution. Check the NSL-KDD dataset's original terms and attribution requirements before redistributing dataset files. The dataset itself is excluded from this repository by the project's `.gitignore`.
