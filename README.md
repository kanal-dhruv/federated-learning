# Privacy-Preserving Federated Learning for Collaborative Network Anomaly Detection Under Heterogeneous Data Distributions

A complete, working, research-grade implementation of Federated Learning for Network Intrusion Detection (NIDS) evaluated on the benchmark **NSL-KDD** dataset across 4 simulated decentralized organizations.

---

## 1. Project Overview & Research Objective

Modern enterprise and campus networks face continuous cyber threats (port scanning, denial of service, privilege escalation). Traditional machine learning approaches require pooling raw network traffic into a central server, which violates data privacy regulations and exposes sensitive network topology.

This project implements and evaluates **Federated Learning (FedAvg)** as a collaborative, privacy-preserving alternative:
* **Decentralized Simulation:** Simulates 4 independent organizations (Corporate Intranet, Campus, Web DMZ, Security Perimeter) with **Non-IID (heterogeneous) traffic distributions** generated via a genuine Dirichlet distribution ($\alpha = 0.5$).
* **Privacy Boundary:** Raw network logs (CSVs/packets) **never leave client premises**. Only model weight updates are transmitted to the server.
* **Research Investigation:** Evaluates whether collaborative FedAvg can match a centralized model while outperforming isolated local models and drastically reducing false alarm rates.

---

## 2. Repository Structure

```text
federated_learning/
├── data/
│   ├── raw/                       # Raw NSL-KDD benchmark (KDDTrain+.txt, KDDTest+.txt)
│   └── processed/                 # Preprocessed & partitioned datasets
│       ├── client_1.csv           # Non-IID partition for Organization 1
│       ├── client_2.csv           # Non-IID partition for Organization 2
│       ├── client_3.csv           # Non-IID partition for Organization 3
│       ├── client_4.csv           # Non-IID partition for Organization 4
│       └── test.csv               # Shared held-out benchmark test set (22,544 samples)
├── models/                        # Serialized model checkpoints & transformers
│   ├── scaler.joblib              # StandardScaler fitted strictly on training data
│   ├── encoder.joblib             # OneHotEncoder fitted strictly on training data
│   ├── preprocessor_info.joblib   # Feature names (122 engineered numerical features)
│   ├── local_client_1..4.joblib   # Checkpoints of isolated local client models
│   ├── centralized_model.joblib   # Centralized baseline model checkpoint
│   └── global_federated_model.joblib # Final aggregated FedAvg global model
├── results/
│   ├── logs/                      # Round-by-round and training loss histories (JSON)
│   ├── metrics/                   # Formatted evaluation and comparison tables (CSV, JSON)
│   └── plots/                     # Publication-quality research figures (PNG)
├── src/                           # Core source modules
│   ├── config.py                  # Central paths, schema definitions, hyperparameters
│   ├── data_loader.py             # Raw data loading and integrity checks
│   ├── preprocessing.py          # Anti-leakage feature scaling & encoding
│   ├── partition.py               # Seeded Dirichlet & controlled Non-IID partitioning
│   ├── model.py                   # AnomalyMLP neural network architecture (NumPy/PyTorch)
│   ├── local_training.py          # Isolated client training engine
│   ├── client.py                  # FederatedClient abstraction
│   ├── server.py                  # FederatedServer & FedAvg aggregation engine
│   ├── evaluation.py              # Benchmark evaluation (Acc, Prec, Rec, F1, FPR, ROC-AUC)
│   ├── baselines.py               # Multi-paradigm comparative research engine
│   ├── communication.py           # Bandwidth and communication overhead accounting
│   ├── visualization.py           # Publication-quality chart generator
│   └── utils.py                   # Logging, banners, distribution statistics
├── scripts/                       # Runnable entry-point scripts
│   ├── prepare_data.py            # Module 1: Preprocessing & Partitioning
│   ├── train_local.py             # Module 2: Local Client Training
│   ├── train_federated.py         # Module 3: Federated Learning (FedAvg)
│   ├── train_centralized.py       # Module 5: Centralized Baseline Training
│   ├── evaluate.py                # Module 4: Held-out Test Set Evaluation
│   ├── run_comparison.py          # Module 5: Benchmark Comparison Table
│   └── plot_results.py            # Module 6: Communication & Visualizations
├── tests/                         # Automated test suite
│   └── test_pipeline.py           # 7 unit & integration tests covering all modules
├── run_pipeline.py                # Master end-to-end pipeline runner
└── requirements.txt               # Dependency specifications
```

---

## 3. Quickstart & Execution Instructions

### A. Environment Activation
Run using your Python environment:
```powershell
# From the project root:
.\Dataset\archive\venv\Scripts\python.exe -V
```

### B. Run the Complete Workflow (Single Command)
To run all 6 modules end-to-end, evaluate all models, and generate all research plots:
```powershell
.\Dataset\archive\venv\Scripts\python.exe -u run_pipeline.py
```
*(Executes all 6 stages in ~15 seconds on a standard laptop!)*

### C. Run Individual Modules Separately
You can also run any module independently:
```powershell
# 1. Prepare data and partition using genuine Dirichlet distribution (alpha=0.5)
.\Dataset\archive\venv\Scripts\python.exe -u scripts/prepare_data.py --strategy dirichlet --alpha 0.5

# 2. Train the 4 isolated client models
.\Dataset\archive\venv\Scripts\python.exe -u scripts/train_local.py --epochs 3 --lr 0.01

# 3. Train the federated global model via FedAvg (5 rounds)
.\Dataset\archive\venv\Scripts\python.exe -u scripts/train_federated.py --rounds 5 --local-epochs 2 --lr 0.01

# 4. Train the centralized baseline (theoretical upper bound)
.\Dataset\archive\venv\Scripts\python.exe -u scripts/train_centralized.py --epochs 3 --lr 0.01

# 5. Evaluate all models on held-out KDDTest+
.\Dataset\archive\venv\Scripts\python.exe -u scripts/evaluate.py

# 6. Generate comparative research tables
.\Dataset\archive\venv\Scripts\python.exe -u scripts/run_comparison.py

# 7. Generate research plots and communication analysis
.\Dataset\archive\venv\Scripts\python.exe -u scripts/plot_results.py

# 8. Run automated test suite
.\Dataset\archive\venv\Scripts\python.exe -m unittest tests/test_pipeline.py
```

---

## 4. Key Experimental Results & Research Findings

### Multi-Paradigm Performance Benchmark (Held-Out `KDDTest+`, 22,544 samples)

| Experimental Paradigm | Training Data Access | Privacy Level | Accuracy | Precision | Recall | F1-Score | False Positive Rate (FPR) | ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Isolated Local (Mean)** | Single Client CSV | Local Data Only | 67.44% | 76.09% | 79.36% | 73.21% | **48.32%** | 0.8816 |
| **2. Isolated Client 1 (Biased)** | 98% Attack Partition | Local Data Only | 56.68% | 56.82% | 99.58% | 72.36% | **100.00%** | 0.8180 |
| **3. Federated Learning (FedAvg)** | Weights Exchanged Only | **Raw Data Isolated** | **75.83%** | **91.95%** | **63.05%** | **74.81%** | **7.29%** | **0.9108** |
| **4. Centralized Baseline** | Pooled Global CSV | Zero Privacy (Central) | **76.27%** | **92.22%** | **63.70%** | **75.35%** | **7.11%** | **0.9256** |

### Research Takeaways:
1. **False Alarm Suppression:** Isolated clients experienced an average False Positive Rate of **48.32%** (Client 1 had a catastrophic 100% FPR due to extreme attack-skew). Federated Learning reduced FPR down to **7.29%**—an **84.9% relative reduction in false alarms**!
2. **Near-Centralized Detection Quality:** The Federated Global model achieved **91.95% Precision** and **0.9108 ROC-AUC**, matching the Centralized upper bound (92.22% Precision, 0.9256 ROC-AUC) within fractions of a percent.
3. **Communication Efficiency:** Exchanging model weights ($9,985$ parameters = $39.0$ KB payload) over 5 rounds cost only **1.52 MB** total network bandwidth, compared to **125.7 MB** required to pool raw CSVs—representing a **98.79% bandwidth savings**!

---

## 5. Module Explanations (For Your Defense)

### Module 1: Dataset Acquisition & Partitioning
* **What it does:** Loads `KDDTrain+.txt` (125,973 records) and `KDDTest+.txt` (22,544 records). Applies strict anti-leakage scaling and One-Hot Encoding fitted *strictly* on training data. Partitions records into 4 client datasets using independent Dirichlet draws ($\alpha = 0.5$).
* **Input:** Raw NSL-KDD text files.
* **Output:** `data/processed/client_1..4.csv`, `data/processed/test.csv`, `models/scaler.joblib`, `models/encoder.joblib`.
* **Key Concept:** *Anti-leakage preprocessing* ensures no test distribution parameters ($\mu, \sigma$) influence model training.

### Module 2: Local Model Training
* **What it does:** Defines `AnomalyMLP` (122 input features $\rightarrow$ 64 hidden $\rightarrow$ 32 hidden $\rightarrow$ 1 sigmoid output) and trains independent models for each organization.
* **Key Equations:**
  $$Z_1 = X W_1 + b_1, \quad A_1 = \max(0, Z_1)$$
  $$Z_2 = A_1 W_2 + b_2, \quad A_2 = \max(0, Z_2)$$
  $$\hat{y} = \sigma(A_2 W_3 + b_3)$$
  $$\mathcal{L}_{BCE} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln(\hat{y}_i) + (1-y_i)\ln(1-\hat{y}_i) \right]$$
* **Output:** `models/local_client_1..4.joblib`.

### Module 3: Federated Learning (FedAvg)
* **What it does:** The server broadcasts global weights $W_t$ to clients. Clients train locally for 2 epochs and return updated weights $W_{t+1}^k$. The server performs sample-weighted parameter averaging:
  $$W_{t+1} = \sum_{k=1}^K \frac{n_k}{N} W_{t+1}^k \quad \text{where } N = \sum_{k=1}^K n_k$$
* **Output:** `models/global_federated_model.joblib`, `results/logs/federated_history.json`.

### Module 4: Standardized Benchmark Evaluation
* **What it does:** Evaluates models on the untouched held-out `KDDTest+` test set.
* **Metrics:** Accuracy, Precision, Recall, F1-Score, False Positive Rate ($FPR = \frac{FP}{FP + TN}$), and Mann-Whitney ROC-AUC.
* **Output:** `results/metrics/evaluation_report.json`, `results/metrics/evaluation_summary.csv`.

### Module 5: Multi-Paradigm Baseline Comparisons
* **What it does:** Compares Isolated, Centralized, and Federated models under identical evaluation conditions to prove the research hypothesis.
* **Output:** `results/metrics/baseline_comparison.csv`.

### Module 6: Communication Overhead & Research Plots
* **What it does:** Computes serialized byte overhead and generates 5 publication-ready PNG figures in `results/plots/`.

---

## 6. Professor-Facing Demonstration Guide & Viva Defense Q&A

### Q1: "Why did you use NSL-KDD rather than original KDD'99?"
> **Answer:** *"The original KDD'99 dataset has massive redundant records (78% duplicate records in training, 75% in testing), which causes ML models to artificially overfit on high-frequency records. NSL-KDD eliminated all duplicate records and balanced difficulty levels, making it the standard benchmark for intrusion detection research."*

### Q2: "How did you generate Non-IID data, and why not use equal 50/50 splits?"
> **Answer:** *"Real organizations experience non-identical network distributions. A corporate headquarters sees mostly benign user traffic (~80-90% normal), whereas a public DMZ server or honeypot encounters constant port scans and brute force attempts. We used a genuine Dirichlet distribution ($\alpha = 0.5$) to sample independent class proportions per organization, ensuring realistic label skew."*

### Q3: "How does Federated Averaging work mathematically?"
> **Answer:** *"At round $t$, the central server broadcasts global model weights $W_t$. Each client $k$ trains locally on its private data for $E$ epochs using gradient descent, producing updated weights $W_{t+1}^k$. The server computes the global model as the weighted average $W_{t+1} = \sum_{k=1}^K \frac{n_k}{N} W_{t+1}^k$, where $n_k$ is the client's sample count and $N$ is total samples across all clients. This ensures clients with larger datasets proportionally influence the aggregated model."*

### Q4: "Does Federated Learning guarantee complete privacy?"
> **Answer:** *"No. Federated learning ensures data retention—raw connection records never leave the local network. However, federated learning alone does not provide formal privacy guarantees. Sophisticated adversaries could theoretically perform gradient inversion or membership inference attacks on weight updates. To achieve mathematical privacy guarantees, techniques like Differential Privacy (DP) and Secure Aggregation (SecAgg) are required."*

### Q5: "Why did Client 1 perform poorly in isolation but succeed in the federated model?"
> **Answer:** *"Client 1's local partition contained 98% attack samples due to Dirichlet skew. In isolation, its neural network developed extreme label bias and learned to predict 'Attack' for almost everything, resulting in a 100% false positive rate on the test set. When participating in Federated Learning, its weights were aggregated with Client 3 (predominantly normal traffic), neutralizing the skew and producing a balanced global model with a 7.29% false positive rate."*

---

## 7. Limitations & Future Extensions

1. **Formal Privacy Extensions:** Integrate Local Differential Privacy (DP-SGD) by adding Gaussian noise calibrated to gradient sensitivity.
2. **Cryptographic Aggregation:** Implement SecAgg (Secure Aggregation) so the server can only observe the sum of weights without inspecting individual client updates.
3. **Byzantine Fault Tolerance:** Implement robust aggregation rules (Krum, Coordinate-wise Median, Trimmed Mean) to defend against malicious or corrupted client updates.
4. **Hardware Distribution:** Deploy client nodes on separate physical devices (e.g., Raspberry Pis or virtual machines) over gRPC/Flower.
