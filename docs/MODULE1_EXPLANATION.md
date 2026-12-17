# Module 1: Dataset Acquisition & Partitioning

This document directly maps to your project syllabus requirements for **Module 1**:

> **Module 1: Dataset Acquisition & Partitioning**
> 1. Download and clean a public labelled network traffic dataset (NSL-KDD).
> 2. Encode categorical features and normalize numerical features.
> 3. Split into 3–4 client partitions and a shared held-out test set.

---

## 1. What We Did for Each Milestone

### Milestone 1: Download & Clean Public Labelled Dataset (NSL-KDD)
- **Dataset Acquired**: NSL-KDD (`KDDTrain+.txt` and `KDDTest+.txt`).
- **Data Integrity Audit**:
  - Training records: **125,973** connection records.
  - Testing records: **22,544** connection records.
  - Missing values (`NaN`): **0 nulls** in both sets (verified clean).
- **Network Feature Mapping**:
  - Assigned all 41 network traffic feature names.
  - Identified and isolated `difficulty_level` (column 43) because it is an evaluation score from historical KDD classifiers, not a network traffic feature.
- **Binary Anomaly Classification**:
  - Target label mapped: `normal` $\rightarrow 0$, any attack $\rightarrow 1$.
  - Original attack names preserved in `raw_label` for auditing.

### Milestone 2: Encode Categorical Features & Normalize Numerical Features
- **Categorical Feature Encoding**:
  - NSL-KDD has 3 categorical features: `protocol_type` (tcp, udp, icmp), `service` (70 services), and `flag` (11 connection flags).
  - Encoded using `OneHotEncoder(handle_unknown='ignore')`, creating **84 binary indicator columns**.
  - No artificial ordering was imposed (e.g., tcp=1, udp=2 was avoided).
- **Numerical Feature Normalization**:
  - 34 continuous/rate features (e.g. `src_bytes`, `duration`, `serror_rate`) were standardized using `StandardScaler` to have mean $\mu = 0$ and standard deviation $\sigma = 1$.
  - 4 native binary flags (`land`, `logged_in`, `is_host_login`, `is_guest_login`) were preserved as $0/1$.
  - **Total Model Features**: **122 engineered numerical features**.
- **Strict Anti-Leakage Protocol**:
  - `StandardScaler` and `OneHotEncoder` were fitted **strictly on `KDDTrain+` only**.
  - The held-out test set `KDDTest+` was transformed using these pre-fitted objects with zero knowledge leakage.
  - Serialized to `models/scaler.joblib` and `models/encoder.joblib`.

### Milestone 3: Split into 4 Client Partitions & Shared Held-Out Test Set
- **Simulated Organizations**: Partitioned the 125,973 training records into 4 independent client organizations:
  - **Client 1 (Corporate HQ)**: 81.36% Normal, 18.64% Attack (predominantly benign traffic).
  - **Client 2 (Campus Network)**: 59.38% Normal, 40.62% Attack (balanced traffic).
  - **Client 3 (Web Services DMZ)**: 41.79% Normal, 58.21% Attack (elevated attack/probing rate).
  - **Client 4 (Security Perimeter)**: 30.88% Normal, 69.12% Attack (heavy attack concentration).
- **Non-IID Heterogeneity**: Uses label-skewed distribution so each client organization sees a genuinely different traffic profile.
- **Privacy Principle**: Raw client datasets remain completely isolated. No client shares its raw CSV with any other client or the server.
- **Saved Datasets in `data/processed/`**:
  - `client_1.csv` (31,453 records)
  - `client_2.csv` (31,754 records)
  - `client_3.csv` (32,230 records)
  - `client_4.csv` (30,536 records)
  - `test.csv` (22,544 held-out evaluation records)

---

## 2. Verified Summary Table

| Dataset / Partition | Total Records | Normal Count | Attack Count | % Normal | % Attack | Role in Simulation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Client 1** | 31,453 | 25,590 | 5,863 | 81.36% | 18.64% | Simulated Corporate Intranet |
| **Client 2** | 31,754 | 18,856 | 12,898 | 59.38% | 40.62% | Simulated University Campus |
| **Client 3** | 32,230 | 13,468 | 18,762 | 41.79% | 58.21% | Simulated Public Web DMZ |
| **Client 4** | 30,536 | 9,429 | 21,107 | 30.88% | 69.12% | Simulated Financial Perimeter |
| **Held-Out Test Set** | 22,544 | 9,711 | 12,833 | 43.08% | 56.92% | Shared Global Benchmark |

---

## 3. How to Run the Demonstration

From your project root (`c:\Users\Admin\Documents\federated_learning`), execute:

```powershell
Dataset\archive\venv\Scripts\python.exe -u scripts/prepare_data.py
```

This runs all 3 milestones in under 10 seconds and prints the complete verification report.

---

## 4. Viva / Defense Questions a Professor Might Ask

### Q1: "Why did you use NSL-KDD instead of the original KDD'99?"
**Answer:**
> *"The original KDD'99 dataset suffered from massive duplicate records (~78% in train and ~75% in test), which caused machine learning models to be heavily biased toward frequent records. NSL-KDD is the refined benchmark that eliminated all redundant records and balanced the difficulty levels, making it the accepted academic standard for intrusion detection research."*

### Q2: "Why do you have 122 features when NSL-KDD only has 41 features?"
**Answer:**
> *"The raw dataset has 41 network features, but 3 of them are categorical: protocol_type (tcp, udp, icmp), service (70 services like http, smtp, ftp), and flag (11 TCP connection flags). Machine learning models cannot process raw strings. We applied One-Hot Encoding with handle_unknown='ignore', which converts these discrete values into 84 binary indicator columns. Combined with the 34 standardized numerical features and 4 binary flags, this yields exactly 122 numeric features."*

### Q3: "How did you prevent data leakage in your preprocessing?"
**Answer:**
> *"Data leakage occurs when test set distribution statistics inadvertently leak into the training process. We strictly avoided this by fitting both our StandardScaler and OneHotEncoder exclusively on the training data. The held-out test dataset was transformed strictly using the already-fitted transformers. Furthermore, we dropped column 43 ('difficulty_level') so that historical benchmark metadata is never used as an input feature."*

### Q4: "What does Non-IID mean and why is it important for your 4 clients?"
**Answer:**
> *"Non-IID stands for Non-Independent and Identically Distributed. In the real world, different organizations do not experience the exact same network traffic distribution. A corporate bank intranet will see mostly benign user sessions (~80% normal), whereas a public e-commerce server or security perimeter experiences frequent port scans and brute-force attempts (~60-70% attack). If we just split data randomly into identical 50/50 splits, that would be unrealistic IID data. By creating non-IID partitions, we test whether Federated Learning can genuinely learn from heterogeneous, real-world organizations."*

### Q5: "Is any raw network traffic transmitted between the clients?"
**Answer:**
> *"No. Each client's traffic data is saved into its own local file (client_1.csv, client_2.csv, client_3.csv, client_4.csv). In our federated learning architecture, each client only trains locally on its own file. Only model parameter updates (weights and biases) will be transmitted to the central FedAvg server."*
