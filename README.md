# WireGuard ML-IDS — Two-Stage Network Intrusion Classification Pipeline

An end-to-end, leakage-free **two-stage Machine Learning Intrusion Detection & Attack Classification pipeline** built on the **CICIDS2017** dataset (**2,830,743 bidirectional network flows**). Rather than relying on a single monolithic classifier, this pipeline pairs a high-speed **Stage 1 Binary Perimeter Classifier** wrapped in a **3-way triage router** (`BENIGN` / `SUSPICIOUS` / `ATTACK`) with a **Stage 2 7-Family Multi-Class Attack Classifier**—all serialized into **4.29 MB** of compact production artifacts.

---

## Architecture

```text
Incoming Network Flows (49 selected features)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│  Shared Leak-Free Preprocessor (preprocessor.joblib)      │
│  VarianceThreshold → Median Imputer → RobustScaler (fp32) │
└───────────────────────────┬───────────────────────────────┘
                            │  (Transformed once!)
                            ▼
┌───────────────────────────────────────────────────────────┐
│  Stage 1: Binary LightGBM Perimeter Filter (2.03 MB)      │
│  3-Way Triage Router (route_siem_flows)                   │
│   • p < 0.20         → BENIGN     (83.03% cleared)        │
│   • 0.20 ≤ p < 0.50  → SUSPICIOUS (Borderline → Stage 2)  │
│   • p ≥ 0.50         → ATTACK     (High-Conf  → Stage 2)  │
└───────────────────────────┬───────────────────────────────┘
                            │  Only escalated flows (16.97%)
                            ▼
┌───────────────────────────────────────────────────────────┐
│  Stage 2: 7-Family Multi-Class LightGBM (2.26 MB)         │
│  DoS | DDoS | PortScan | BruteForce | Web Attack |        │
│  Bot | Infiltration/Heartbleed                            │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
     Final Output: Stage1_Decision + Stage2_Family + Confidence
```

---

## Key Engineering Highlights

- **Zero-Duration Audit (Why `df.dropna()` Fails):** Auditing the `2,867` zero-duration flows revealed that `Flow Bytes/s == NaN` (`0/0` empty TCP control bursts) is **69.88% `DoS Hulk`** (~8.6x above its 8.16% base rate). Instead of dropping those rows, the pipeline preserves the signal via an engineered `is_zero_duration_flow` indicator before unifying `±Inf → NaN` and imputing with training-set medians.
- **Strict Zero-Leakage Wall:** Removed `308,381` exact duplicates prior to two-stage stratified 70/15/15 splitting (`2,522,362` unique flows, verified zero index overlap). Correlation pruning, variance filtering, median imputation, and `RobustScaler` are fit exclusively on `X_train`.
- **Target-Aware Correlation Pruning (`|r| > 0.95`):** Replaced the textbook upper-triangle one-liner (which suffers from CSV column-order bias and cascading over-dropping on feature chains) with a train-only `y_train` tie-breaker. This kept **49 features**, making 7 direct swaps for stronger predictors and rescuing the packet-length mean/spread cluster (`Bwd Packet Length Mean`, `Bwd Packet Length Std`, `Packet Length Std`).
- **3-Way Classification Routing:** Categorizes Stage 1 probabilities into `ATTACK` ($p \ge 0.50$), `SUSPICIOUS` ($0.20 \le p < 0.50$), and `BENIGN` ($p < 0.20$), keeping high-confidence FPR below 0.10% while isolating borderline intrusions instead of forcing a single 0.50 cutoff.
- **Shared Single-Pass Transform for Stage 2:** Stage 2 trains strictly on attack flows (`425,878` rows consolidated into 7 attack families) and reuses Stage 1's fitted `preprocessor.joblib` and `final_features.json` without refitting.

---

## Benchmark Results (Unseen Test Sets)

### Stage 1 — Binary Perimeter Classifier (`X_test`: 378,355 flows)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Recall (Perimeter Gate, $p \ge 0.20$)** | **99.98%** | Only 13 missed attacks out of 63,882 |
| **Precision** | **99.47%** | 338 total perimeter false positives |
| **F1-Score / PR-AUC** | **0.9973 / 0.9999** | Benchmarked against Logistic Regression, Random Forest, XGBoost |
| **Perimeter FPR ($p \ge 0.20$)** | **0.1075%** | High-confidence `ATTACK` ($p \ge 0.50$) FPR: **0.0998%** (314 FP) |
| **Traffic Cleared Before Stage 2** | **83.03%** | 314,148 benign flows bypass Stage 2; 32 flows routed to `SUSPICIOUS` (8 attacks saved) |
| **Throughput / Artifact Size** | **~378k flows/sec** | `1.000s` CPU batch inference · `2.03 MB` (`lgbm_ids_model.joblib`) |

### Stage 2 — 7-Family Multi-Class Classifier (`X_test_mc`: 63,882 attack flows)

| Attack Family | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `Bot` | 1.0000 | 1.0000 | 1.0000 | 293 |
| `BruteForce` | 1.0000 | 1.0000 | 1.0000 | 1,373 |
| `DDoS` | 0.9999 | 1.0000 | 1.0000 | 19,202 |
| `DoS` | 0.9998 | 0.9998 | 0.9998 | 29,063 |
| `Infiltration/Heartbleed` | 1.0000 | 0.7143 | 0.8333 | 7 |
| `PortScan` | 0.9997 | 0.9996 | 0.9996 | 13,623 |
| `Web Attack` | 0.9847 | 1.0000 | 0.9923 | 321 |
| **Macro Avg** | **0.9977** | **0.9591** | **0.9750** | **63,882** |
| **Weighted Avg** | **0.9998** | **0.9998** | **0.9998** | **63,882** |

- **Total Stage 2 Test Errors:** `15` out of `63,882` flows (**99.98% Accuracy**).
- **Throughput / Artifact Size:** `0.367s` (~174k flows/sec on CPU) · `2.26 MB` (`lgbm_multiclass_model.joblib`).

---

## Repository Structure

```text
ml-ids-siem/
├── models/
│   ├── preprocessor.joblib                 # Fitted Stage 1/2 shared preprocessing pipeline
│   ├── final_features.json                 # Exact ordered list of 49 surviving features
│   ├── lgbm_ids_model.joblib               # Stage 1 binary LightGBM classifier (2.03 MB)
│   ├── model_metadata.json                 # Stage 1 thresholds (0.20 / 0.50) & test metrics
│   ├── lgbm_multiclass_model.joblib        # Stage 2 7-family LightGBM classifier (2.26 MB)
│   └── multiclass_metadata.json            # Stage 2 class mapping & test metrics
├── notebooks/
│   ├── 01_eda_and_audit.ipynb              # Integrity audit, zero-duration label analysis, EDA plots
│   ├── 02_preprocessing.ipynb              # Pre-split structural hygiene → clean_audit.parquet
│   ├── 03_preprocessing_pipeline.ipynb     # Stratified 70/15/15 split, target-aware pruning, pipeline
│   ├── 04_model_training.ipynb             # 4-model benchmark, threshold sweep, 3-way triage router
│   └── 05_multiclass_classification.ipynb  # Stage 2 7-family LightGBM, confusion matrix & cold-reload test
├── requirements.txt                        # Pinned Python dependencies
└── .gitignore
```

> **Note:** Raw CICIDS2017 CSVs (`data/raw/`) and processed `.parquet`/`.npy` splits (`data/processed/`) are excluded via `.gitignore` due to GitHub file size limits.

---

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Reproduce the Pipeline

Download the **CICIDS2017 `MachineLearningCVE`** CSV archive into `data/raw/MachineLearningCVE/`, then run the notebooks in order:

1. `notebooks/01_eda_and_audit.ipynb`
2. `notebooks/02_preprocessing.ipynb`
3. `notebooks/03_preprocessing_pipeline.ipynb`
4. `notebooks/04_model_training.ipynb`
5. `notebooks/05_multiclass_classification.ipynb`

### 3. Cold-Reload Production Inference

All six production artifacts in `models/` are self-contained and ready for inference without retraining:

```python
import json
import joblib

preprocessor = joblib.load("models/preprocessor.joblib")
stage1_model = joblib.load("models/lgbm_ids_model.joblib")
stage2_model = joblib.load("models/lgbm_multiclass_model.joblib")

with open("models/final_features.json") as f:
    feature_cols = json.load(f)
with open("models/model_metadata.json") as f:
    s1_meta = json.load(f)
with open("models/multiclass_metadata.json") as f:
    s2_meta = json.load(f)
```

---

## Caveats & Future Work

- **Benchmark Scope:** CICIDS2017 is a controlled lab capture; real enterprise networks exhibit continuous covariate drift, evolving encryption, and novel tooling. Offline metrics validate a leak-free classification pipeline rather than zero-maintenance production immunity.
- **Next Steps:**
  1. Wrap `run_siem_pipeline` into a containerized **FastAPI microservice** exposing batch and single-flow JSON endpoints.
  2. Connect classification outputs (`Stage1_Decision`, `Stage2_Family`, confidence scores) to a downstream SIEM/alerting pipeline (**Wazuh / Elasticsearch / Splunk**).
  3. Benchmark frozen artifacts on **CSE-CIC-IDS2018** and live **Zeek / CICFlowMeter** telemetry to quantify feature drift.
