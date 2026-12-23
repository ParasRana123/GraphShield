# GraphShield — Graph-Based Financial Fraud Detection & GraphRAG System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-PyG-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost%20%26%20LightGBM-Benchmarked-059669)
![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge%20Graph-008CC1?logo=neo4j&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-10%20passed-22C55E)

**GraphShield** is an end-to-end, graph-based financial fraud detection and investigation system combining **Graph Neural Networks (GCN, GATv2, GraphSAGE)**, **gradient-boosted baselines (XGBoost, LightGBM)**, a **Neo4j Transaction Knowledge Graph** (with an in-memory NetworkX mirror), an **evidence-grounded GraphRAG investigator**, and a **low-latency FastAPI risk-scoring service**.

---

## Architecture

```mermaid
flowchart LR
    A["Transaction Network<br/>(Accounts, Devices, IPs, Merchants)"] --> B["Feature Engineering<br/>Tabular (24) + Graph (21)"]
    A --> C["PyG Graph Builder<br/>Stratified Splits & Train-Only Scaling"]
    B --> D["XGBoost / LightGBM<br/>Tabular & Graph-Enriched"]
    C --> E["GNN Models<br/>GCN · GATv2 · GraphSAGE<br/>(Focal Loss)"]
    D --> F["Unified Evaluation<br/>PR-AUC · Precision · Recall · F1 · Recall@1%FPR"]
    E --> F
    E --> G["Risk Fusion & Serving<br/>2-Hop Ego + LRU Cache + FastAPI"]
    D --> G
    A --> H["Transaction Knowledge Graph<br/>Neo4j (Cypher) / NetworkX"]
    F --> H
    H --> I["GraphRAG Pipeline<br/>Motif Detection + Hybrid Retrieval<br/>+ Grounded SAR Report"]
```

---

## Key Features

- **Realistic Imbalanced Financial Network Generator (`src/graphshield/data/`)**
  - Multi-entity schema: `Account`, `Device`, `IP`, `Merchant`, and `Transaction`.
  - Plants four classic AML/fraud typologies alongside hard negatives (legitimate high-value transfers, household device/IP sharing, benign loops):
    1. **Smurfing / fan-out → fan-in** (structured amounts just below `$10,000`).
    2. **Circular laundering cycles** (`A → B → C → D → A`).
    3. **Rapid layering chains** (tight time-window pass-throughs).
    4. **Shared-device / shared-IP mule clusters** (emulators & VPN/proxy infrastructure).
  - Includes loaders for CSV exports and the public **Elliptic Bitcoin** dataset format (`load_elliptic_dataset`).

- **GNN & GBDT Modeling (`src/graphshield/models/`, `src/graphshield/training/`)**
  - **GCN**, **edge-aware multi-head GATv2** (with attention-weight extraction), and **GraphSAGE** with residual connections, `LayerNorm`, dropout, **Focal Loss**, cosine LR annealing, and PR-AUC early stopping.
  - **XGBoost** & **LightGBM** evaluated on both **tabular-only (24 features)** and **graph-enriched (45 features)** representations for an apples-to-apples ablation.
  - Validation-set **F1** and **cost-sensitive threshold calibration**.

- **Transaction Knowledge Graph & GraphRAG (`src/graphshield/kg/`, `src/graphshield/graphrag/`)**
  - Production **Neo4j** driver with idempotent constraints/indexes, batched `UNWIND` ingestion, `docker-compose.yml`, and curated fraud-hunting Cypher library (`queries.cypher`).
  - Zero-dependency **NetworkX mirror** so investigations and tests run out-of-the-box without a live database.
  - **GraphRAG Investigator**: extracts bounded k-hop subgraphs, detects structural fraud motifs, ranks evidence with **hybrid structural + TF-IDF lexical scoring**, and synthesizes **citation-verified investigation reports** (optional OpenAI hook via `OPENAI_API_KEY` with deterministic grounded fallback).

- **Optimized Inference & Serving (`src/graphshield/serving/`)**
  - Precomputed incoming adjacency list for `O(|subgraph|)` 2-hop ego extraction, `torch.inference_mode()`, bounded LRU score cache, optional INT8 dynamic quantization, and batch scoring.
  - **Risk Fusion Scorer**: combines GNN + GBDT + graph-motif signals into calibrated `0–100` risk scores, tiers (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`), recommended actions, and reason codes.
  - **FastAPI** endpoints: `GET /health`, `GET /metrics`, `POST /score/account`, `POST /score/batch`, and `POST /investigate/{account_id}`.

---

## Real Benchmark Results

Dataset generated with `configs/default.yaml` (`seed=42`, CPU):
- **3,000 accounts** (`221` fraudulent — **7.37%** account fraud rate)
- **16,347 transactions** (`293` fraudulent — **1.79%** transaction fraud rate)
- **55,148 graph edges** (forward/reverse transaction edges + capped shared-device/IP affinity edges)
- Stratified split: `1,800` train / `600` val / `600` test nodes (train-only `StandardScaler`)

### Detection Performance (Test Split)

| Model | Family | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall@1%FPR | Threshold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Graph)** | GBDT | **0.8956** | **0.9789** | 0.7170 | **0.8636** | 0.7835 | **0.7500** | 0.445 |
| GraphShield Ensemble | Hybrid | 0.8872 | 0.9748 | 0.8824 | 0.6818 | 0.7692 | 0.7273 | 0.634 |
| **XGBoost (Graph)** | GBDT | 0.8866 | 0.9762 | 0.7551 | 0.8409 | **0.7957** | 0.7273 | 0.471 |
| **GATv2** | GNN | 0.8643 | 0.9670 | **0.8857** | 0.7045 | 0.7848 | 0.7273 | 0.650 |
| GCN | GNN | 0.8157 | 0.9596 | 0.8056 | 0.6591 | 0.7250 | 0.6364 | 0.655 |
| LightGBM (Tabular) | GBDT | 0.8115 | 0.9633 | 0.8108 | 0.6818 | 0.7407 | 0.6364 | 0.687 |
| GraphSAGE | GNN | 0.7879 | 0.9619 | 0.8571 | 0.5455 | 0.6667 | 0.5682 | 0.968 |
| XGBoost (Tabular) | GBDT | 0.7859 | 0.9632 | 0.7317 | 0.6818 | 0.7059 | 0.5227 | 0.673 |

**Key Takeaways:**
- Adding graph topology yields **+0.078 PR-AUC** for `GATv2` over tabular `XGBoost` (`0.8643` vs `0.7859`) and **+0.084 PR-AUC** for graph-enriched `LightGBM` over tabular `LightGBM` (`0.8956` vs `0.8115`).
- `GATv2` achieves the **highest precision (`0.8857`)** with strong `Recall@1%FPR` (`0.7273`), drastically reducing false-positive analyst alerts compared to tabular baselines (`0.5227` Recall@1%FPR for tabular XGBoost).
- `XGBoost (Graph)` achieves the highest F1 (`0.7957`), while `LightGBM (Graph)` leads PR-AUC (`0.8956`) and Recall (`0.8636`).

![Model Comparison](artifacts/plots/model_comparison.png)
![Precision-Recall Curves](artifacts/plots/pr_curves.png)
![Confusion Matrices](artifacts/plots/confusion_matrices.png)
![GNN Training Curves](artifacts/plots/gnn_training_curves.png)

---

## Inference Optimization & p95 Latency Benchmark

Measured on CPU with `GraphSAGE` (`3,000` nodes, `55,148` edges, `150` requests with 50% repeat burst traffic):

| Inference Mode | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (QPS) | p95 Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full-Graph (FP32) | 37.647 | 53.067 | 94.066 | 24.8 | 1.00x |
| **2-Hop Ego (FP32)** | **12.224** | **15.185** | **15.990** | **80.6** | **3.49x** |
| 2-Hop Ego (INT8) | 13.515 | 16.041 | 17.500 | 74.6 | 3.31x |
| **2-Hop Ego + LRU Cache** | **11.356** | **15.581** | **17.115** | **113.5** | **3.41x** |
| **Batch-64 Amortized** | **0.668** | **0.711** | **0.717** | **1,510.5** | **74.64x** |

- **LRU cache hit rate:** `30.7%` (raising throughput to `113.5 QPS` — **4.58x** vs full-graph baseline).
- **Numerical fidelity:** mean `|prob_full - prob_ego| = 0.00013`.
- **INT8 note:** dynamic quantization adds slight dequant/quant overhead on small `64`-dim CPU layers, making FP32 2-hop ego extraction faster at this model size — INT8 pays off at larger hidden dimensions.

![Latency Comparison](artifacts/plots/latency_comparison.png)

---

## Sample GraphRAG Investigation Output

Running `python scripts/run_graphrag.py` investigated the top-flagged entity **`ACC_00566`** (`99.6 / 100`, **`CRITICAL`**) with **`100.0%` citation grounding rate**:

- **[HIGH] HIGH_RISK_COUNTERPARTIES** — Connected within 2 hops to 7 elevated-risk accounts (`ACC_01522`, `ACC_01716`, `ACC_00356`, `ACC_02731`, `ACC_00335`, `ACC_00119`).
- **[CRITICAL] CIRCULAR_LAUNDERING_CYCLE** — Detected 2 directed cycles returning funds to `ACC_00566` (`ACC_01522 → ACC_00356 → ACC_00566 → ACC_01716 → ACC_01522`).
- **[HIGH] STRUCTURING_SMURFING** — 2 transactions structured just below `$10,000` totaling `$17,237.48` (`TX_016181`, `TX_016182`).
- **[MEDIUM] RAPID_LAYERING_PASS_THROUGH** — Forwarded `75%–105%` of inbound funds within 1 time step (`TX_016181` → `TX_016182`).
- **[MEDIUM] SHARED_DEVICE_CLUSTER** — Device `DEV_00566` shared with `ACC_01766` and `ACC_02966`.

Full report: [artifacts/reports/investigation_ACC_00566.md](artifacts/reports/investigation_ACC_00566.md)

![GraphRAG Subgraph](artifacts/plots/subgraph_ACC_00566.png)

---

## Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/ParasRana123/GraphShield.git
cd GraphShield

python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Linux / macOS
# source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Run Benchmark, GraphRAG & Latency Profiler

```bash
# Train & benchmark GCN, GATv2, GraphSAGE, XGBoost, LightGBM + generate plots
python scripts/run_benchmark.py

# Run evidence-grounded GraphRAG investigation on top-flagged account
python scripts/run_graphrag.py

# Profile p50/p95/p99 latency across inference optimization strategies
python scripts/run_latency_bench.py --arch sage --n-requests 150
```

### 3. (Optional) Start Neo4j Knowledge Graph

```bash
docker compose up -d neo4j
python scripts/ingest_neo4j.py
```

Neo4j Browser is available at `http://localhost:7474` (default credentials: `neo4j` / `graphshield_password`, configurable via `.env`).

### 4. Start FastAPI Risk-Scoring Service

```bash
python scripts/serve.py --host 127.0.0.1 --port 8000
```

Example request:
```bash
curl -X POST http://127.0.0.1:8000/score/account \
  -H "Content-Type: application/json" \
  -d '{"account_id": "ACC_00566", "use_cache": true}'
```

### 5. Run Test Suite

```bash
pytest -v
```

---

## Repository Structure

```text
GraphShield/
├── .github/workflows/ci.yml        # GitHub Actions CI (pytest)
├── configs/default.yaml            # Dataset, GNN, GBDT, Neo4j, GraphRAG & serving config
├── docker-compose.yml              # Neo4j 5.20 Community Edition
├── scripts/
│   ├── run_benchmark.py            # End-to-end GNN vs. GBDT benchmark
│   ├── run_graphrag.py             # GraphRAG investigation runner
│   ├── run_latency_bench.py        # p50/p95/p99 inference latency benchmark
│   ├── ingest_neo4j.py             # Batched UNWIND Neo4j loader
│   └── serve.py                    # FastAPI server launcher
├── src/graphshield/
│   ├── data/                       # Network generator, feature engineering, PyG builder, loaders
│   ├── models/                     # GCN, GATv2, GraphSAGE, FocalLoss, XGBoost, LightGBM
│   ├── training/                   # Trainer loop, early stopping, F1/cost threshold tuning
│   ├── evaluation/                 # Metrics, plots, unified benchmark runner
│   ├── kg/                         # Neo4j client, Cypher query library, NetworkX mirror
│   ├── graphrag/                   # Motif detector, hybrid retriever, grounded synthesizer
│   └── serving/                    # Risk fusion, optimized engine, FastAPI app, latency profiler
├── artifacts/                      # Saved benchmark results, plots, and sample GraphRAG reports
└── tests/                          # Unit & integration tests (10 passing)
```

---

## License

MIT License — built by Paras Rana.
