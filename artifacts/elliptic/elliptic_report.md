# Elliptic Bitcoin Real-World Experiment Report

- **Nodes:** `203,769` | **Directed Edges:** `234,355` | **Time Steps:** `49`
- **Train (`t=1..30`):** `26,905` (10.98% illicit) | **Val (`t=31..34`):** `2,989` (17.00%) | **Test (`t=35..49`):** `16,670` (6.50%)

## 1. Baseline Comparison (Traditional ML vs. GNN)
| Model | Family | PR-AUC | ROC-AUC | Precision | Recall | F1 | Recall@1%FPR | Train (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM | Traditional ML | 0.8000 | 0.9348 | 0.8340 | 0.7285 | 0.7777 | 0.7285 | 16.1 |
| Random Forest | Traditional ML | 0.7888 | 0.9302 | 0.7966 | 0.7267 | 0.7600 | 0.7239 | 12.8 |
| GraphShield Hybrid | Hybrid | 0.7846 | 0.9174 | 0.9264 | 0.7202 | 0.8104 | 0.7295 | 0.0 |
| XGBoost | Traditional ML | 0.6420 | 0.8899 | 0.5507 | 0.7322 | 0.6286 | 0.4201 | 2.6 |
| GATv2 | GNN | 0.5385 | 0.8799 | 0.5795 | 0.4746 | 0.5218 | 0.3555 | 203.1 |
| GCN | GNN | 0.4981 | 0.8838 | 0.4733 | 0.5309 | 0.5004 | 0.3149 | 130.3 |
| GraphSAGE | GNN | 0.4562 | 0.8828 | 0.5429 | 0.4386 | 0.4852 | 0.2705 | 228.3 |
| Logistic Regression | Traditional ML | 0.2441 | 0.8560 | 0.1953 | 0.7285 | 0.3080 | 0.0102 | 3.2 |

## 2. Ablation Study (Graph Features Contribution)
| Model | Feature Set | PR-AUC | Δ vs Local | F1 |
| :--- | :--- | :---: | :---: | :---: |
| Logistic Regression | Local (93) | 0.2023 | +0.0000 | 0.4197 |
| Logistic Regression | Local + Eng. Graph (113) | 0.3335 | +0.1312 | 0.4795 |
| Logistic Regression | Elliptic All (165) | 0.2118 | +0.0095 | 0.3288 |
| Logistic Regression | Full (185) | 0.2441 | +0.0418 | 0.3080 |
| Random Forest | Local (93) | 0.7803 | +0.0000 | 0.7516 |
| Random Forest | Local + Eng. Graph (113) | 0.7796 | -0.0007 | 0.7649 |
| Random Forest | Elliptic All (165) | 0.7890 | +0.0087 | 0.7443 |
| Random Forest | Full (185) | 0.7888 | +0.0085 | 0.7600 |
| XGBoost | Local (93) | 0.7673 | +0.0000 | 0.7581 |
| XGBoost | Local + Eng. Graph (113) | 0.7374 | -0.0299 | 0.6590 |
| XGBoost | Elliptic All (165) | 0.7749 | +0.0076 | 0.7264 |
| XGBoost | Full (185) | 0.6420 | -0.1253 | 0.6286 |
| LightGBM | Local (93) | 0.7527 | +0.0000 | 0.7100 |
| LightGBM | Local + Eng. Graph (113) | 0.7803 | +0.0276 | 0.7557 |
| LightGBM | Elliptic All (165) | 0.7596 | +0.0069 | 0.7172 |
| LightGBM | Full (185) | 0.8000 | +0.0473 | 0.7777 |

## 3. Temporal Windows (Future Unseen Transactions)
| Model | Window | Illicit | PR-AUC | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | Early (35-39) | 447 | 0.9524 | 0.8858 | 0.9195 | 0.9023 |
| Random Forest | Mid (40-44) | 515 | 0.7962 | 0.7991 | 0.7262 | 0.7609 |
| Random Forest | Late (45-49) | 121 | 0.0527 | 0.0357 | 0.0165 | 0.0226 |
| XGBoost | Early (35-39) | 447 | 0.8812 | 0.6943 | 0.9195 | 0.7911 |
| XGBoost | Mid (40-44) | 515 | 0.5841 | 0.5481 | 0.7417 | 0.6304 |
| XGBoost | Late (45-49) | 121 | 0.0349 | 0.0000 | 0.0000 | 0.0000 |
| LightGBM | Early (35-39) | 447 | 0.9585 | 0.9278 | 0.9195 | 0.9236 |
| LightGBM | Mid (40-44) | 515 | 0.8075 | 0.8139 | 0.7301 | 0.7697 |
| LightGBM | Late (45-49) | 121 | 0.0637 | 0.0488 | 0.0165 | 0.0247 |
| GCN | Early (35-39) | 447 | 0.6196 | 0.4953 | 0.7025 | 0.5809 |
| GCN | Mid (40-44) | 515 | 0.5009 | 0.5172 | 0.4971 | 0.5069 |
| GCN | Late (45-49) | 121 | 0.0665 | 0.0562 | 0.0413 | 0.0476 |
| GraphSAGE | Early (35-39) | 447 | 0.4851 | 0.5241 | 0.5839 | 0.5524 |
| GraphSAGE | Mid (40-44) | 515 | 0.5488 | 0.6283 | 0.4136 | 0.4988 |
| GraphSAGE | Late (45-49) | 121 | 0.0564 | 0.0263 | 0.0083 | 0.0126 |
| GATv2 | Early (35-39) | 447 | 0.6288 | 0.5352 | 0.6130 | 0.5714 |
| GATv2 | Mid (40-44) | 515 | 0.5661 | 0.6819 | 0.4621 | 0.5509 |
| GATv2 | Late (45-49) | 121 | 0.0520 | 0.0769 | 0.0165 | 0.0272 |

## 4. Generalization Gap (Random Split vs. Temporal Future Split)
| Model | Random PR-AUC | Temporal PR-AUC | Δ PR-AUC Drop | Random F1 | Temporal F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8046 | 0.2441 | +0.5605 | 0.7984 | 0.3080 |
| Random Forest | 0.9778 | 0.7888 | +0.1890 | 0.9373 | 0.7600 |
| XGBoost | 0.9835 | 0.6420 | +0.3415 | 0.9533 | 0.6286 |
| LightGBM | 0.9842 | 0.8000 | +0.1842 | 0.9530 | 0.7777 |

## 5. Scalability on Full 203,769-Node Graph (GraphSAGE, CPU)
| Inference Mode | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (QPS) | p95 Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full-Graph (FP32) | 605.758 | 746.167 | 898.598 | 1.6 | 1.00x |
| 2-Hop Ego (FP32) | 5.234 | 7.320 | 10.431 | 155.8 | 101.94x |
| 2-Hop Ego + LRU Cache | 4.323 | 5.443 | 5.892 | 307.9 | 137.09x |
| Batch Amortized | 5.906 | 6.239 | 6.266 | 174.7 | 119.59x |
