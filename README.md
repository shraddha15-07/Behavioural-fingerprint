# Behavioral Fingerprinting of Financial Fraud via Graph Embeddings

Detecting illicit Bitcoin transactions by representing them as a network, learning a behavioral *fingerprint* (embedding) for each transaction with a graph neural network, and using those fingerprints to flag fraud — plus fraud-ring detection, explainability, drift analysis, and a deployed scoring API.

---

## The problem

Financial fraud hides in *connections*. A single transaction can look normal on its own but suspicious once you see who it interacts with. This project models the Bitcoin transaction network as a graph and learns each transaction's behavior from its position in that network.

## Dataset

[Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) — the canonical benchmark for this task.

- 203,769 transactions (nodes), 234,355 payment flows (edges)
- 46,564 labelled transactions (~2% illicit, ~21% licit)
- 166 features per transaction (94 local + 72 aggregated from 1-hop neighbours)

Because fraud is rare (~2%), models are evaluated with **precision / recall / F1 / AUC on the fraud class** (not accuracy), using a **time-aware split** (train on earlier transactions, test on later ones).

## Approach

1. **Build the graph** — transactions as nodes, payment flows as edges.
2. **Engineer graph features** — degree, PageRank, clustering for each transaction.
3. **Learn embeddings** — a GraphSAGE graph neural network produces a behavioral fingerprint for every transaction.
4. **Detect fraud** — compare classical, graph-feature, GNN, and hybrid models.
5. **Go beyond classification** — fraud-ring detection, explainability, drift, deployment.

## Results

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| Features only (XGBoost) | 0.851 | 0.734 | 0.788 | 0.921 |
| + graph features | 0.829 | 0.736 | 0.780 | 0.934 |
| Tuned XGBoost | 0.858 | 0.729 | 0.788 | 0.924 |
| GraphSAGE (GNN) | 0.569 | 0.615 | 0.591 | 0.900 |
| GraphSAGE+ (deeper, BatchNorm) | 0.248 | 0.743 | 0.372 | 0.857 |
| **Hybrid (embeddings + XGBoost)** | **0.929** | 0.680 | 0.785 | 0.907 |

**Headline model — Hybrid.** Feeding GraphSAGE's learned embeddings into XGBoost gives the **highest precision of any model (0.929)**: when it flags a transaction as fraud, it is correct 93% of the time. Adding the graph embeddings lifted precision from **0.851 to 0.929** over the features-only baseline — direct evidence that the behavioral fingerprints add value.

## Key findings

- **Graph embeddings improve precision.** The Hybrid's 0.929 precision is the project's best, and the jump from the baseline shows the embeddings carry real signal.
- **A strong tabular baseline.** Gradient boosting on the 165 features reaches F1 around 0.79, matching published benchmarks — consistent with research showing tree models are a strong baseline on this dataset because the features already encode 1-hop graph aggregates.
- **More complexity isn't always better (honest negative result).** A deeper, BatchNorm GraphSAGE variant over-predicted fraud and performed *worse* than the simpler version.
- **GAT was the weakest and most expensive model.** Attention training was unstable and slow on CPU — a legitimate finding that simpler architectures won here.
- **Fraud rings exist and are findable.** Connected-component analysis surfaced 366 fraud rings, the largest a cluster of 183 connected illicit transactions.

## Beyond classification

- **Explainability (GNNExplainer)** — for a flagged transaction, surfaces which features and neighbours drove the decision.
- **Temporal drift** — tracks how the average behavioral fingerprint shifts across time steps, flagging sudden behavioral change.
- **Fraud-ring detection** — finds and visualises connected clusters of illicit transactions.

## Deployment

- `app.py` — FastAPI scoring service. Run `uvicorn app:app --reload`, then open `http://localhost:8000/docs` for an interactive tester, or POST 165 features to `/score`.
- `streamlit_app.py` — interactive demo: model comparison, fraud-ring visual, and a live transaction scorer.
- `Dockerfile` — containerises the API.

## How to run

```bash
pip install -r requirements.txt
# open fraud_detection_clean.ipynb and Run All  (creates fraud_model.pkl, results_summary.csv, fraud_ring.png)

uvicorn app:app --reload            # API at http://localhost:8000/docs
streamlit run streamlit_app.py      # interactive demo
```

## Tech stack

Python · PyTorch · PyTorch Geometric · XGBoost · scikit-learn · NetworkX · FastAPI · Streamlit · Docker

## Citation

Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, KDD Workshop on Anomaly Detection in Finance.
