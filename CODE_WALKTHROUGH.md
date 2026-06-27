# Code Walkthrough — Behavioral Fingerprinting Fraud Detection
## Every cell, every important line, explained for beginners

This goes through `fraud_detection_clean.ipynb` cell by cell. For each part you get: **the real code**, a **plain-language explanation of every important line**, and the **inputs/outputs** of each function. Read it next to the notebook.

A few Python/library basics used everywhere, explained once:
- `df["col"]` = one column of a table. `df.values` = that data as a plain array of numbers.
- A **boolean mask** is a list of True/False. `X[mask]` keeps only the rows where it's True. `~mask` flips True/False (so `X[~m]` = the rows where `m` is False).
- `.fit(X, y)` = "learn from this data." `.predict(X)` = "now guess." `.predict_proba(X)` = "give probabilities."
- A **tensor** is just PyTorch's version of a number array (so it can run on GPUs and do gradients).

---

## Cell 1 — Setup, imports, and the `score()` helper

```python
import pandas as pd, numpy as np, networkx as nx
import torch, torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, GATv2Conv
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import joblib

torch.manual_seed(42)
results = {}
def score(name, yt, yp, yprob):
    p,r,f = precision_score(yt,yp,zero_division=0), recall_score(yt,yp,zero_division=0), f1_score(yt,yp,zero_division=0)
    a = roc_auc_score(yt, yprob)
    results[name] = dict(precision=round(p,3), recall=round(r,3), f1=round(f,3), auc=round(a,3))
    print(f"{name}:  P={p:.3f}  R={r:.3f}  F1={f:.3f}  AUC={a:.3f}")
```

**What it does:** loads all the tools and defines one reusable scoring function.

- `import pandas ... joblib` — load the libraries: pandas (tables), numpy (arrays), networkx (graphs), torch + torch_geometric (neural nets and GNNs), sklearn (ML helpers and metrics), xgboost (the gradient-boosting model), matplotlib (plots), joblib (saving the model).
- `torch.manual_seed(42)` — fixes the randomness so every run gives the **same** numbers (reproducibility).
- `results = {}` — an empty dictionary that will collect each model's scores so we can compare them later.

**The `score()` function** (this is reused for every model):
- **Inputs:**
  - `name` — a label like `"1. Features only"`.
  - `yt` — the *true* labels (0/1) for the test transactions.
  - `yp` — the model's *predicted* labels (0/1).
  - `yprob` — the model's predicted *probability* of fraud (a number 0–1).
- **What it computes:** precision, recall, F1 (from `yt` vs `yp`), and AUC (from `yt` vs `yprob`). `zero_division=0` just avoids a crash if a model predicts no fraud at all.
- **Output:** nothing returned — it **stores** the four numbers in `results[name]` and **prints** them.

---

## Cell 2 — Load and clean the data

```python
PATH = "Data/elliptic_bitcoin_dataset/"
features = pd.read_csv(PATH+"elliptic_txs_features.csv", header=None).rename(columns={0:"txId",1:"time"})
classes  = pd.read_csv(PATH+"elliptic_txs_classes.csv")
edges    = pd.read_csv(PATH+"elliptic_txs_edgelist.csv")

data = features.merge(classes, on="txId")
data = data[data["class"] != "unknown"].copy()
data["class"] = data["class"].map({"1":1, "2":0}).astype(int)
print("Labeled transactions:", data.shape[0])
data["class"].value_counts()
```

- `PATH = ...` — where the three data files live.
- `features = pd.read_csv(...)` — reads the features file. `header=None` means the file has no column titles, so we add our own: column 0 → `txId` (the transaction ID), column 1 → `time` (the time step). The remaining 165 columns are the anonymized features.
- `classes` — reads the label file (each txId has a class: "1" illicit, "2" licit, or "unknown").
- `edges` — reads the connections (each row = one transaction paid another).
- `data = features.merge(classes, on="txId")` — glues each transaction's features to its label, matching on `txId`. **In:** two tables. **Out:** one combined table.
- `data = data[data["class"] != "unknown"]` — keeps only labelled rows (drops "unknown").
- `.map({"1":1, "2":0}).astype(int)` — converts labels to numbers: **1 = fraud, 0 = clean**.
- The last two lines print how many labelled rows there are and the count of each class.

**Output:** a clean table `data` with ~46,564 labelled transactions.

---

## Cell 3 — Quick chart of class balance

```python
classes["class"].value_counts().plot(kind="bar")
plt.title("Transaction types (1=illicit, 2=licit)"); plt.ylabel("Count"); plt.show()
```
Counts how many of each label exist and draws a bar chart. This visually shows the **imbalance** (far more clean than fraud) — the reason we use precision/recall later.

---

## Cell 4 — Build the transaction graph

```python
G = nx.from_pandas_edgelist(edges, source="txId1", target="txId2")
print("Nodes:", G.number_of_nodes(), "| Edges:", G.number_of_edges())
```
- `nx.from_pandas_edgelist(edges, source="txId1", target="txId2")` — the key line. It reads the edge table and builds a **NetworkX graph** `G`: every transaction becomes a node, every row becomes an edge between two transactions. **In:** the edges table. **Out:** a graph object `G`.
- The print confirms ~203,769 nodes and ~234,355 edges.

---

## Cell 5 — Graph structural features

```python
data["degree"]     = data["txId"].map(dict(G.degree())).fillna(0)
data["pagerank"]   = data["txId"].map(nx.pagerank(G)).fillna(0)
data["clustering"] = data["txId"].map(nx.clustering(G)).fillna(0)
data[["degree","pagerank","clustering"]].head()
```
For every transaction we measure its position in the graph and add three new columns:
- `G.degree()` → how many connections each node has. `dict(...)` turns it into a lookup, `.map(...)` attaches the value to each txId, `.fillna(0)` sets 0 for any transaction not in the graph.
- `nx.pagerank(G)` → an "importance" score (the algorithm behind Google) — how central each node is in the flow.
- `nx.clustering(G)` → how tightly each node's neighbours connect to each other.
- Last line previews the three new columns.

**Why:** these turn graph structure into plain numbers a normal model can use.

---

## Cell 6 — Model 1: XGBoost on features only

```python
m   = (data["time"] <= 34).values
y   = data["class"].values
spw = (y[m]==0).sum() / (y[m]==1).sum()
base = [c for c in features.columns if c not in ["txId","time"]]

X1 = data[base].values
mdl1 = XGBClassifier(scale_pos_weight=spw).fit(X1[m], y[m])
score("1. Features only", y[~m], mdl1.predict(X1[~m]), mdl1.predict_proba(X1[~m])[:,1])
```
- `m = (data["time"] <= 34).values` — the **train mask**: True for transactions at time step ≤ 34. This is the **time-aware split** — train on the past, test on the future. `~m` is the test set (time > 34).
- `y = data["class"].values` — all the labels (0/1) as an array.
- `spw = (clean count) / (fraud count)` — the **imbalance weight** (~9). Telling XGBoost "treat each fraud as ~9× more important" so it doesn't ignore the rare class.
- `base = [...]` — the list of the 165 feature column names (everything except `txId` and `time`).
- `X1 = data[base].values` — the feature matrix (just the 165 features).
- `XGBClassifier(scale_pos_weight=spw).fit(X1[m], y[m])` — create the model with the imbalance weight and **train it on the training rows** (`X1[m]`, `y[m]`).
- `score(...)` — evaluate on the test rows: `y[~m]` = true test labels, `mdl1.predict(X1[~m])` = predicted labels, `mdl1.predict_proba(X1[~m])[:,1]` = predicted fraud probabilities (the `[:,1]` takes the probability of class 1).

**This pattern (train on `[m]`, score on `[~m]`) repeats for every model.**

---

## Cell 7 — Model 2: add the graph features

```python
X2 = data[base + ["degree","pagerank","clustering"]].values
mdl2 = XGBClassifier(scale_pos_weight=spw).fit(X2[m], y[m])
score("2. + graph features", y[~m], mdl2.predict(X2[~m]), mdl2.predict_proba(X2[~m])[:,1])
```
Same as Model 1, but the feature matrix `X2` now includes the **three graph features** too. This tests whether graph structure improves things. (It gave the best AUC, 0.934.)

---

## Cell 8 — Hyperparameter tuning

```python
param_dist = {"n_estimators":[100,200,300], "max_depth":[3,5,7],
              "learning_rate":[0.05,0.1,0.2], "subsample":[0.7,1.0]}
search = RandomizedSearchCV(XGBClassifier(scale_pos_weight=spw), param_dist,
                            n_iter=8, scoring="roc_auc", cv=3, n_jobs=-1, random_state=42)
search.fit(X2[m], y[m])
print("Best settings:", search.best_params_)
best = search.best_estimator_
score("2b. Tuned", y[~m], best.predict(X2[~m]), best.predict_proba(X2[~m])[:,1])
```
- `param_dist` — the "settings" to try (number of trees, tree depth, learning speed, sampling).
- `RandomizedSearchCV(...)` — tries `n_iter=8` random combinations, using `cv=3` (3-fold cross-validation) and `scoring="roc_auc"` to judge each. `n_jobs=-1` uses all CPU cores.
- `.fit(X2[m], y[m])` — runs the search on the training data only.
- `best = search.best_estimator_` — the winning model; we then score it.
- **Finding:** tuning barely helped — an honest result meaning the defaults were already strong.

---

## Cell 9 — Prepare the graph for GraphSAGE (PyTorch Geometric)

```python
node_ids = features["txId"].values
id_map = {t:i for i,t in enumerate(node_ids)}
train_idx = features["txId"].isin(set(data.loc[data["time"]<=34,"txId"])).values
scaler = StandardScaler().fit(features[base].values[train_idx])
x = torch.tensor(scaler.transform(features[base].values), dtype=torch.float)

e = edges.copy(); e["s"]=e["txId1"].map(id_map); e["t"]=e["txId2"].map(id_map); e=e.dropna()
edge_index = torch.tensor(e[["s","t"]].values.T, dtype=torch.long)
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

label_map = classes.set_index("txId")["class"].to_dict()
times = features["time"].values
yt = torch.full((len(node_ids),), -1, dtype=torch.long)
tr_mask = torch.zeros(len(node_ids), dtype=torch.bool)
te_mask = torch.zeros(len(node_ids), dtype=torch.bool)
for i,t in enumerate(node_ids):
    lab = label_map.get(t,"unknown")
    if lab=="1": yt[i]=1
    elif lab=="2": yt[i]=0
    if lab in ("1","2"): (tr_mask if times[i]<=34 else te_mask)[i]=True

graph_data = Data(x=x, edge_index=edge_index, y=yt)
graph_data.train_mask, graph_data.test_mask = tr_mask, te_mask
print(graph_data)
```
This is the most technical cell — it converts everything into the format PyTorch Geometric needs. Step by step:

- `node_ids` — every transaction ID (all 203,769, not just labelled). The GNN uses the **whole** graph.
- `id_map = {txId: position}` — maps each transaction ID to a row number (0, 1, 2, …). The GNN works with positions, not IDs.
- `train_idx` — True for nodes that are labelled and in the training time window. Used so we only **fit the scaler on training data** (no peeking).
- `scaler = StandardScaler().fit(...)` then `x = torch.tensor(scaler.transform(...))` — **normalizes** the features (mean 0, spread 1) and stores them as a tensor. Neural nets train badly on un-normalized data, so this step is essential.
- Building `edge_index`:
  - map each edge's two endpoints to their position numbers (`s`, `t`), drop any with missing ends.
  - `torch.tensor(e[["s","t"]].values.T, ...)` makes a 2-row tensor (PyG's required edge format).
  - `torch.cat([edge_index, edge_index.flip(0)], dim=1)` — adds each edge in **both directions** (so messages flow both ways).
- Building labels and masks with the loop:
  - `yt` starts as all `-1` (unknown). For each node, set 1 if illicit, 0 if licit.
  - `tr_mask` / `te_mask` mark which **labelled** nodes are train (time ≤ 34) vs test (time > 34).
- `graph_data = Data(x=x, edge_index=edge_index, y=yt)` — bundles features + edges + labels into one PyG object. We attach the masks too.

**Output:** `graph_data`, the single object the GNN trains on.

---

## Cell 10 — Define and train GraphSAGE

```python
torch.manual_seed(42)
class GraphSAGE(torch.nn.Module):
    def __init__(self, i, h, o, d=0.4):
        super().__init__()
        self.conv1=SAGEConv(i,h); self.conv2=SAGEConv(h,o); self.d=d
    def forward(self, x, ei):
        x=F.relu(self.conv1(x,ei)); x=F.dropout(x,p=self.d,training=self.training); return self.conv2(x,ei)

model = GraphSAGE(len(base), 128, 2)
w = torch.tensor([1.0, (yt[tr_mask]==0).sum().item()/(yt[tr_mask]==1).sum().item()])
opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
model.train()
for ep in range(1,101):
    opt.zero_grad()
    out = model(graph_data.x, graph_data.edge_index)
    loss = F.cross_entropy(out[tr_mask], yt[tr_mask], weight=w)
    loss.backward(); opt.step()
    if ep%20==0: print(f"Epoch {ep} loss {loss.item():.4f}")
```

**The `GraphSAGE` class** (this *is* the neural network):
- `__init__(self, i, h, o, d=0.4)` — sets up two graph layers. `i` = input size (165), `h` = hidden size (128), `o` = output size (2: clean/fraud), `d` = dropout rate.
  - `self.conv1 = SAGEConv(i, h)` — first message-passing layer: each node gathers neighbours' info, producing a 128-number hidden vector.
  - `self.conv2 = SAGEConv(h, o)` — second layer: turns the 128 into 2 scores (clean vs fraud).
- `forward(self, x, ei)` — defines how data flows through. **In:** `x` (node features), `ei` (edge_index). **Out:** a 2-number score per node.
  - `F.relu(self.conv1(x, ei))` — first layer + ReLU (keeps positives, zeros negatives — adds non-linearity).
  - `F.dropout(..., training=self.training)` — randomly drops some values during training to prevent over-memorizing.
  - `return self.conv2(x, ei)` — second layer → final scores.

**The training setup:**
- `model = GraphSAGE(len(base), 128, 2)` — build the net (165 → 128 → 2).
- `w = torch.tensor([1.0, ratio])` — class weights so fraud counts ~9× (imbalance handling, like `scale_pos_weight`).
- `opt = torch.optim.Adam(..., lr=0.005, weight_decay=5e-4)` — the **optimizer**: it nudges the model's internal numbers to reduce error. `lr` = step size; `weight_decay` = mild regularization.
- `model.train()` — switch to training mode (dropout active).

**The training loop** (runs 100 times):
1. `opt.zero_grad()` — clear last step's gradients.
2. `out = model(graph_data.x, graph_data.edge_index)` — forward pass: get scores for **all** nodes.
3. `loss = F.cross_entropy(out[tr_mask], yt[tr_mask], weight=w)` — measure error **only on training nodes**, weighted for imbalance. (`out[tr_mask]` selects just the training nodes.)
4. `loss.backward()` — compute gradients (which direction reduces error).
5. `opt.step()` — update the model.
6. Every 20 epochs, print the loss (it should fall — the model is learning).

---

## Cell 11 — Evaluate GraphSAGE

```python
model.eval()
with torch.no_grad():
    out = model(graph_data.x, graph_data.edge_index)
    prob = F.softmax(out,dim=1)[:,1]; pred = out.argmax(1)
score("3. GraphSAGE", yt[te_mask].numpy(), pred[te_mask].numpy(), prob[te_mask].numpy())
```
- `model.eval()` — switch to evaluation mode (dropout off).
- `with torch.no_grad():` — don't track gradients (faster; we're only predicting).
- `out = model(...)` — scores for all nodes.
- `prob = F.softmax(out, dim=1)[:,1]` — turn the 2 raw scores into probabilities; take the fraud probability.
- `pred = out.argmax(1)` — the predicted label = whichever of the 2 scores is higher.
- `score(...)` — evaluate **only the test nodes** (`[te_mask]`), converting tensors to numpy arrays with `.numpy()`.

---

## Cell 12 — GraphSAGE+ (the deeper BatchNorm version)

Same idea as Cell 10–11, but the class `GraphSAGEPlus` adds **BatchNorm** layers and an extra layer, trained for 200 epochs, stored as `model_plus`, and scored as `"3b. GraphSAGE+"`. **Honest result:** it over-flagged and did *worse* (F1 0.372) — a real "more complexity didn't help" finding.

---

## Cell 13 — GAT (attention GNN)

The `GATv2` class uses `GATv2Conv` layers (attention — weighting some neighbours more). Key differences from GraphSAGE: a gentler class weight `w_gat = torch.tensor([1.0, 3.0])` (to stop it flagging everything) and `torch.nn.utils.clip_grad_norm_(...)` (to stabilize training). **Honest result:** GAT was the weakest and slowest model.

---

## Cell 14 — Hybrid (embeddings + XGBoost) — your best model

```python
with torch.no_grad():
    emb = F.relu(model.conv1(graph_data.x, graph_data.edge_index)).numpy()
emb_rows = emb[[id_map[t] for t in data["txId"].values]]
Xh = np.hstack([data[base].values, emb_rows])
mdlh = XGBClassifier(scale_pos_weight=spw).fit(Xh[m], y[m])
score("5. Hybrid", y[~m], mdlh.predict(Xh[~m]), mdlh.predict_proba(Xh[~m])[:,1])
```
- `emb = F.relu(model.conv1(...)).numpy()` — run **only the first GraphSAGE layer** to get each node's **128-number fingerprint (embedding)**. These are the learned "behavioral fingerprints."
- `emb_rows = emb[[id_map[t] for t in data["txId"].values]]` — pick out the embeddings for just the labelled transactions, in the right order.
- `Xh = np.hstack([data[base].values, emb_rows])` — **glue** the 165 original features and the 128 embedding numbers side by side (293 columns total).
- Train XGBoost on this combined matrix and score it.

**Why it's the star:** combining hand features + learned fingerprints gave the **highest precision (0.929)** — the embeddings clearly added value.

---

## Cell 15–16 — Fraud ring detection + picture

```python
fraud_nodes = [n for n in set(classes[classes["class"]=="1"]["txId"]) if n in G]
rings = sorted([c for c in nx.connected_components(G.subgraph(fraud_nodes)) if len(c)>1], key=len, reverse=True)
print("Fraud rings found:", len(rings))
print("Largest ring sizes:", [len(r) for r in rings[:10]])
```
- `fraud_nodes` — all illicit transactions that exist in the graph.
- `G.subgraph(fraud_nodes)` — a smaller graph of *only* fraud nodes and the links between them.
- `nx.connected_components(...)` — finds groups where everything is connected = **fraud rings**. We keep groups with more than 1 member and sort them biggest-first.
- Prints the count (366) and the largest sizes (top one = 183).

The next cell draws the biggest ring with `nx.draw(...)` and saves it as `fraud_ring.png`.

---

## Cell 17 — GNNExplainer (why was this flagged?)

```python
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph

test_fraud = (graph_data.test_mask & (graph_data.y==1)).nonzero(as_tuple=True)[0]
target = int(test_fraud[0])
subset, sub_ei, mapping, _ = k_hop_subgraph(target, 2, graph_data.edge_index, relabel_nodes=True)
sub_x = graph_data.x[subset]
explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=100), ...)
explanation = explainer(sub_x, sub_ei, index=int(mapping[0]))
explanation.visualize_feature_importance(top_k=10)
```
- `test_fraud` — finds test transactions that are actually fraud; `target` picks the first one to explain.
- `k_hop_subgraph(target, 2, ...)` — grabs the small neighbourhood (2 hops) around that transaction, since that's all the GNN "sees."
- `Explainer(... GNNExplainer ...)` — sets up the explainer around your trained `model`.
- `explanation = explainer(...)` — finds which features/neighbours most influenced the decision.
- `visualize_feature_importance(top_k=10)` — plots the 10 most important features.

**Purpose:** turns the model from a black box into "here's *why* I flagged it."

---

## Cell 18 — Temporal drift

```python
from torch.nn.functional import cosine_similarity
times_t = torch.tensor(features["time"].values)
with torch.no_grad():
    all_emb = F.relu(model.conv1(graph_data.x, graph_data.edge_index))
def wemb(t):
    mk=(times_t==t); return all_emb[mk].mean(0) if mk.sum()>0 else None
ts, ds = [], []
for t in range(1,49):
    e1,e2 = wemb(t), wemb(t+1)
    if e1 is None or e2 is None: continue
    ts.append(t); ds.append(1 - cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0)).item())
plt.figure(figsize=(9,4)); plt.plot(ts, ds, marker="o"); ...; plt.savefig("drift.png")
```
- `all_emb` — the embedding (fingerprint) for every transaction.
- `wemb(t)` — a small helper: **In:** a time step `t`. **Out:** the *average* fingerprint of all transactions at that time (or `None` if none).
- The loop compares each time step to the next using **cosine similarity** (how similar two vectors are). `1 - similarity` = how much behavior **changed**. Big jumps = sudden behavioral shifts.
- Saves the chart as `drift.png`.

---

## Cell 19 — Results summary

```python
summary = pd.DataFrame(results).T
summary.to_csv("results_summary.csv")
summary
```
- `pd.DataFrame(results).T` — turns the `results` dictionary (filled in by every `score()` call) into a neat table, transposed (`.T`) so each model is a row.
- `.to_csv("results_summary.csv")` — saves it (the Streamlit app reads this file).
- Last line displays the comparison table.

---

## Cell 20 — Save the model for deployment

```python
joblib.dump(mdl1, "fraud_model.pkl")
print("Saved fraud_model.pkl for the deployment API.")
```
- `joblib.dump(mdl1, "fraud_model.pkl")` — saves the trained model to a file so `app.py`/`streamlit_app.py` can load and reuse it without retraining. **In:** a trained model + filename. **Out:** a `.pkl` file on disk.

---

## The deployment files (brief)

**`app.py`** — loads `fraud_model.pkl`; the `/score` function takes 165 feature numbers, calls `model.predict_proba`, and returns a fraud probability. **In:** a list of 165 numbers. **Out:** `{"fraud_probability": ..., "flagged": true/false}`.

**`streamlit_app.py`** — reads `results_summary.csv`, `fraud_ring.png`, `drift.png`, and `fraud_model.pkl`, and shows them in a web page with a live "score a transaction" box.

**`Dockerfile`** — recipe to package `app.py` into a container that runs anywhere.

---

## The repeating pattern (the one thing to truly remember)

Almost every model follows the same three steps:
1. **Build the input matrix** (features, or features+graph, or features+embeddings).
2. **Train on the past** — `.fit(X[m], y[m])` where `m` = time ≤ 34.
3. **Score on the future** — `score(y[~m], predictions, probabilities)`.

If you can explain that loop and what makes each model's input different (Model 1 = features; Model 2 = + graph features; GraphSAGE = learned from the graph; Hybrid = features + embeddings), you understand the whole pipeline.
