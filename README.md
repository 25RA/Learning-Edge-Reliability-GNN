# Learning Edge Reliability under Graph Structural Noise (v2)

A reproducible Graph Machine Learning research prototype investigating whether learned edge reliability weights—with and without temporary decoy-edge self-supervision—can reduce the influence of randomly injected noisy edges during message passing across homophilous (**Cora**) and heterophilous (**Texas**) graphs.

> **Audit & Versioning Note:** All original prototype outputs in `results/`, `edge_reliability_gnn_colab.ipynb`, and `README.md` are preserved untouched. The follow-up study outputs are stored in `results_v2/`, and this `README_v2.md` + `edge_reliability_gnn_colab_v2.ipynb` incorporate the findings of an independent technical audit.

---

## 1. Research Question & Models

**Research Question:** Can learned edge weights reduce the influence of misleading graph connections during message passing?

All models use a 2-layer architecture with hidden dimension $d = 64$:

1. **`GCN`** (`src/models.py`): Standard two-layer Graph Convolutional Network (`GCNConv`).
2. **`GAT`** (`src/models.py`): Standard two-layer Graph Attention Network (`GATConv`, 4 heads in layer 1, 1 head in layer 2).
3. **`FeatureMLP`** (`src/models.py`): 2-layer node-feature-only MLP baseline (ignores graph edges).
4. **`FixedWeightEdgeGNN`** (`src/models.py`): Identical to `EdgeReliabilityGNN`, except all edge weights are fixed to `r_ij = 1.0` (removes the edge-scoring MLP while retaining `W_self` and the `+ h` residual connection).
5. **`EdgeReliabilityGNN`** (`src/models.py`):
   - Input projection: $h_i^{(0)} = \text{ReLU}(W_{\text{in}} x_i)$.
   - In each `EdgeReliabilityLayer`, projects $u_i = W_{\text{neigh}} h_i$, computes directed edge scores:
     $$r_{ij} = \sigma\big(\text{MLP}([u_i, u_j, |u_i - u_j|])\big) \in (0, 1)$$
   - Degree-normalized weighted aggregation:
     $$m_i = \sum_{j \in \mathcal{N}(i)} \frac{r_{ij}}{\sum_{k \in \mathcal{N}(i)} r_{ik} + \epsilon} u_j$$
   - Combined self-feature transformation and residual pathway: $h_i^{\prime} = W_{\text{self}} h_i + m_i + h_i$.
6. **`DecoyEdgeReliabilityGNN`** (`src/models.py`, `src/train.py`):
   - **Decoy loss (in simple words):** Each training epoch, we sample temporary fake ("decoy") edges equal to 20% of the observed graph's edges from unconnected node pairs and include them in message passing. We add a **balanced binary cross-entropy loss** (`0.5 * BCE(obs, 1) + 0.5 * BCE(decoy, 0)`) so the edge scorer learns to give observed edges `1` and decoy edges `0` with equal weight on both groups. No decoys are used at validation or test time, and injected-edge labels are never exposed.

---

## 2. Datasets, Noise Protocol & Tuning Budget

| Dataset | Nodes | Features | Classes | Clean Undirected Edges | Edge Homophily | Evaluation Protocol |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cora** | 2,708 | 1,433 | 7 | 5,278 | 0.8100 (Homophilous) | Public split (140/500/1000), 5 random seeds |
| **Texas** | 183 | 1,703 | 5 | 279 | 0.0609 (Heterophilous) | 10 standard public splits |

- **Noise Definition:** For $p \in \{0.0, 0.20, 0.40\}$, we sample $k = \text{round}(p \cdot |E_{\text{orig}}^{\text{undir}}|)$ new unordered node pairs uniformly from non-edges (zero self-loops, zero duplicates) and add both $(u, v)$ and $(v, u)$.
- **Tuning Budget Disclosure (Audit Finding):**
  - `GCN`, `GAT`, `FeatureMLP`, `FixedWeightEdgeGNN`, and `EdgeReliabilityGNN` each ran an independent **8-configuration** grid search (`lr ∈ {0.01, 0.005}`, `weight_decay ∈ {5e-4, 5e-3}`, `dropout ∈ {0.5, 0.6}`) on clean validation accuracy.
  - `DecoyEdgeReliabilityGNN` did **not** run an independent 8- or 24-configuration grid search in `results_v2/`; instead, it **reused** `EdgeReliabilityGNN`'s best `(lr, weight_decay, dropout)` and searched **3** `lambda` values (`{0.1, 0.5, 1.0}`) on clean validation accuracy (`0.5` selected on Cora, `0.1` on Texas).

---

## 3. Actual Measured Results (`results_v2/summary_table_v2.csv`)

### A. Node Classification Accuracy (Mean ± Std %)

| Dataset | Model | Params | 0% Noise | 20% Noise | 40% Noise | Drop (0→40%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cora** | GCN | 92,231 | **82.28 ± 0.40** | **77.72 ± 1.03** | **75.34 ± 1.02** | 6.94 pp |
| **Cora** | GAT | 92,373 | 81.86 ± 0.91 | 77.12 ± 2.69 | 73.28 ± 2.75 | 8.58 pp |
| **Cora** | FeatureMLP | 96,391 | 56.52 ± 1.91 | 56.52 ± 1.91 | 56.52 ± 1.91 | 0.00 pp |
| **Cora** | FixedWeightEdgeGNN | 108,871 | 80.58 ± 0.59 | 75.96 ± 0.84 | 73.82 ± 1.11 | 6.76 pp |
| **Cora** | EdgeReliabilityGNN | 121,289 | 79.80 ± 1.22 | 76.12 ± 1.13 | 72.94 ± 0.88 | 6.86 pp |
| **Cora** | DecoyEdgeReliabilityGNN | 121,289 | 78.50 ± 1.30 | 75.44 ± 0.92 | 72.64 ± 1.42 | **5.86 pp** |
| **Texas** | GCN | 109,381 | 58.38 ± 6.00 | 59.46 ± 5.70 | 58.65 ± 5.70 | -0.27 pp |
| **Texas** | GAT | 109,519 | 57.30 ± 5.52 | 57.30 ± 5.38 | 56.22 ± 6.08 | 1.08 pp |
| **Texas** | FeatureMLP | 113,541 | 80.54 ± 4.38 | 80.54 ± 4.38 | 80.54 ± 4.38 | 0.00 pp |
| **Texas** | FixedWeightEdgeGNN | 126,021 | **83.24 ± 6.08** | 83.78 ± 4.03 | 82.70 ± 5.13 | 0.54 pp |
| **Texas** | EdgeReliabilityGNN | 138,439 | 82.16 ± 5.44 | 81.62 ± 4.73 | 82.43 ± 5.44 | -0.27 pp |
| **Texas** | DecoyEdgeReliabilityGNN | 138,439 | **83.24 ± 5.38** | **84.32 ± 5.95** | **84.32 ± 4.19** | **-1.08 pp** |

### B. Original vs. Injected Edge ROC-AUC (Mean ± Std, Layer-Averaged Scores)

**Edge ROC-AUC (in simple words):** The probability that a score ranks a randomly chosen **original** edge (`1`) higher than a randomly chosen **injected** edge (`0`), where `0.5` is random chance. Model AUCs use the average of Layer 1 and Layer 2 sigmoid weights `r_ij`.

| Dataset | Noise | EdgeReliabilityGNN | DecoyEdgeReliabilityGNN | Cosine Feature Sim. |
| :--- | :---: | :---: | :---: | :---: |
| **Cora** | 20% | 0.3789 ± 0.0263 | **0.6674 ± 0.0415** | **0.8049** |
| **Cora** | 40% | 0.3661 ± 0.0094 | **0.6293 ± 0.0997** | **0.8048** |
| **Texas** | 20% | 0.5615 ± 0.0594 | **0.7067 ± 0.0619** | 0.5638 |
| **Texas** | 40% | 0.5293 ± 0.0799 | **0.7059 ± 0.0740** | 0.5525 |

![Follow-up Test Accuracy vs Edge Noise](results_v2/accuracy_vs_noise_v2.png)
![Original vs Injected Edge ROC-AUC](results_v2/edge_auc_comparison.png)

---

## 4. Negative Findings, Ablation Interpretation & Limitations

1. **Decoy supervision improves edge AUC, not Cora accuracy:** `DecoyEdgeReliabilityGNN` raised edge ROC-AUC from `0.38 → 0.67` on Cora (20%) and `0.56 → 0.71` on Texas (20%, beating cosine similarity's `0.56`). However, it still trails `GCN` on Cora across all noise levels (`78.50%` vs `82.28%` at 0% noise; `75.44%` vs `77.72%` at 20% noise).
2. **Why Cora's clean-graph gap exists:** Even at **0% noise** (where no injected edges exist), `DecoyEdgeReliabilityGNN` (`78.50%`) and `EdgeReliabilityGNN` (`79.80%`) already trail `GCN` (`82.28%`), indicating that the base architecture (`lin_in` + `W_self` + residual + unnormalized `r_ij`) underperforms `GCN`'s symmetric $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ on clean Cora, and decoy supervision adds a small accuracy trade-off (`-1.30 pp`). At 20%/40% noise, `r_diff` remains tiny (`+0.0061` / `+0.0037`).
3. **Corrected Texas ablation interpretation:** `FeatureMLP` (`80.54%`) and `FixedWeightEdgeGNN` (`83.24%` clean, `83.78%` at 20% noise) show that learned edge weights are **not** required for the ~24 pp gain over `GCN` (`58.38%`) and `GAT` (`57.30%`) on heterophilous Texas—ignoring edges or keeping `r_ij = 1.0` already achieves `80.5%–83.8%`. However, because `FixedWeightEdgeGNN` bundles `W_self` and the `+ h` residual connection together, **`W_self` and the residual connection were not independently verified** against each other.
4. **Noisy observed edges in decoy training:** On 20% and 40% noisy graphs, the observed graph already contains injected edges, which erroneously receive target `1` during decoy training.
5. **CUDA atomic non-determinism:** `EdgeReliabilityGNN` uses `index_add_` / `scatter_add_` on CUDA without `torch.use_deterministic_algorithms(True)`, causing small run-to-run variance (e.g. `79.84%` in `results/` vs `79.80%` in `results_v2/` on Cora 0%).
6. **Comparison with prior work (no novelty claimed):** Similar to **SuperGAT** (Kim & Oh, ICLR 2021) for negative-edge supervision and **PTDNet** (Luo et al., WSDM 2021) for topological denoising; our prototype adapts negative-edge supervision to an edge-MLP scorer without L0/low-rank pruning.

---

## 5. Pending Experiments (Not Yet Run)

- **Full 24-configuration tuning** for `DecoyEdgeReliabilityGNN` (`lr × wd × dropout × lambda`) to match an independent grid search.
- **Separate Texas ablations** isolating `W_self` alone vs. `+ h` residual alone.
- **Bit-exact deterministic CUDA rerun** with `torch.use_deterministic_algorithms(True)`.
- **Auxiliary sparsity / low-rank regularization** (PTDNet-style) and **targeted/adversarial edge attacks**.

---

## 6. Reproducing the Project

### Local Installation & Execution

The appropriate PyTorch build depends on your CUDA or CPU environment (see [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)). This project was tested with `torch==2.14.1+cu126`.

1. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate
   ```
2. **Install the appropriate PyTorch build** (example for CUDA 12.6; adjust for your GPU or CPU):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```
3. **Install remaining dependencies from `requirements.txt`:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the smoke test** (~20s on GPU):
   ```bash
   python run_followup.py --mode smoke
   ```
5. **Run the full experiment** (~9.5 min on GPU, writes to `results_v2/`):
   ```bash
   python run_followup.py --mode full
   ```

### Google Colab
Open `edge_reliability_gnn_colab_v2.ipynb` in Google Colab and run all cells. By default `RUN_FULL = False` runs only the smoke test; set `RUN_FULL = True` in Section 8 to execute the full six-model experiment into a separate `results_colab_v2/` directory without overwriting `results/` or `results_v2/`.
