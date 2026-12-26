<p align="center">
  <img src="assets/banner.png" alt="ST-SDERec — Drifting with Intent" width="100%">
</p>

# ST-SDERec: Drifting with Intent — Generative Interest Trajectories for Multimodal Web Recommendation

<p align="center">
  <a href="https://doi.org/10.1145/3774904.3792375"><img src="https://img.shields.io/badge/Paper-WWW%2726-1f6feb" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.1-ee4c2c" alt="PyTorch"></a>
  <img src="https://img.shields.io/badge/Python-%E2%89%A53.9-3776AB" alt="Python">
  <img src="https://img.shields.io/badge/Datasets-8%20benchmarks-7c5cff" alt="Datasets">
</p>

Official PyTorch implementation of the paper:

> **Drifting with Intent: Generative Interest Trajectories for Multimodal Web Recommendation**
> Weilin Zhou, Hao Zhang, Guangxin Wu.
> *Proceedings of the ACM Web Conference 2026 (WWW '26)*, Dubai, United Arab Emirates.
> DOI: [10.1145/3774904.3792375](https://doi.org/10.1145/3774904.3792375)

ST-SDERec (**S**patio-**T**emporal **S**tochastic **D**ifferential **E**quation **Rec**ommender) formalizes user interest as a continuous-time stochastic process governed by an intent-driven drift and an uncertainty-aware diffusion term. It combines a multi-granularity dynamic hypergraph encoder (Micro / Meso / Macro), a spatio-temporal coupled SDE core, and a generative-discriminative co-optimization framework in a single parameter space.

## Architecture

<p align="center">
  <img src="assets/architecture.png" alt="ST-SDERec framework overview" width="100%">
</p>
<p align="center"><sub><b>Figure 1.</b> The ST-SDERec framework — six stages from the raw multimodal interaction stream to distribution-aware retrieval. Vector version: <a href="assets/architecture.svg">assets/architecture.svg</a>.</sub></p>

1. **Input stream** — chronological multimodal interactions `H_u(t) = {(i_k, τ_k, m_k)}` with view / favorite / purchase behaviours and a temporal leave-last-out split.
2. **Multi-granularity dynamic hypergraph encoder** — Micro (15-min sliding window with exponential temporal decay), Meso (daily latent clusters and trending items) and Macro (category / social snapshots), encoded by the time-aware hypergraph convolution of Eq. 3.
3. **Hierarchical context aggregation** — a recency-conditioned temporal gate `α(t)` (Eq. 4) combines the three scale representations into the context `C_u(t)` and the initial state `X_u(0)`.
4. **Spatio-temporal coupled SDE core** — intent-aware drift `−∇_X U_φ + MLP_inertia` (Eq. 5–6), uncertainty-aware diffusion `σ(t) · Diag(Softplus(HGCN_uncert))` (Eq. 7) and Euler–Maruyama discretization with randomized steps `Δt ~ U[1 min, 2 h]` (Eq. 8).
5. **Generative–discriminative co-optimization** — `L_gen` (score matching, Eq. 9), `L_disc` (InfoNCE, Eq. 10) and `L_cons` (Eq. 11) combined through PCGrad gradient surgery (Eq. 12) and uncertainty weighting (Eq. 13) in one shared parameter space.
6. **Coarse-to-fine inference & retrieval** — offline RK4 base transport (Eq. 14), online single-step correction (Eq. 15), HNSW mean-based candidate generation (Eq. 16) and distribution-aware re-ranking (Eq. 17).

### Recency-conditioned temporal gating

<p align="center">
  <img src="assets/gate.png" alt="Temporal gating across recency regimes" width="86%">
</p>
<p align="center"><sub><b>Figure 2.</b> How the learned gate <code>α(t)</code> shifts weight between the Micro / Meso / Macro scales as users become more or less recent (illustrative values matching the paper's analysis).</sub></p>

## Repository Structure

```
ST-SDERec/
├── assets/                      # Banner, architecture, gating, inference and results figures (SVG + PNG)
├── configs/                     # Default and per-dataset YAML configs (8 datasets)
│   ├── default.yaml
│   └── {kuairec,wechat,taobao,ijcai,yelp,ciao,epinions,ml20m}.yaml
├── data/
│   └── README.md                # Dataset links, expected raw files, unified format
├── scripts/
│   ├── download_data.sh         # Dataset download instructions / helper
│   ├── smoke_test.sh            # CPU end-to-end smoke test on synthetic data
│   └── train_all.sh             # Train + evaluate + offline cache + inference
├── st_sderec/
│   ├── config.py                # YAML loading + dot-overrides
│   ├── engine.py                # Data/model builders and evaluation loop
│   ├── train.py                 # Training entry point (PCGrad + uncertainty weighting)
│   ├── evaluate.py              # Ranking & watch-time evaluation
│   ├── offline_transport.py     # Offline RK4 base-state cache (Eq. 14)
│   ├── infer.py                 # Coarse-to-fine online inference demo
│   ├── data/
│   │   ├── registry.py          # Dataset metadata + official links
│   │   ├── preprocess.py        # Raw -> unified format converters for 8 datasets
│   │   ├── dataset.py           # Temporal split, collation, social adjacency
│   │   └── synthetic.py         # Synthetic data generator (smoke tests)
│   ├── models/
│   │   ├── hypergraph.py        # Dynamic hypergraph construction, HGCN, gate, uncertainty
│   │   ├── sde.py               # Drift, diffusion, Euler-Maruyama, RK4 solvers
│   │   ├── st_sderec.py         # Full model + training losses + scoring
│   │   ├── retrieval.py         # HNSW/FAISS/exact MIPS + distribution-aware re-ranking
│   │   └── inference.py         # Offline base transport + online correction
│   ├── losses/objectives.py     # Eq. 9-13
│   ├── optim/
│   │   ├── pcgrad.py            # Project Conflicting Gradients (Eq. 12)
│   │   └── scheduler.py         # Linear warm-up + cosine decay
│   └── utils/                   # Seed, logging, metrics (HR/NDCG/Recall/MAE/XAUC)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Method-to-Code Mapping

| Paper component | Equation | Implementation |
|---|---|---|
| Temporal decay interaction weight | Eq. 2 | `MultiGranularityHypergraphEncoder._build_micro` (`st_sderec/models/hypergraph.py`) |
| Micro / Meso / Macro hyperedges | Sec. 2.2.1 | `_build_micro`, `_build_meso`, `_build_macro` |
| Time-aware hypergraph convolution | Eq. 3 | `propagate_hypergraph` + `HypergraphConv` |
| Hierarchical context aggregation | Eq. 4 | `temporal_gate` + `alpha` in `forward` |
| Intent-aware drift (energy + inertia) | Eq. 5-6 | `IntentAwareDrift` (`st_sderec/models/sde.py`) |
| Uncertainty-aware diffusion | Eq. 7 | `uncertainty_features` + `UncertaintyAwareDiffusion` |
| Euler-Maruyama with randomized step | Eq. 8 | `euler_maruyama_step`, `stochastic_rollout`, `_clipped_horizon` |
| Continuous-time score matching | Eq. 9 | `score_matching_loss` + `IntentAwareDrift.predict_noise` |
| Time-aware ranking InfoNCE | Eq. 10 | `info_nce_loss` |
| Consistency regularization | Eq. 11 | `consistency_loss` |
| PCGrad gradient surgery | Eq. 12 | `pcgrad_backward` (`st_sderec/optim/pcgrad.py`) |
| Uncertainty-based loss weighting | Eq. 13 | `UncertaintyWeighting` (`st_sderec/losses/objectives.py`) |
| Offline RK4 base transport | Eq. 14 | `build_base_states` (`st_sderec/models/inference.py`) |
| Online fine-scale correction | Eq. 15 | `online_correct` |
| Mean-based MIPS candidate generation | Eq. 16 | `MIPSIndex` (`st_sderec/models/retrieval.py`) |
| Distribution-aware re-ranking | Eq. 17 | `DistributionAwareRetriever.retrieve`, `STSDERec.score_all_items` |

## Installation

```bash
# Python >= 3.9, PyTorch >= 2.1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional ANN backends for Stage-1 retrieval (Eq. 16); exact MIPS is used otherwise
pip install hnswlib          # or: pip install faiss-cpu
```

## Datasets

See [data/README.md](data/README.md) for all official links, expected raw files and the unified format. In short:

| Dataset | Source | Preprocessing |
|---|---|---|
| KuaiRec | <https://kuairec.com/> | `python -m st_sderec.data.preprocess --dataset kuairec --raw_dir data/raw/kuairec` |
| WeChat | <https://algo.weixin.qq.com/> | `python -m st_sderec.data.preprocess --dataset wechat --raw_dir data/raw/wechat` |
| Taobao | <https://tianchi.aliyun.com/dataset/649> | `python -m st_sderec.data.preprocess --dataset taobao --raw_dir data/raw/taobao` |
| IJCAI | <https://tianchi.aliyun.com/dataset/42> | `python -m st_sderec.data.preprocess --dataset ijcai --raw_dir data/raw/ijcai --build_implicit_social` |
| Yelp | <https://business.yelp.com/data/resources/open-dataset/> | `python -m st_sderec.data.preprocess --dataset yelp --raw_dir data/raw/yelp` |
| Ciao | <https://service.tib.eu/ldmservice/dataset/ciao> | `python -m st_sderec.data.preprocess --dataset ciao --raw_dir data/raw/ciao` |
| Epinions | <https://www.kaggle.com/datasets/masoud3/epinions-trust-network> | `python -m st_sderec.data.preprocess --dataset epinions --raw_dir data/raw/epinions` |
| MovieLens-20M | <https://grouplens.org/datasets/movielens/20m/> | `python -m st_sderec.data.preprocess --dataset ml20m --raw_dir data/raw/ml20m --build_implicit_social` |

For datasets without explicit social networks (MovieLens-20M, IJCAI), `--build_implicit_social` constructs implicit relation graphs from interaction similarity, as described in Section 3.1.1. When explicit item categories are unavailable, `--num_item_clusters` (default 32) controls the macro item clusters obtained from co-occurrence SVD + k-means.

## Quick Start (CPU smoke test)

```bash
bash scripts/smoke_test.sh
```

This generates synthetic data, runs 2 training epochs with a tiny model, evaluates on the test split, builds the offline base-state cache and runs the coarse-to-fine inference demo. It requires no GPU and no external dataset.

## Training and Evaluation

```bash
# Train (AdamW + warm-up, PCGrad + uncertainty weighting by default)
python -m st_sderec.train --config configs/kuairec.yaml

# Evaluate the best checkpoint on the temporal test split
python -m st_sderec.evaluate --config configs/kuairec.yaml \
    --checkpoint outputs/kuairec/best.pt --split test

# Or run the whole pipeline (train -> evaluate -> offline cache -> inference demo)
bash scripts/train_all.sh kuairec
```

Any YAML field can be overridden from the command line with `--set key=value`, e.g.

```bash
python -m st_sderec.train --config configs/yelp.yaml \
    --set optim.lr=1e-3 model.embed_dim=64 optim.batch_size=2048
```

### Key hyperparameters (Section 3.1.4)

| Hyperparameter | Search space / value | Config key |
|---|---|---|
| Latent dimension `d` | `{64, 128, 256}` (optimal `128`, Fig. 5) | `model.embed_dim` |
| Learning rate | `{1e-4, 5e-4, 1e-3}` | `optim.lr` |
| Batch size | `{1024, 2048, 4096}` | `optim.batch_size` |
| Base noise scale `σ` | `{0.01, 0.1, 0.5, 1.0}` (optimal `0.1`, Fig. 5) | `model.noise_scale` |
| SDE step range `Δt` | `[1 minute, 2 hours]` (randomized step training) | `model.dt_min_hours`, `model.dt_max_hours` |
| Micro window `ω` | 15 minutes | `data.micro_window_min` |
| Meso window | 24 hours, top-k trending items | `data.meso_window_hours`, `data.meso_top_k_items` |
| Macro window | 30 days (snapshot relations) | `data.macro_window_days` |
| InfoNCE temperature `τ` | 0.2 | `model.temperature` |
| Consistency margin `γ` | 0.5 | `model.consistency_margin` |
| Exploration bonus `λ` | 0.1 | `model.lambda_explore` |

### Ablation switches

| Variant | Config |
|---|---|
| Full ST-SDERec | default config |
| w/o Multi-Scale | `model.use_multi_scale=false` |
| ST-SDE-Decoupled (no gradient surgery) | `loss.use_pcgrad=false` |
| Fixed loss weights (no uncertainty weighting) | `loss.use_uncertainty_weighting=false` |
| w/o exploration bonus | `model.lambda_explore=0.0` |

## Inference: Coarse-to-Fine Evolution

```bash
# 1) Offline coarse-scale evolution (RK4, macro context), cached per user
python -m st_sderec.offline_transport --config configs/kuairec.yaml \
    --checkpoint outputs/kuairec/best.pt --out outputs/kuairec/base_states.pt

# 2) Online fine-scale correction (single Euler-Maruyama step) + two-stage retrieval
python -m st_sderec.infer --config configs/kuairec.yaml \
    --checkpoint outputs/kuairec/best.pt \
    --base_cache outputs/kuairec/base_states.pt \
    --num_users 5 --top_k 10            # add --stochastic to sample diffusion noise
```

`DistributionAwareRetriever` automatically uses `hnswlib` → `faiss` → exact MIPS for Stage-1 candidate generation and then re-ranks candidates with `S(u, i) = μ_u^T E_i + λ · Tr(Σ_u diag(E_i))`, where `Σ_u` is the accumulated diffusion variance estimated from `G_θ`.

<p align="center">
  <img src="assets/inference.png" alt="Coarse-to-fine inference and retrieval" width="100%">
</p>
<p align="center"><sub><b>Figure 3.</b> Coarse-to-fine inference: offline RK4 base transport cached on a coarse grid, one online Euler–Maruyama correction, and two-stage distribution-aware retrieval.</sub></p>

## Main Results (from the paper)

<p align="center">
  <img src="assets/results.png" alt="ST-SDERec results overview" width="100%">
</p>
<p align="center"><sub><b>Figure 4.</b> Headline gains over the strongest baseline on social, sequential and watch-time tasks. Full numbers are reported in the tables below.</sub></p>

### Social recommendation (Table 1, Recall@20 / NDCG@20)

| Model | Yelp Recall@20 | Yelp NDCG@20 | Ciao Recall@20 | Ciao NDCG@20 | Epinions Recall@20 | Epinions NDCG@20 |
|---|---|---|---|---|---|---|
| GraphRec | 0.0521 | 0.0277 | 0.0540 | 0.0335 | 0.0521 | 0.0304 |
| DiffNet++ | 0.0557 | 0.0292 | 0.0528 | 0.0328 | 0.0587 | 0.0335 |
| MHCN | 0.0567 | 0.0292 | 0.0621 | 0.0378 | 0.0674 | 0.0321 |
| DSL | 0.0594 | 0.0304 | 0.0606 | 0.0389 | 0.0594 | 0.0338 |
| RecDiff | 0.0597 | 0.0308 | 0.0712 | 0.0419 | 0.0696 | 0.0343 |
| **ST-SDERec** | **0.0621** | **0.0323** | **0.0741** | **0.0435** | **0.0728** | **0.0355** |

### Sequential & multi-behavior (Table 2, HR@10 / NDCG@10)

| Model | KuaiRec | Taobao | IJCAI | WeChat | ML-20M (Recall@20 / NDCG@20) |
|---|---|---|---|---|---|
| TiSASRec | 0.785 / 0.592 | 0.758 / 0.601 | 0.815 / 0.688 | 0.762 / 0.584 | 0.385 / 0.214 |
| DGRec | 0.792 / 0.605 | 0.771 / 0.622 | 0.829 / 0.705 | 0.785 / 0.612 | 0.392 / 0.221 |
| MBHT | 0.815 / 0.625 | 0.764 / 0.615 | 0.852 / 0.701 | 0.801 / 0.635 | 0.401 / 0.229 |
| HGLMRec | 0.841 / 0.638 | 0.865 / 0.726 | 0.932 / 0.812 | 0.825 / 0.668 | 0.415 / 0.241 |
| RecDiff | 0.835 / 0.642 | 0.852 / 0.718 | 0.915 / 0.798 | 0.818 / 0.655 | 0.412 / 0.245 |
| **ST-SDERec** | **0.862 / 0.669** | **0.887 / 0.751** | 0.928 / **0.835** | **0.849 / 0.692** | **0.431 / 0.256** |

### Watch-time trajectory fidelity (Table 3)

| Model | KuaiRec MAE ↓ | KuaiRec XAUC ↑ | WeChat MAE ↓ | WeChat XAUC ↑ |
|---|---|---|---|---|
| VR | 5.922 | 0.5379 | 38.95 | 0.6009 |
| TPM | 4.730 | 0.5510 | 21.47 | 0.6055 |
| CREAD | 4.427 | 0.5821 | 19.21 | 0.6601 |
| EGMN | 4.204 | 0.6093 | 18.88 | 0.6692 |
| **ST-SDERec** | **4.092** | **0.6215** | **18.35** | **0.6788** |

### Ablation study (Table 4)

| Model variant | KuaiRec HR@10 | KuaiRec NDCG@10 | Yelp Recall@20 | Yelp NDCG@20 |
|---|---|---|---|---|
| ST-SDERec (Full) | 0.862 | 0.669 | 0.0621 | 0.0323 |
| w/o Hypergraph | 0.835 | 0.641 | 0.0558 | 0.0289 |
| w/o Multi-Scale | 0.848 | 0.655 | 0.0592 | 0.0309 |
| w/o SDE | 0.829 | 0.634 | 0.0585 | 0.0301 |

> Watch-time fidelity (MAE / XAUC) is enabled for KuaiRec and WeChat through `loss.use_watch_time_head=true`: the drift-predicted interest state `X_hat` is passed through a duration head trained with L1 loss against the ground-truth watch time, and `MAE` / `XAUC` are reported by `st_sderec.evaluate`.

## Evaluation Metrics

* Ranking: `HR@K`, `NDCG@K`, `Recall@K` for `K ∈ {10, 20}` with full-catalogue ranking (`st_sderec/utils/metrics.py`).
* Trajectory fidelity: `MAE` and `XAUC` (pairwise concordance between predicted interest intensity and ground-truth watch time).

## Citation

If you find this code useful, please cite:

```bibtex
@inproceedings{zhou2026drifting,
  title     = {Drifting with Intent: Generative Interest Trajectories for Multimodal Web Recommendation},
  author    = {Zhou, Weilin and Zhang, Hao and Wu, Guangxin},
  booktitle = {Proceedings of the ACM Web Conference 2026 (WWW '26)},
  year      = {2026},
  address   = {Dubai, United Arab Emirates},
  publisher = {ACM},
  doi       = {10.1145/3774904.3792375}
}
```

## License

This repository is released under the [MIT License](LICENSE).
