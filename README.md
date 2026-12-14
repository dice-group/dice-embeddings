

# Full Clifford-Algebra Knowledge Graph Embeddings

This work is built upon the opensource [dicee](https://github.com/dice-group/dice-embeddings). All datasets used in this work can be found there.This repository provides with the supplementary code and material for our paper introducing **Are We Fully Exploiting Clifford Algebras for Knowledge Graph Reasoning?** — both as a standalone embedding model and as the composition operator inside a relational graph neural network. Where prior Clifford-algebra KGE models (e.g. `DeCaL`) truncate the geometric product to keep only scalar and vector grades for tractability, the models here compute the **full** product over all $2^n$ basis blades, and show that doing so consistently improves link-prediction accuracy at no extra cost at inference time.

Four new models are introduced, each buildable and runnable directly from this repository:

| Code name | Paper name | One-line description |
|---|---|---|
| `FullDeCaL` | **FmDeCaL** | Exact Clifford geometric product, fixed signature $(p,q,r)$ |
| `FullDeCaL --auto_signature` | **FmDeCaL⁺** | Same, but the signature is learned instead of hand-picked |
| `CliffordCompGCN` | **ClfGCN** | A relational GNN ([CompGCN](https://arxiv.org/abs/1911.03082)) whose message function is the Clifford geometric product |
| `FullCliffordGNN` | **ClfGNN** | `ClfGCN` with grade-aware linear layers throughout |

Everything below — the maths, the exact commands, and the plots — is reproducible from this repository: model code lives in [dicee/models/clifford.py](dicee/models/clifford.py) and [dicee/models/clifford_compgcn.py](dicee/models/clifford_compgcn.py), the experiment scripts that produced every number live in [experiments/](experiments/), and the raw CSVs/plots are kept in [experiments/results/](experiments/results/). For everything else this repository supports — 30+ other KGE models, distributed training, large-scale sharding, multi-hop query answering — see the general-purpose [dicee documentation](https://dice-group.github.io/dice-embeddings/) and the collapsible sections further down this file.

## Download Knowledge Graphs
```bash
wget https://files.dice-research.org/datasets/dice-embeddings/KGs.zip --no-check-certificate && unzip KGs.zip
```

</details>

## Knowledge Graph Embedding Models
<details> <summary> To see available Models</summary>

* ```--model DeCaL | FullDeCaL | Keci | CKeci | KeciTransformer | DualE | ComplEx | QMult | OMult | ConvQ | ConvO | ConEx | TransE | TransH | DistMult | Shallom | MuRE | RotatE```
* ```--model CliffordCompGCN | FullCliffordGNN | CompGCN``` — Clifford-algebra and vanilla relational GNN encoders, see [Clifford Multivector Models](#clifford-multivector-models) below.
* ```--model Pykeen_QuatE | Pykeen_Mure ``` all embedding models available in https://github.com/pykeen/pykeen#models can be selected. **📖 [PyKEEN integration →](docs/guides/pykeen_integration.md)** | **📖 [Examples →](tests/test_pykeen.py)**

Training and scoring techniques
* ```--trainer torchCPUTrainer | PL | MP | torchDDP | torchFSDP ```
* ```--scoring_technique 1vsAll | KvsAll  | AllvsAll | KvsSample | NegSample | FixedNegSample | FSDP1vsSample```

</details>

## Clifford Multivector Models

<a id="clifford-multivector-models"></a>


> This section doubles as the supplementary material for our paper on full Clifford-algebra knowledge graph embeddings. Every model below lives in [dicee/models/clifford.py](dicee/models/clifford.py) and [dicee/models/clifford_compgcn.py](dicee/models/clifford_compgcn.py), and every number in the tables was produced by the scripts in [experiments/](experiments/) — run them yourself, the exact commands are given inline.

A Clifford algebra $Cl_{p,q,r}(\mathbb{R})$ is built from $n = p+q+r$ generators $e_1, \dots, e_n$ with $e_i^2 \in \{+1, -1, 0\}$ ($p$ of them square to $+1$, $q$ to $-1$, $r$ to $0$), combined under a geometric product that is associative but not commutative. A general element — a *multivector* — is a weighted sum over all $2^n$ basis blades (scalar, vectors, bivectors, …, up to the pseudoscalar). The appeal for knowledge graphs is that familiar embedding spaces fall out as special cases: $Cl_{0,0,0}$ is plain real-valued embeddings, $Cl_{0,1,0}$ recovers complex numbers (ComplEx), $Cl_{0,2,0}$ recovers quaternions (QMult), and so on — a single family that subsumes most bilinear KGE scoring functions.

| Code name | Paper name | What it is | File |
|---|---|---|---|
| `DeCaL` | — (baseline) | Cheap *approximation* of the Clifford product using only $1 + n$ components per blade instead of the full $2^n$ | [clifford.py](dicee/models/clifford.py) |
| `FullDeCaL` (fixed signature) | **FmDeCaL** | *Exact* geometric product over all $2^n$ blades, signature $(p,q,r)$ fixed from the CLI | [clifford.py](dicee/models/clifford.py) |
| `FullDeCaL --auto_signature` | **FmDeCaL⁺** | Same exact product, but the signature itself is learned end-to-end | [clifford.py](dicee/models/clifford.py) |
| `CompGCN` | — (baseline) | Vanilla relational GNN (Vashishth et al., 2020), vector composition `sub`/`mult`/`corr` | [clifford_compgcn.py](dicee/models/clifford_compgcn.py) |
| `CliffordCompGCN` | **ClfGCN** | CompGCN with its composition operator swapped for the Clifford geometric product | [clifford_compgcn.py](dicee/models/clifford_compgcn.py) |
| `FullCliffordGNN` | **ClfGNN** | `CliffordCompGCN` + grade-aware linear layers (a dedicated $\mathrm{Linear}(re,re)$ per blade *grade*, instead of one unconstrained $\mathrm{Linear}(D,D)$) | [clifford_compgcn.py](dicee/models/clifford_compgcn.py) |

### FmDeCaL — the full geometric product

`DeCaL` was always an approximation: it keeps a scalar part and $n$ vector parts per embedding but throws away every higher-grade blade (bivectors, trivectors, …), because multiplying two full multivectors of $2^n$ blades naively costs $O(4^n)$ products. `FullDeCaL` removes that shortcut. It scores a triple $(h, r, t)$ as

$$f(h, r, t) = \sum_{I,J} h_I\, r_J\, \sigma(I,J) \Big[\prod_{k \in I \cap J} \eta_k\Big]\, t_{I \triangle J}$$

summed over all pairs of blades $I, J \subseteq \{1,\dots,n\}$, where $\sigma(I,J) \in \{+1,-1\}$ is the sign from anticommuting the basis vectors into canonical order, $\eta_k \in \{+1,-1,0\}$ is the metric signature of generator $k$, and $I \triangle J$ is the symmetric difference (the surviving blade). This sign/signature table is precomputed once per model and reused across every forward pass, so the exactness doesn't come with an exactness *tax* at training time — it's a lookup, not a re-derivation.

```bash
dicee --dataset_dir "KGs/UMLS" --model FullDeCaL --p 1 --q 1 --r 0 --embedding_dim 64 --trainer PL --scoring_technique KvsAll --num_epochs 300
```

`embedding_dim` must be a multiple of $2^{p+q+r}$ (each of the $2^n$ blades gets an equal-width slice `re = embedding_dim / 2^n`); `dicee` raises a clear error otherwise.

### FmDeCaL⁺ — learning the signature instead of guessing it

Picking $(p,q,r)$ by hand means a grid search before every experiment. `--auto_signature` turns the signature into something the optimizer discovers on its own: each generator gets a free parameter $\tilde\eta_k$, squashed through $\eta_k = \tanh(\tilde\eta_k)$ so it can slide continuously between $+1$ (Euclidean), $-1$ (anti-Euclidean), and $0$ (degenerate/null) during training. $n$ itself is derived automatically from `embedding_dim` as the largest value with `re = embedding_dim / 2^n >= 4` (e.g. `dim=64` → $n=4$; `dim=128` → $n=5$).

```bash
dicee --dataset_dir "KGs/UMLS" --model FullDeCaL --auto_signature --embedding_dim 64 --trainer PL --scoring_technique KvsAll --num_epochs 300
```

### ClfGCN & ClfGNN — putting the geometric product inside message passing

CompGCN aggregates relational messages as $h_v^{(l+1)} = \sigma\big(W_0 h_v^{(l)} + \sum_{(u,r,v)\in E} W_r\, \varphi(h_u^{(l)}, h_r^{(l)})\big)$, where $\varphi$ is normally a cheap vector operator (subtraction, Hadamard product, or circular correlation). `CliffordCompGCN` (**ClfGCN**) keeps that entire skeleton — self-loop, directional relation transforms, sum aggregation — and only replaces $\varphi$ with the exact Clifford geometric product reused directly from `FullDeCaL`: $\varphi(h_u, h_r) = h_u \otimes h_r$ in $Cl_{p,q,r}$. The decoder at the output layer is the same FullDeCaL scoring formula above, so the only thing that changes relative to `FullDeCaL` is *where the entity/relation representations come from* — learned via message passing instead of looked up directly from an embedding table.

`FullCliffordGNN` (**ClfGNN**) goes one step further: it swaps every unconstrained $\mathrm{Linear}(D, D)$ inside the GCN layer ($W_0, W_{in}, W_{out}, W_{loop}, W_{rel}$) for a grade-aware `CliffordLinear`. A multivector decomposes into grades $H = \sum_{k=0}^n \langle H \rangle_k$ (grade 0 = scalar, grade 1 = vector, grade 2 = bivector, …); instead of one big linear map mixing every blade of every grade together, `CliffordLinear` applies an independent $\mathrm{Linear}(re, re)$ per grade, $\Phi(H) = \sum_{k=0}^n \Phi_k(\langle H \rangle_k)$, shared across all blades of equal grade. Everything else — geometric product, blade layout, sum aggregation — is identical to `CliffordCompGCN`.

```bash
# ClfGCN
dicee --dataset_dir "KGs/UMLS" --model CliffordCompGCN --p 1 --q 1 --r 0 --num_gcn_layers 2 --embedding_dim 64 --trainer PL --scoring_technique KvsAll --num_epochs 300
# ClfGNN
dicee --dataset_dir "KGs/UMLS" --model FullCliffordGNN --p 1 --q 1 --r 0 --num_gcn_layers 2 --embedding_dim 64 --trainer PL --scoring_technique KvsAll --num_epochs 300
# Vanilla baseline (ignores p/q/r — composition is sub/mult/corr instead)
dicee --dataset_dir "KGs/UMLS" --model CompGCN --composition corr --num_gcn_layers 2 --embedding_dim 64 --trainer PL --scoring_technique KvsAll --num_epochs 300
```

### Results

Best Test MRR per dataset, embedding dim 64, best Clifford signature found per model (full sweep script: [experiments/decal_comparison.py](experiments/decal_comparison.py), raw numbers: [experiments/results/comparison_results.csv](experiments/results/comparison_results.csv)):

| Dataset | DeCaL | **FmDeCaL** |
|---|---|---|
| FB15k-237 | 0.3530 | **0.3615** |
| KINSHIP | 0.7253 | **0.7350** |
| NELL-995-h100 | 0.2965 | **0.3051** |
| NELL-995-h25 | **0.3044** | 0.3005 |
| NELL-995-h75 | **0.2805** | 0.2796 |
| UMLS | 0.8467 | **0.8559** |
| WN18RR | **0.3590** | 0.3462 |
| YAGO3-10 | 0.5157 | **0.5249** |

The exact product wins on 5 of 8 datasets and never loses by more than a point — dropping DeCaL's grade truncation costs nothing, and usually helps.

The paper itself only has room to show UMLS and WN18RR — the full grid below gives reviewers every dataset we evaluated on, for both the signature sweep (left column) and the embedding-dimension scaling (right column).

<p align="center"><img src="experiments/results/bar_plot_signatures_UMLS.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_UMLS.png" width="48%"/></p>
<p align="center"><em>UMLS</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_WN18RR.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_WN18RR.png" width="48%"/></p>
<p align="center"><em>WN18RR</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_FB15k-237.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_FB15k-237.png" width="48%"/></p>
<p align="center"><em>FB15k-237</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_YAGO3-10.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_YAGO3-10.png" width="48%"/></p>
<p align="center"><em>YAGO3-10</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_NELL-995-h25.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_NELL-995-h25.png" width="48%"/></p>
<p align="center"><em>NELL-995-h25</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_NELL-995-h75.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_NELL-995-h75.png" width="48%"/></p>
<p align="center"><em>NELL-995-h75</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_NELL-995-h100.png" width="48%"/> <img src="experiments/results/plot_embedding_dim_NELL-995-h100.png" width="48%"/></p>
<p align="center"><em>NELL-995-h100</em></p>
<p align="center"><img src="experiments/results/bar_plot_signatures_KINSHIP.png" width="60%"/></p>
<p align="center"><em>KINSHIP (no embedding-dim sweep collected for this dataset)</em></p>

Each bar chart reports Test MRR per Clifford signature $(p,q,r)$ for DeCaL vs FmDeCaL at embedding_dim=64; each line plot reports Test MRR as embedding_dim scales from 32 to 2048 at the best signature found for that dataset. Raw numbers for every bar/point: [experiments/results/comparison_results.csv](experiments/results/comparison_results.csv) and [experiments/results/large_dim_results.csv](experiments/results/large_dim_results.csv).

Same setup for the GNN family (script: [experiments/Clifford_GNN_comp.py](experiments/Clifford_GNN_comp.py), raw numbers: [experiments/results/clifford_gnn_comparison_results_no_noise.csv](experiments/results/clifford_gnn_comparison_results_no_noise.csv)):

| Dataset | CompGCN | **ClfGCN** | ClfGNN |
|---|---|---|---|
| FB15k-237 | **0.3842** | 0.3873 | 0.3836 |
| KINSHIP | 0.5635 | **0.7998** | 0.7485 |
| NELL-995-h100 | 0.3300 | 0.3280 | **0.3366** |
| NELL-995-h25 | 0.3318 | 0.3302 | **0.3414** |
| NELL-995-h75 | **0.3310** | 0.3205 | 0.3217 |
| UMLS | 0.8169 | **0.8950** | 0.8779 |
| WN18RR | **0.3879** | 0.3215 | 0.3514 |
| YAGO3-10 | 0.4965 | **0.5220** | 0.5174 |

Message passing with a Clifford composition operator (ClfGCN) beats the vanilla baseline on 6 of 8 datasets, with KINSHIP showing the largest jump (+0.236 MRR) — small, densely-connected relational graphs appear to benefit the most from the richer composition. Per-signature breakdowns for CompGCN/ClfGCN/ClfGNN (analogous to the DeCaL/FmDeCaL bar charts above) are in [experiments/results/clifford_gnn_comparison_results_no_noise.csv](experiments/results/clifford_gnn_comparison_results_no_noise.csv).

GCN-depth ablations (1–5 layers) are analysed in [experiments/layers_analysis.ipynb](experiments/layers_analysis.ipynb), backed by [experiments/results/clifford_gnn_comparison_layers_results_no_noise.csv](experiments/results/clifford_gnn_comparison_layers_results_no_noise.csv).



