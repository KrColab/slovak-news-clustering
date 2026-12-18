# Slovak News Clustering

[![CI](https://github.com/KrColab/slovak-news-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/KrColab/slovak-news-clustering/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/package%20manager-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Unsupervised topic clustering of short Slovak news articles, benchmarking classical lexical representations (**TF-IDF + LSA**) against dense Slovak and multilingual transformer embeddings (**`e5-sk-small`**, **`multilingual-e5-large-instruct`**) with **K-Means** and **UMAP + HDBSCAN**.

---

## Overview & Motivation

Clustering short news texts in a richly inflected language like Slovak presents two core challenges:
1. **Morphological complexity:** Inflection disperses term frequencies across word forms, requiring lemmatization (via Stanza) for lexical BoW/TF-IDF baselines.
2. **Short document length:** Following the **SkMTEB** `SMESumCategoryClustering` protocol (`NaiveNeuron/SMESum`, `test` split, `title + introduction`), articles have a median length of just **19 words** (mean **20.0 words**) across **7,233 documents** and **12 editorial categories**—giving lexical methods very little token overlap.

This project evaluates representation quality, clustering algorithms, hyperparameter sensitivity, seed stability, out-of-sample generalization (20% holdout assignment), and human interpretability via **c-TF-IDF** keywords and **Word Intrusion Test** sheets. A control benchmark on **20 Newsgroups** (18,174 documents, 20 categories, median 86 words) validates the pipeline across languages and document lengths.

---

## Key Results

### SMESum (`7,233` Slovak news articles, `12` categories)

| Method | Clusters | Noise | V-measure | V-measure (no noise) | Homogeneity | Completeness | ARI | ARI (no noise) | 10-Seed ARI | Holdout Assigned | Holdout ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tfidf` + KMeans (`k=12`) | 12 | 0.0% | 0.157 | — | 0.174 | 0.142 | 0.100 | — | 0.538 | 100.0% | 0.067 |
| `tfidf` + KMeans (`k=30`, sil.) | 30 | 0.0% | 0.164 | — | 0.227 | 0.128 | 0.042 | — | 0.468 | 100.0% | 0.036 |
| `e5-sk-small` + KMeans (`k=12`) | 12 | 0.0% | 0.350 | — | 0.414 | 0.303 | 0.200 | — | 0.701 | 100.0% | 0.191 |
| `e5-sk-small` + KMeans (`k=3`, sil.) | 3 | 0.0% | 0.313 | — | 0.241 | 0.445 | 0.235 | — | 0.961 | 100.0% | 0.200 |
| `e5-sk-small` + UMAP + HDBSCAN (`eom`) | 56 | 42.6% | 0.363 | **0.487** | 0.455 | 0.302 | 0.132 | **0.278** | **0.989** | 100.0% | 0.128 |
| `e5-sk-small` + UMAP + HDBSCAN (`leaf`) | 70 | 54.4% | 0.294 | 0.469 | 0.355 | 0.251 | 0.027 | 0.093 | 0.662 | 30.5% | 0.007 |
| **`me5-large-instruct` + KMeans (`k=12`)** | **12** | **0.0%** | **0.426** | — | **0.502** | **0.369** | **0.261** | — | 0.703 | **100.0%** | **0.253** |
| `me5-large-instruct` + KMeans (`k=2`, sil.) | 2 | 0.0% | 0.313 | — | 0.189 | 0.907 | 0.143 | — | 1.000 | 100.0% | 0.142 |
| `me5-large-instruct` + UMAP + HDBSCAN (`eom`) | 109 | 27.2% | 0.317 | 0.388 | 0.503 | 0.231 | 0.027 | 0.050 | 0.651 | 68.2% | 0.089 |
| `me5-large-instruct` + UMAP + HDBSCAN (`leaf`) | 118 | 31.2% | 0.311 | 0.392 | 0.487 | 0.229 | 0.023 | 0.048 | 0.622 | 63.0% | 0.035 |

### Control Benchmark: 20 Newsgroups (`18,174` posts, `20` categories)

| Method | Clusters | Noise | V-measure | V-measure (no noise) | ARI | ARI (no noise) | 10-Seed ARI | Holdout ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tfidf` + KMeans (`k=20`) | 20 | 0.0% | 0.410 | — | 0.209 | — | 0.581 | 0.225 |
| **`e5-sk-small` + KMeans (`k=20`)** | **20** | **0.0%** | **0.533** | — | **0.385** | — | **0.770** | **0.382** |
| `e5-sk-small` + UMAP + HDBSCAN (`eom`) | 91 | 36.3% | 0.504 | **0.675** | 0.154 | **0.553** | 0.611 | 0.145 |

### Key Findings

- **Transformer embeddings outperform TF-IDF + LSA by 2.2x–2.7x:** On SMESum, `me5-large-instruct + KMeans (k=12)` reaches **V-measure = 0.426** and **ARI = 0.261** (with **0.253** on unseen 20% holdout data), compared to `0.157` / `0.100` for lemmatized TF-IDF + LSA. Even the lightweight `e5-sk-small` more than doubles V-measure (`0.350`) while running ~29x faster than `me5-large-instruct` (11.1 s vs. 323.1 s).
- **K-Means vs. UMAP + HDBSCAN trade-off:** K-Means assigns 100% of documents and aligns best with broad editorial sections, whereas UMAP + HDBSCAN (`eom` / `leaf`) discovers 56–118 fine-grained subtopics (e.g., *economic impact of Brexit*, *NASA/space*, *central banks*) with **~70–75% homogeneity** on non-noise points, at the cost of flagging 27%–54% of short news items as noise (`-1`).
- **Prefix ablation (`outputs/sme/prefix_ablation.csv`):** Evaluating `e5-sk-small` over 10 seeds at `k=12` confirmed that omitting the `"query: "` prefix yields higher clustering quality (**V-measure `0.3590 ± 0.0085`** without prefix vs. **`0.3503 ± 0.0053`** with `"query: "`), consistent with the model card guidance for symmetric tasks.
- **Silhouette heuristic pitfall:** Global cosine silhouette peaked at `k=2` or `k=3` on dense embeddings because *sports* separates cleanly as an isolated island in embedding space, demonstrating why silhouette alone underestimates topic granularity in imbalanced news corpora.

---

## Visualizations

### 2D UMAP Projection (`me5-large-instruct + KMeans, k=12`)
![2D UMAP projection of SMESum clusters](docs/figures/mapa_me5-large-instruct_kmeans_k12.png)
*Sports topics (clusters 3 and 10) form a distinct island separated from domestic/international news, economy, crime, and tech.*

### Cluster-to-Category Contingency Heatmap (`me5-large-instruct + KMeans, k=12`)
![Cluster vs category confusion heatmap](docs/figures/heatmapa_me5-large-instruct_kmeans_k12.png)
*Strong alignment for macroeconomics (`ekonomika`), collective & individual sports (`sport`), foreign affairs (`svet`), and tech (`tech`).*

### Stability Across 10 Random Seeds
![Stability across 10 seeds](docs/figures/stabilita.png)
*Pairwise ARI across 10 seeds plus V-measure and ARI against ground-truth categories for all evaluated pipelines.*

---

## Architecture & Reproducibility

All experiment parameters (dataset HF revision hashes, model commits, random seeds, UMAP/HDBSCAN settings, and visualization palettes) live in [`config.yaml`](config.yaml). Results and nested runs are tracked with **MLflow** (`sqlite:///mlflow.db`), while embeddings and Stanza lemmatization outputs are cached on disk under `data/`.

```text
├── config.yaml                 # Centralized experiment configuration (no hardcoded params)
├── docs/
│   ├── figures/                # Selected PNG figures for documentation
│   ├── report.md               # Full Slovak technical report
│   └── report.pdf              # Compiled PDF report
├── notebooks/
│   ├── make_report_nb.py       # Reproducible notebook generator
│   └── report.ipynb            # Interactive results inspection notebook
├── outputs/
│   ├── sme/                    # SMESum CSV tables, cluster keywords, sensitivity & ablation
│   └── 20ng/                   # 20 Newsgroups control benchmark CSV tables
├── src/
│   ├── config.py               # YAML config loader & deterministic dataset hashing
│   ├── data.py                 # SMESum (HuggingFace) and 20 Newsgroups loaders
│   ├── preprocess.py           # Text cleaning, Stanza SK lemmatization & TF-IDF/embedding splits
│   ├── embed.py                # TF-IDF + SVD (LSA) & SentenceTransformers encoding with caching
│   ├── cluster.py              # KMeans, silhouette curves, UMAP + HDBSCAN & holdout prediction
│   ├── describe.py             # c-TF-IDF keywords, representative docs & word intrusion sheets
│   ├── evaluate.py             # V-measure, Homogeneity, Completeness, ARI, Silhouette, DB, stability
│   ├── viz.py                  # Plotly visualizations (UMAP maps, heatmaps, stability boxplots)
│   └── run.py                  # End-to-end experiment runner & MLflow logger
└── tests/                      # Fast offline unit tests (pytest)
```

---

## Quickstart

### Setup

```bash
uv sync
```

### Run Tests & Linting

Unit tests run completely offline without downloading HuggingFace models or Stanza pipelines:

```bash
uv run ruff check .
uv run pytest -v
```

### Run Experiments

```bash
# Main SMESum experiment
uv run python -m src.run --dataset sme

# Control benchmark on 20 Newsgroups
uv run python -m src.run --dataset 20ng --models e5-sk-small

# Launch MLflow UI to inspect runs & artifacts
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Future Work

- **LLM-assisted cluster naming:** Wire an LLM provider into the optional `namer` hook in `src/describe.py` (`describe.llm_name`) to automatically summarize c-TF-IDF keywords and representative headlines into concise topic titles.
- **Soft assignment for HDBSCAN noise:** Reduce the 27%–54% noise rate on short news leads using HDBSCAN membership probabilities (`all_points_membership_vectors`) or cosine similarity fallback to cluster centroids.
- **Full-article context & boilerplate filtering:** Combine article titles with leading body paragraphs and strip editorial tags (*Online prenos*, *Podcast*, *Minúta po minúte*).

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
