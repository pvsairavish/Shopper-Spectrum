<div align="center">

# 🛒 Shopper Spectrum V6 — E-Commerce Retail Intelligence Platform
### *Customer Segmentation, Cross-Sell Recommendations & Market Basket Analytics*

[![Python 3.13.15](https://img.shields.io/badge/Python-3.13.15-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn 1.10.0](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas 3.1.2](https://img.shields.io/badge/Pandas-3.1.2-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Streamlit Live App](https://img.shields.io/badge/Streamlit-Live%20App-047857?style=for-the-badge&logo=streamlit&logoColor=white)](https://shopper-spectrum-fazkvxrzohusddnrayvrzr.streamlit.app/)
[![Altair 6.4.0](https://img.shields.io/badge/Altair-6.4.0-10B981?style=for-the-badge)](https://altair-viz.github.io/)
[![Test Coverage 91%](https://img.shields.io/badge/Coverage-91%25%20CI%20Enforced-047857?style=for-the-badge)](./.github/workflows/ci.yml)
[![Release V6.0](https://img.shields.io/badge/Release-V6.0-142D26?style=for-the-badge)](./config.json)
[![Author](https://img.shields.io/badge/Author-Venkata%20Sai%20Ravish%20Punati-blueviolet?style=for-the-badge)](https://github.com/pvsairavish)

<br/>

[![System Architecture](https://img.shields.io/badge/System_Architecture-047857?style=for-the-badge)](#-system-architecture)
[![Model Architectures](https://img.shields.io/badge/Model_Architectures-10B981?style=for-the-badge)](#-model-and-recommender-architectures)
[![Step-by-Step Guide](https://img.shields.io/badge/Step--by--Step_Pipeline-D4B483?style=for-the-badge)](#-step-by-step-end-to-end-workflow)
[![Benchmarks](https://img.shields.io/badge/Verified_Benchmarks-142D26?style=for-the-badge)](#-verified-model-benchmarks)
[![Run Locally](https://img.shields.io/badge/Local_Setup-065F46?style=for-the-badge)](#-local-installation--setup)

---

### 🌐 **Live Interactive Web Application**
👉 **[Launch Shopper Spectrum V6 on Streamlit Cloud](https://shopper-spectrum-fazkvxrzohusddnrayvrzr.streamlit.app/)** 👈  
*[Explore Kaggle Notebook](./notebooks/Shopper_Spectrum_Complete.ipynb) · [GitHub Repository](https://github.com/pvsairavish/Shopper-Spectrum) · [CI Workflow](./.github/workflows/ci.yml) · [`requirements-lock.txt`](./requirements-lock.txt)*

</div>

---

## 📌 Table of Contents
- [Executive Summary](#-executive-summary)
- [Key Problems Addressed](#-key-problems-addressed)
- [System Architecture](#-system-architecture)
- [Model and Recommender Architectures](#-model-and-recommender-architectures)
- [Step-by-Step End-to-End Workflow](#-step-by-step-end-to-end-workflow)
- [Data Quality Audit & 20-Chart Visual EDA](#-data-quality-audit--20-chart-visual-eda)
- [Verified Model Benchmarks](#-verified-model-benchmarks)
- [Runtime Performance & CI Coverage](#-runtime-performance--ci-coverage)
- [Interactive UI / UX Design & Capabilities](#-interactive-ui--ux-design--capabilities)
- [Project Directory Structure](#-project-directory-structure)
- [Local Installation & Setup](#-local-installation--setup)
- [Author & Acknowledgements](#-author--acknowledgements)
- [Dataset Provenance & Disclaimer](#-dataset-provenance--disclaimer)

---

## 🚀 Executive Summary

**Shopper Spectrum V6** is an end-to-end E-Commerce & Retail Analytics platform engineered to segment customers by purchasing behavior and surface high-relevance cross-sell product recommendations. Built around an audited Online Retail transaction dataset (`541,909` raw records → **`391,150` clean rows** across **`4,334` customers**, **`18,402` invoices**, **`3,659` SKUs**, and **`£8.737M`** merchandise sales), the project pairs a reproducible training & 20-chart visual EDA notebook ([`notebooks/Shopper_Spectrum_Complete.ipynb`](./notebooks/Shopper_Spectrum_Complete.ipynb)) with a five-page **Emerald & Ivory** Streamlit application ([`app.py`](./app.py)):

1. **RFM Customer Segmentation:** Classifies single customers and bulk CSV uploads into four actionable tiers (**High-Value**, **Regular**, **Occasional**, **At-Risk**) using a unified `Log1p + StandardScaler → K-Means (k=4)` pipeline (`Silhouette = 0.3381`, `Stability ARI = 0.9418 ± 0.0376`), complete with min/max out-of-distribution (OOD) checks and standardized centroid z-distance explanations.
2. **Multi-Mode Product Recommendations:** Combines **Item Asymmetric Jaccard (`alpha=0.75`)** (`56.08%` held-out basket `HitRate@5`, `53.89%` catalog coverage), **Item Cosine (`Binary + TF-IDF`)** (`76.21%` future-search coverage), and an interactive **Personalized Hybrid Basket (`TruncatedSVD k=75 + TF-IDF`)** (`29.55%` full-history `HitRate@5`).
3. **Market Basket Association Rules:** Mines pairwise invoice cross-sell rules filtered interactively by **Lift**, **Confidence**, and product keyword/code (`100` pre-computed rules).
4. **Strict Reproducibility & Shared Source of Truth:** Core cleaning, clustering, and ranking logic live in [`src/`](./src) and are imported identically by the notebook, Streamlit runtime ([`utils.py`](./utils.py)), and automated CI test suite ([`tests/test_pipeline.py`](./tests/test_pipeline.py)).

---

## 🔍 Key Problems Addressed

| Retail Analytics Challenge | Shopper Spectrum V6 Solution |
| :--- | :--- |
| **Raw Transaction Noise & Service Codes** | 5-step cleaning funnel strips missing `CustomerID`s, `'C'` cancellations, non-positive quantities/prices, exact duplicates, and `1,542` non-merchandise service rows (`POST`, `M`, `C2`, `DOT`, etc.). |
| **Temporal & Label Leakage** | Enforces chronological `70% / 15% / 15%` invoice-level splitting (`val_cutoff_70pct` / `test_cutoff_85pct`) and fits `StockCode → Description` exclusively on historical transactions. |
| **Popularity Bias & Non-Deterministic Ties** | Evaluates against a strict `Item Popularity Baseline` (`0.17%` coverage) and applies deterministic 6-decimal rounding + popularity + lexicographical tie-breaking across unique display names. |
| **Multi-SKU Description Ambiguity & OOD Inputs** | Resolves shared product names (e.g., `COLUMBIAN CANDLE ROUND`) to selectable `StockCode` variants, and checks both min and max RFM training bounds before predicting segments. |
| **Offline-Online Logic Drift** | Centralizes scoring, tie-breaking, validation, and hybrid basket ranking in [`src/`](./src) and verifies exact equivalence and `91%` statement coverage on every commit. |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Ingestion, Integrity & Cleaning Layer (src/data_cleaning.py)"]
        A["data/online_retail.csv\n(541,909 Raw Rows)"] --> B["Schema Check + SHA-256 Audit\n(04f59d79...f5)"]
        B --> C["5-Stage Cleaning Funnel\n(391,150 Clean Rows | 4,334 Customers)"]
        C --> D["Chronological 3-Way Split\n(70% Train / 15% Val / 15% Test)"]
        C --> E["Full-Dataset Customer RFM\n& Cohort Retention Matrix"]
    end

    subgraph Model_Layer ["2. Modeling, Stability & Evaluation Layer (src/clustering.py & src/recommender.py)"]
        E --> F["5 Clustering Algorithms Compared\n+ 30-Iter Subsampling Stability ARI"]
        F --> G["Selected: Log1p + StandardScaler\n-> K-Means (k=4, ARI=0.9418)"]
        D --> H["Item & Personalized Recommenders\n(Asymmetric Jaccard / Cosine TF-IDF / Hybrid SVD)"]
        D --> I["Association Rule Mining\n(Support, Confidence, Lift)"]
    end

    subgraph Artifact_Layer ["3. Versioned Artifact & Validation Layer (models/ & results/)"]
        G --> J["best_clustering_pipeline.pkl\ncluster_label_map.json & profiles"]
        H --> K["recommendation_lookup.json\nrecommendation_lookup_cosine.json\npersonalized_hybrid_bundle.pkl"]
        I --> L["results/*.csv, benchmarks.json\ncoverage_summary.txt & 8 PNGs"]
        J --> M["utils.py Strict Loader\n(Schema, Dim, SKU & v6.0 Checks)"]
        K --> M
        L --> M
    end

    subgraph UI_Layer ["4. Emerald & Ivory Streamlit Platform (app.py & pages/)"]
        M --> N1["Executive Dashboard\nKPIs, Donut, Sequential Cohort Heatmap"]
        M --> N2["Customer Segmentation\nSingle RFM + Centroid Z-Diff & Batch CSV"]
        M --> N3["Product Recommendations\n3 Modes, Variants & Score Bars"]
        M --> N4["Market Basket Analysis\nInteractive Lift/Confidence Rules"]
        M --> N5["Model Performance\nSplit Benchmarks, Latency & Figures"]
    end
```

### Architecture Walkthrough (How the Layers Connect)
1. **Shared Core (`src/`):** Houses schema/SHA-256 verification, transaction cleaning, chronological splits, RFM calculations, OOD checks, centroid z-distance explanations, batched item similarity lookups, deterministic tie resolution, and hybrid scoring.
2. **Offline Training & EDA (`notebooks/Shopper_Spectrum_Complete.ipynb`):** Imports `src/`, audits data quality, renders 20 exploratory charts, benchmarks 5 clustering algorithms and 9–10 recommender formulations on held-out splits, refits final deployment models on clean full data, and exports `models/` + `results/`.
3. **Strict Artifact Guard (`utils.py`):** On startup, `validate_loaded_artifacts()` verifies that `best_clustering_pipeline.pkl` accepts 3 features, `cluster_label_map.json` matches version `6.0`, both item lookup JSONs contain all `3,659` catalog SKUs, and `personalized_hybrid_bundle.pkl` matrices have finite values matching catalog dimensions.
4. **Multipage Web Application (`app.py` + `pages/`):** Renders five focused analytical views styled via `.streamlit/config.toml` and centralized CSS/Altair helpers in `utils.py`.

---

## 🧠 Model and Recommender Architectures

```mermaid
flowchart LR
    subgraph Cluster_Arch ["RFM Clustering Pipeline"]
        R0["Raw Input:\nRecency, Frequency, Monetary"] --> R1["validate_rfm_inputs()\n(Min/Max Training Bounds)"]
        R1 --> R2["FunctionTransformer(log1p)\n-> StandardScaler"]
        R2 --> R3["K-Means (k=4)\nPredict Cluster + Z-Space Distances"]
    end

    subgraph Item_Arch ["Item-to-Item Recommenders (3,659 SKUs)"]
        I0["User Query\n(Name or StockCode)"] --> I1["resolve_product_query()\nVariants / Fuzzy Suggestions"]
        I1 --> I2["Winning: Asymmetric Jaccard\n(alpha=0.75) Lookup"]
        I1 --> I3["Alternative: Cosine Binary + TF-IDF\nLookup (76.21% Search Cov.)"]
    end

    subgraph Hybrid_Arch ["Personalized Hybrid Basket (SVD k=75 + TF-IDF)"]
        H0["Active Basket SKUs"] --> H1["0.5 * L2-Norm SVD Score\n(User x Item Latent Projection)"]
        H0 --> H2["0.5 * TF-IDF Cosine Score\n(Description Semantics)"]
        H1 --> H3["rank_candidates_deterministic()\n6-Dec Round -> Pop Rank -> Code"]
        H2 --> H3
    end
```

| Engine | Preprocessing / Features | Core Algorithm & Parameters | Output & Serving Artifact |
| :--- | :--- | :--- | :--- |
| **Customer Segmentation** | `Recency`, `Frequency`, `Monetary` → `np.log1p` → `StandardScaler` | `KMeans(n_clusters=4, random_state=42)` selected over DBSCAN, Ward, BIRCH, GMM | `best_clustering_pipeline.pkl` (`18.5 KB`) + `cluster_label_map.json` |
| **Winning Item Recommender** | Binary `CustomerID × StockCode` matrix | `Item Asymmetric Jaccard (alpha=0.75)` Top-10 per SKU (`6`-decimal deterministic ranking) | `recommendation_lookup.json` (`3.93 MB`, `3,659` keys) |
| **TF-IDF Item Alternative** | Binary interactions + SKU description TF-IDF | `Item Cosine — Binary + TF-IDF` Top-10 per SKU (`76.21%` search coverage) | `recommendation_lookup_cosine.json` (`3.94 MB`, `3,659` keys) |
| **Personalized Hybrid Basket** | `TruncatedSVD(n_components=75)` item factors + L2-normalized description TF-IDF | Weighted blend (`svd_weight = 0.5`) via `score_personalized_hybrid_from_items()` | `personalized_hybrid_bundle.pkl` (`2.38 MB`) |
| **Market Basket Rules** | Invoice-level `StockCode` co-occurrence | Pairwise Support, Confidence & Lift (`Top 100` filtered rules) | `results/market_basket_rules.csv` (`8.7 KB`) |

---

## 🔄 Step-by-Step End-to-End Workflow

### Step 1 — Dataset Acquisition & Integrity Verification
- Verify `data/online_retail.csv` matches **`48,581,636` bytes** and SHA-256 checksum `04f59d79e0263f7a5102d64b3a72edd22836355826cda66a162214cb2f35d2f5` (`compute_file_sha256()`).
- Validate all 8 required schema columns (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).

### Step 2 — 5-Stage Data Cleaning & 20-Chart Visual EDA
- Run `load_and_clean_transactions()` to track every dropped row cleanly through the 5-stage funnel:
  - `541,909` raw → `406,829` (non-null `CustomerID`, `-135,080`) → `397,924` (exclude `'C'` cancellations, `-8,905` post-CustomerID; `9,288` raw) → `397,884` (`Quantity > 0` & `UnitPrice > 0`, `-40`) → `392,692` (deduplicated, `-5,192` post-filter; `5,268` raw) → **`391,150`** (exclude service codes `POST`, `M`, `C2`, `DOT`, `BANK CHARGES`, `PADS`, `CRUK`, `D`, `-1,542`).
- Produce **20 visual EDA charts** in the Kaggle notebook covering country share, monthly volume & revenue trends, cleaning funnel, RFM distributions, cohort retention, elbow/silhouette diagnostics, 3D clusters, PCA projections, and product similarity heatmaps.

### Step 3 — Leakage-Free Chronological 3-Way Split
- `chronological_three_way_split()` partitions clean data by invoice timestamp without invoice overlap across boundaries:
  - **70% Train:** `273,815` rows (`<= 2023-10-07 13:34:00`)
  - **15% Validation:** `58,678` rows (`<= 2023-11-11 12:11:00`) — used for hyperparameter/model selection (`alpha=0.75`, `SVD k=75`, `w=0.5`)
  - **15% Untouched Test:** `58,657` rows (`> 2023-11-11 12:11:00`) — evaluated once for final benchmarks
- Canonical product catalog (`3,659` SKUs) fits descriptions strictly from historical rows (`fit_catalog_from_transactions()`), verified against future label mutation tests.

### Step 4 — RFM Feature Engineering & Clustering Selection
- Compute per-customer `Recency`, `Frequency`, `Monetary`, plus behavioral profiling features (`AvgOrderValue`, `UniqueProducts`, `TenureDays`).
- Transform RFM via `Log1p + StandardScaler` to tame extreme heavy-tailed skew, compare 5 clustering algorithms, and validate robustness using **30-iteration subsampling stability (70% / 80% / 90% fractions)**.
- Select **`K-Means (k=4)`** for achieving the best balance of cluster separation (`Silhouette = 0.3381`), high stability (`ARI = 0.9418`), native fast `.predict()`, and four balanced business tiers (minimum cluster size `686`).

### Step 5 — Recommender Evaluation, Market Basket Mining & Artifact Export
- Benchmark **9 item-to-item methods** across future purchase seed queries (`3,611` queries / `1,593` SKUs) and held-out invoice baskets (`2,318` test invoices), plus **10 personalized user-history ranking setups** across `1,208` warm test users and `235` cold-start users.
- Export all `8` deployment artifacts into `models/` and evaluation tables + `8` diagnostic figures into `results/`.

### Step 6 — Automated Testing, 91% CI Gate & Streamlit Deployment
- Lock exact dependencies in [`requirements-lock.txt`](./requirements-lock.txt) and validate invariants offline (even without the 48 MB raw CSV) via [`tests/fixtures/synthetic_retail.csv`](./tests/fixtures/synthetic_retail.csv) and Streamlit `AppTest` across all 5 pages.
- Serve the verified artifacts in the **Emerald & Ivory** multipage Streamlit interface.

---

## 📊 Data Quality Audit & 20-Chart Visual EDA

| Metric | Verified Value | Details |
| :--- | :---: | :--- |
| **Raw Dataset Rows** | `541,909` | Online Retail CSV (`48,581,636` bytes) |
| **Clean Analytical Rows** | `391,150` | `72.18%` retained after 5-stage deterministic cleaning |
| **Unique Customers** | `4,334` | Grouped into 4 RFM tiers (`High-Value`, `Regular`, `Occasional`, `At-Risk`) |
| **Clean Invoices / Orders** | `18,402` | Snapshot date `2023-12-10 12:50:00` |
| **Unique Merchandise SKUs** | `3,659` | Service & fee StockCodes excluded |
| **Total Merchandise Revenue** | `£8,737,227.64` | `Avg Order Value = £474.80` |
| **Monthly Cohort Retention** | `13` cohorts (`0..12` months) | Visualized via sequential heatmap & mean trajectory curve |

---

## 🤖 Verified Model Benchmarks

*All recommendation metrics below come strictly from the **15% Untouched Test** partition (`models/model_metadata.json` & `results/*.csv`).*

### 1. Customer Segmentation (`Log1p + StandardScaler` RFM Features)

| Model | Clusters | Silhouette ↑ | DB Index ↓ | CH Score ↑ | Mean Stability ARI ↑ | Min Cluster Size | Business Interpretability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **🏆 K-Means (k=4) (Selected)** | **4** | **0.3381** | **1.0131** | **3,329.68** | **0.9418** (`±0.0376`) | 686 | High (4 balanced tiers) |
| **Gaussian Mixture (GMM, k=4)** | 4 | 0.1752 | 1.7082 | 2,167.71 | **0.9565** (`±0.0366`) | 831 | High (4 balanced tiers) |
| **Agglomerative Ward (k=4)** | 4 | 0.2428 | 1.2255 | 2,780.10 | 0.4383 (`±0.1225`) | 633 | High (requires proxy predict) |
| **BIRCH (k=4)** | 4 | 0.1758 | 1.4422 | 1,868.99 | 0.3028 (`±0.0704`) | 215 | Moderate |
| **DBSCAN (eps=0.65, ms=5)** | 2 | 0.5641 | 0.3723 | 59.03 | N/A | 6 (`0.65%` noise) | Low (collapses to 2 clusters) |

#### Customer Segment Profiles (`models/cluster_profiles.csv` & `results/segment_insights.csv`)

| Segment | Customers (`Share`) | Total Revenue (`Share`) | Avg Recency | Avg Frequency | Avg Spend | Avg Unique SKUs | Avg Tenure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High-Value** | `686` (`15.83%`) | `£5,603,729.81` (`64.14%`) | `11.82 d` | `13.94` | `£8,168.70` | `156.88` | `299.05 d` |
| **Regular** | `1,177` (`27.16%`) | `£2,115,806.44` (`24.22%`) | `67.49 d` | `4.16` | `£1,797.63` | `74.29` | `195.33 d` |
| **At-Risk** | `1,636` (`37.75%`) | `£572,713.85` (`6.55%`) | `182.74 d` | `1.33` | `£350.07` | `22.33` | `26.43 d` |
| **Occasional** | `835` (`19.27%`) | `£444,977.54` (`5.09%`) | `18.29 d` | `2.12` | `£532.91` | `41.47` | `103.43 d` |

### 2. Item-to-Item Search (`3,611` Random Seeds) & Held-Out Basket Co-Occurrence (`2,318` Baskets)

| Method | Search `HitRate@5` | Search `Recent HitRate@5` | Search `NDCG@5` | Search Coverage | Basket `HitRate@5` | Basket `NDCG@5` | Basket `Precision@5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🏆 Item Asymmetric Jaccard (`α=0.75`)** | **0.1124** | **0.1233** | **0.0288** | `53.89%` | **0.5608** | **0.2379** | **0.1974** |
| **Item Cosine — Binary** | 0.1008 | 0.1134 | 0.0259 | `69.78%` | 0.5332 | 0.2271 | 0.1873 |
| **Item Jaccard Similarity** | 0.1005 | 0.1126 | 0.0260 | `70.23%` | 0.5280 | 0.2254 | 0.1868 |
| **Item Hybrid (`w=0.50 Jaccard + TF-IDF`)** | 0.0991 | 0.1209 | 0.0253 | `74.25%` | 0.5242 | 0.2224 | 0.1829 |
| **Item Cosine — Binary + TF-IDF** *(Alt. Lookup)* | 0.0928 | 0.1109 | 0.0240 | **76.21%** | 0.5078 | 0.2147 | 0.1750 |
| **Item Popularity Baseline** | 0.1055 | 0.1051 | 0.0248 | `0.17%` | 0.2563 | 0.0670 | 0.0618 |

### 3. Personalized User-History Ranking (`1,208` Warm Test Users)

| Method | Precision@5 | Recall@5 | NDCG@5 | HitRate@5 | Catalog Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🏆 Hybrid (`SVD k=75 + TF-IDF`)** | **0.0879** | **0.0343** | **0.0969** | **0.2955** | `20.70%` |
| **Truncated SVD (`k=75`)** | 0.0806 | 0.0335 | 0.0901 | 0.2823 | `18.74%` |
| **Cosine — Binary + TF-IDF** | 0.0743 | 0.0312 | 0.0824 | 0.2517 | `22.54%` |
| **Jaccard Similarity** | 0.0727 | 0.0302 | 0.0804 | 0.2533 | `18.16%` |
| **Popularity Baseline** *(Warm)* | 0.0290 | 0.0109 | 0.0316 | 0.1250 | `1.16%` |
| **Hybrid 2-Item Basket Sim (`k=75`)** *(UI Basket Mode)* | 0.0217 | 0.0138 | 0.0236 | 0.0894 | **40.67%** |

> [!NOTE]
> For **`235` Cold-Start Test Users** with no prior training history, the global popularity baseline records **`HitRate@5 = 26.38%`** (`NDCG@5 = 0.0773`, `Coverage = 0.14%`).

---

## ⚡ Runtime Performance & CI Coverage

### Core Inference Latency (`results/performance_benchmarks.json`)
*Measured under `Windows 11`, `AMD64`, `8 CPUs`, `Python 3.13.15`, `scikit-learn 1.10.0`, `pandas 3.1.2`, warm `@st.cache_resource` after `5` warm-up runs (core model/lookup timing, separate from browser page render):*

| Operation | Iterations | Mean Latency | P95 Latency |
| :--- | :---: | :---: | :---: |
| **Single RFM Prediction** | `100` | **`1.045 ms`** | `1.72 ms` |
| **1,000-Row Batch Segmentation** | `1` batch (`1,000` rows) | **`54.47 ms`** | — |
| **Item-to-Item JSON Lookup** | `100` | **`0.0022 ms`** | `0.0029 ms` |
| **Personalized Hybrid Basket (`k=75`)** | `20` | **`14.71 ms`** | `23.63 ms` |

### Automated Testing & Statement Coverage (`results/coverage_summary.txt`)
Enforced automatically by [`.github/workflows/ci.yml`](./.github/workflows/ci.yml) using `requirements-lock.txt` (`--fail-under=90` strictly across `src` and `utils`, alongside full 5-page `AppTest` rendering):

| Module | Statements | Missed | Statement Coverage |
| :--- | :---: | :---: | :---: |
| `src/clustering.py` | 50 | 2 | **96%** |
| `src/data_cleaning.py` | 85 | 4 | **95%** |
| `src/recommender.py` | 171 | 18 | **89%** |
| `utils.py` | 189 | 21 | **89%** |
| **Total (`src` + `utils`)** | **495** | **45** | **91%** |

---

## 🎨 Interactive UI / UX Design & Capabilities

Designed with the **Emerald & Ivory** corporate analytics system ([`.streamlit/config.toml`](./.streamlit/config.toml) + [`utils.py`](./utils.py)): deep forest sidebar (`#142D26`), warm ivory workspace (`#F7F8F3`), pure white `12px` KPI cards (`#FFFFFF`), Emerald primary actions (`#047857`), champagne accents (`#D4B483`), Inter typography, Material Symbols navigation icons, and Altair visualizations.

```mermaid
sequenceDiagram
    autonumber
    actor Analyst as Retail Analyst
    participant App as app.py (Nav & Artifact Guard)
    participant Utils as utils.py (Cache, Theme & Validators)
    participant Pages as 5 Streamlit Pages
    participant Models as models/ & results/

    Analyst->>App: Open Streamlit App (localhost:8501)
    App->>Utils: load_artifacts() + validate_loaded_artifacts()
    Utils->>Models: Read & verify .pkl, .json, .csv (v6.0)
    Models-->>Utils: Validated Pipeline, Lookups & Results
    Analyst->>Pages: Interact with Dashboard / RFM / Recommender / Rules
    Pages->>Utils: predict_customer_segment() / get_product_recommendations()
    Utils-->>Pages: Semantic Segment + Z-Diff / Top-5 Cards + Score Chart
    Pages-->>Analyst: Render Interactive Altair Visuals & CSV Downloads
```

- **🏠 Executive Dashboard (`pages/dashboard.py`):** 5 KPI metrics (`£8.74M` Revenue, `4,334` Customers, `18,402` Orders, `£474.80` AOV, `3,659` SKUs), semantic **Revenue Share** horizontal bar chart, **Customer Segments** donut chart with centered customer count, 3-card module overview strip, **Sequential Cohort Retention Heatmap** + Mean Retention trajectory chart, top-10 catalog table, and CSV exports.
- **👥 Customer Segmentation (`pages/segmentation.py`):** Single-customer 3-column RFM form with min/max OOD warnings, semantic segment badge + inline SVG icon, standardized centroid z-distance bar chart & table, plus **Batch CSV Segmentation** with template & export download.
- **🛒 Product Recommendations (`pages/recommendations.py`):** Supports **Winning Asymmetric Jaccard**, **Cosine Binary + TF-IDF**, and **Personalized Multi-Item Hybrid Basket**, complete with multi-variant StockCode disambiguation, fuzzy `"Did you mean"` suggestions, and a Top-5 **Ranking Score Profile** bar chart.
- **🧺 Market Basket Analysis (`pages/market_basket.py`):** Interactive sliders for `Minimum Lift` and `Minimum Confidence`, SKU/name search filter, KPI counters, **Top Product Pairs by Lift** chart, empty-state handling, and filtered CSV download.
- **📈 Model Performance (`pages/model_performance.py`):** Split-evaluated clustering, personalized ranking, item search, and held-out basket tables & Altair bar charts, runtime latency metrics, SHA-256 provenance, expandable coverage report, and 8 saved diagnostic PNGs.

---

## 📂 Project Directory Structure

```text
Shopper Spectrum/
├── app.py                                   # Multipage Streamlit entrypoint (WORKSPACE navigation)
├── utils.py                                 # Theme CSS, Altair styler, cached loaders & strict validators
├── config.json                              # App configuration & expected artifact version ("6.0")
├── requirements.txt                         # Core Python package requirements
├── requirements-lock.txt                    # Exact frozen CI dependencies (Python 3.13.15)
├── README.md                                # Project documentation & architecture guide
├── .gitignore
├── .streamlit/
│   └── config.toml                          # Emerald & Ivory Streamlit theme configuration
├── .github/
│   └── workflows/
│       └── ci.yml                           # GitHub Actions CI enforcing >=90% coverage
├── data/
│   └── online_retail.csv                    # Raw dataset (local only; 48.58 MB; omitted from submission ZIP)
├── notebooks/
│   └── Shopper_Spectrum_Complete.ipynb      # Part 1 Kaggle EDA (20 charts) & V6 training notebook
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py                     # Schema check, SHA-256, 5-stage funnel, RFM & catalog fitting
│   ├── clustering.py                        # RFM validation, min/max OOD bounds & z-space centroid diffs
│   └── recommender.py                       # Split helper, ranking metrics, batched similarity & hybrid scorer
├── pages/
│   ├── dashboard.py                         # Executive KPIs, donut, sequential cohort heatmap & CSV exports
│   ├── segmentation.py                      # Single & batch RFM segmentation + centroid z-distance chart
│   ├── recommendations.py                   # 3 recommendation modes, StockCode variants & score bar chart
│   ├── market_basket.py                     # Interactive Support / Confidence / Lift association rules
│   └── model_performance.py                 # Split benchmarks, latency metrics, coverage & 8 PNG figures
├── models/
│   ├── best_clustering_pipeline.pkl         # Unified Log1p + StandardScaler -> K-Means k=4 (18.9 KB)
│   ├── cluster_label_map.json               # Segment labels, descriptions & RFM bounds (2.0 KB)
│   ├── cluster_profiles.csv                 # Segment centroid summary table (0.3 KB)
│   ├── model_metadata.json                  # SHA-256 provenance, splits & split benchmarks (12.2 KB)
│   ├── personalized_hybrid_bundle.pkl       # SVD k=75 + L2 TF-IDF hybrid recommender (2.49 MB)
│   ├── product_catalog.csv                  # Canonical StockCode <-> Description catalog, 3,659 SKUs (209 KB)
│   ├── recommendation_lookup.json           # Winning Item Asymmetric Jaccard lookup (4.12 MB)
│   └── recommendation_lookup_cosine.json    # Alternative Item Cosine + TF-IDF lookup (4.13 MB)
├── results/
│   ├── clustering_comparison.csv            # 5-model clustering & stability ARI benchmark
│   ├── recommendation_comparison.csv        # 15% test personalized ranking comparison
│   ├── item_recommendation_comparison.csv   # 15% test seed-SKU search comparison
│   ├── basket_recommendation_comparison.csv # 15% test held-out basket co-occurrence
│   ├── validation_personalized_comparison.csv # Validation split comparison evidence
│   ├── customer_segments.csv                # Full 4,334-customer RFM & cluster table
│   ├── segment_insights.csv                 # Aggregated revenue & customer share summary
│   ├── market_basket_rules.csv              # Top 100 invoice association rules
│   ├── cohort_retention.csv                 # Monthly cohort retention matrix (%)
│   ├── top15_heatmap_matrix.csv             # Exact top-15 similarity matrix for verification
│   ├── performance_benchmarks.json          # Repeated inference latency benchmarks
│   ├── coverage_summary.txt                 # Latest src + utils coverage summary
│   └── figures/                             # 8 exported diagnostic & evaluation PNG charts
└── tests/
    ├── fixtures/synthetic_retail.csv        # Dataset-independent synthetic fixture for CI
    └── test_pipeline.py                     # 9 unit, leakage, tie-break, equivalence & AppTest checks
```

---

## 💻 Local Installation & Setup

### 1. Create and Activate Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
# Exact locked environment matching CI & trained V6 models (Recommended)
pip install -r requirements-lock.txt

# Or flexible minimum versions
pip install -r requirements.txt
```

### 3. Verify Dataset Checksum *(Needed Only to Re-Run the Training Notebook)*
Download [`online_retail.csv`](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view?usp=sharing) into `data/online_retail.csv` and verify:
```powershell
Get-FileHash data\online_retail.csv -Algorithm SHA256
# Expected: 04F59D79E0263F7A5102D64B3A72EDD22836355826CDA66A162214CB2F35D2F5
```

### 4. Run Automated Tests & Coverage Check
```powershell
.\.venv\Scripts\python.exe -m coverage run --source=src,utils -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m coverage report -m --fail-under=90
```

### 5. Launch the Streamlit Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open your browser at **`http://localhost:8501`** — or open the deployed app directly at **[Shopper Spectrum V6 Live App](https://shopper-spectrum-fazkvxrzohusddnrayvrzr.streamlit.app/)**.

---

## 👨‍💻 Author & Acknowledgements

**Venkata Sai Ravish Punati**  
- **GitHub:** [@pvsairavish](https://github.com/pvsairavish)  
- **Repository:** [Shopper-Spectrum](https://github.com/pvsairavish/Shopper-Spectrum)  
- **Email:** punatiravish@gmail.com  
- **Live App:** [https://shopper-spectrum-fazkvxrzohusddnrayvrzr.streamlit.app/](https://shopper-spectrum-fazkvxrzohusddnrayvrzr.streamlit.app/)

---

## ⚖️ Dataset Provenance & Disclaimer

- **Original Dataset Source:** [Online Retail Dataset (Google Drive)](https://drive.google.com/file/d/1rzRwxm_CJxcRzfoo9Ix37A2JTlMummY-/view?usp=sharing) · SHA-256 `04f59d79e0263f7a5102d64b3a72edd22836355826cda66a162214cb2f35d2f5`.
- *Academic & Analytical Note:* Customer segment labels (`High-Value`, `Regular`, `Occasional`, `At-Risk`) are unsupervised K-Means cluster assignments calibrated on historical RFM behavior (`Snapshot: 2023-12-10 12:50:00`), not supervised churn probabilities.
