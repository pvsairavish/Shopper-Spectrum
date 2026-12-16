import html
import json
import sys
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from src.clustering import compute_centroid_contributions, validate_rfm_inputs
from src.recommender import score_personalized_hybrid_from_items

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load application configuration with safe defaults."""
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "expected_artifact_version": "6.0",
        "models_dir": "models",
        "results_dir": "results",
        "default_rfm_inputs": {"recency": 45, "frequency": 3, "monetary": 850.0},
        "default_product_query": "GREEN VINTAGE SPOT BEAKER",
        "top_k_recommendations": 5,
    }


CONFIG = load_config()
MODELS_DIR = BASE_DIR / CONFIG.get("models_dir", "models")
RESULTS_DIR = BASE_DIR / CONFIG.get("results_dir", "results")
FIGURES_DIR = RESULTS_DIR / "figures"


THEME_TOKENS: dict[str, Any] = {
    "deep_forest": "#142D26",
    "primary": "#047857",
    "accent": "#10B981",
    "champagne": "#D4B483",
    "soft_tint": "#ECFDF5",
    "ivory_bg": "#F7F8F3",
    "white": "#FFFFFF",
    "text_primary": "#142D26",
    "text_muted": "#5C6F68",
    "border": "#DDE5DF",
    "chart_sequence": ["#047857", "#10B981", "#D4B483", "#64748B", "#BE123C", "#142D26"],
}

SEGMENT_STYLE: dict[str, dict[str, str]] = {
    "High-Value": {"fg": "#047857", "bg": "#ECFDF5", "border": "#A7F3D0", "icon": "diamond"},
    "Regular": {"fg": "#9A743B", "bg": "#FAF5EB", "border": "#EBDCC3", "icon": "groups"},
    "Occasional": {"fg": "#475569", "bg": "#F1F5F9", "border": "#CBD5E1", "icon": "schedule"},
    "At-Risk": {"fg": "#BE123C", "bg": "#FFF1F2", "border": "#FECDD3", "icon": "warning"},
}


def escape_html(val: Any) -> str:
    """Escape untrusted or artifact strings before embedding in HTML."""
    return html.escape(str(val), quote=True)


def get_segment_style(segment: str) -> dict[str, str]:
    """Return Emerald & Ivory semantic styling tokens for a customer segment."""
    return SEGMENT_STYLE.get(
        segment,
        {"fg": "#047857", "bg": "#ECFDF5", "border": "#A7F3D0", "icon": "groups"},
    )


def render_page_header(section: str, title: str, subtitle: str) -> None:
    """Render an enterprise breadcrumb, heading, and muted subtitle."""
    st.markdown(
        f"""
        <div class="ss-page-header">
            <div class="ss-breadcrumb">Workspace &nbsp;/&nbsp; {escape_html(section)}</div>
            <h1 class="ss-page-title">{escape_html(title)}</h1>
            <p class="ss-page-subtitle">{escape_html(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_altair_chart(chart: Any) -> Any:
    """Apply unified Emerald & Ivory typography, axes, and card spacing to Altair charts."""
    return (
        chart.configure(font="Inter, -apple-system, BlinkMacSystemFont, sans-serif", background="transparent")
        .configure_axis(
            labelColor="#5C6F68",
            titleColor="#142D26",
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight=600,
            gridColor="#E9EFEA",
            domainColor="#DDE5DF",
            tickColor="#DDE5DF",
        )
        .configure_legend(labelColor="#142D26", titleColor="#142D26", labelFontSize=11, titleFontSize=12)
        .configure_view(strokeWidth=0)
    )


def apply_custom_css() -> None:
    """Inject consistent Emerald & Ivory UI styling across all Streamlit pages."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }
            .stApp {
                background-color: #F7F8F3;
                color: #142D26;
            }
            .main .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1180px;
            }

            /* Sidebar — Deep Forest Emerald navigation chrome */
            section[data-testid="stSidebar"] {
                background-color: #142D26;
                border-right: 1px solid #2B5246;
            }
            section[data-testid="stSidebar"] * {
                color: #F4F7F2;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
                border-radius: 8px;
                margin: 0.15rem 0.45rem;
                padding: 0.45rem 0.65rem;
                transition: background-color 0.15s ease;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
                background-color: #1D3F35;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
                background-color: #047857;
                color: #FFFFFF;
                font-weight: 600;
            }
            .ss-brand-box {
                display: flex;
                align-items: center;
                gap: 0.7rem;
                padding: 0.35rem 0.25rem 0.85rem 0.25rem;
                border-bottom: 1px solid #2B5246;
                margin-bottom: 0.75rem;
            }
            .ss-brand-mark {
                width: 34px;
                height: 34px;
                border-radius: 9px;
                background: #047857;
                border: 1px solid #10B981;
                color: #FFFFFF;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 700;
                font-size: 0.9rem;
                letter-spacing: -0.02em;
                flex-shrink: 0;
            }
            .ss-brand-title {
                font-size: 0.96rem;
                font-weight: 700;
                color: #FFFFFF;
                line-height: 1.15;
            }
            .ss-brand-sub {
                font-size: 0.66rem;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: #D4B483;
                font-weight: 600;
                margin-top: 2px;
            }
            .ss-sidebar-footer {
                margin-top: 1.25rem;
                padding-top: 0.85rem;
                border-top: 1px solid #2B5246;
                font-size: 0.78rem;
                color: #C7D4CD;
                line-height: 1.5;
            }
            .ss-status-dot {
                display: inline-block;
                width: 8px;
                height: 8px;
                border-radius: 999px;
                background-color: #10B981;
                margin-right: 6px;
                vertical-align: middle;
            }

            /* Page header breadcrumb & typography */
            .ss-page-header {
                margin-bottom: 1.15rem;
                padding-bottom: 0.85rem;
                border-bottom: 1px solid #DDE5DF;
            }
            .ss-breadcrumb {
                font-size: 0.78rem;
                font-weight: 500;
                color: #5C6F68;
                margin-bottom: 0.2rem;
            }
            .ss-page-title {
                margin: 0;
                font-size: 1.85rem;
                font-weight: 700;
                letter-spacing: -0.025em;
                color: #142D26;
                line-height: 1.2;
            }
            .ss-page-subtitle {
                margin: 0.3rem 0 0 0;
                font-size: 0.95rem;
                color: #5C6F68;
            }

            /* KPI metric cards */
            div[data-testid="stMetric"] {
                background-color: #FFFFFF;
                border: 1px solid #DDE5DF;
                border-radius: 12px;
                padding: 0.9rem 1.05rem;
                box-shadow: 0 1px 3px rgba(20, 45, 38, 0.04);
            }
            div[data-testid="stMetricLabel"] p {
                color: #5C6F68;
                font-size: 0.8rem;
                font-weight: 600;
            }
            div[data-testid="stMetricValue"] {
                color: #142D26;
                font-weight: 700;
                font-variant-numeric: tabular-nums;
                letter-spacing: -0.02em;
            }

            /* Buttons & inputs */
            .stButton > button[kind="primary"],
            .stFormSubmitButton > button[kind="primary"] {
                background-color: #047857;
                border-color: #047857;
                color: #FFFFFF;
                border-radius: 8px;
                font-weight: 600;
            }
            .stButton > button[kind="primary"]:hover,
            .stFormSubmitButton > button[kind="primary"]:hover {
                background-color: #065F46;
                border-color: #065F46;
            }
            .stButton > button[kind="secondary"],
            .stDownloadButton > button {
                background-color: #FFFFFF;
                border: 1px solid #DDE5DF;
                color: #142D26;
                border-radius: 8px;
                font-weight: 500;
            }
            .stButton > button[kind="secondary"]:hover,
            .stDownloadButton > button:hover {
                border-color: #047857;
                color: #047857;
                background-color: #ECFDF5;
            }

            /* Module navigation strip */
            .ss-module-card {
                background: #FFFFFF;
                border: 1px solid #DDE5DF;
                border-top: 3px solid #D4B483;
                border-radius: 12px;
                padding: 0.85rem 1rem;
                box-shadow: 0 1px 2px rgba(20, 45, 38, 0.03);
            }
            .ss-module-num {
                color: #047857;
                font-size: 0.75rem;
                font-weight: 700;
                letter-spacing: 0.04em;
            }
            .ss-module-title {
                color: #142D26;
                font-size: 0.94rem;
                font-weight: 600;
                margin-top: 0.15rem;
            }
            .ss-module-desc {
                color: #5C6F68;
                font-size: 0.8rem;
                margin-top: 0.15rem;
            }

            /* Recommendation & segmentation cards */
            .rec-card {
                background: #FFFFFF;
                border: 1px solid #DDE5DF;
                border-left: 4px solid #047857;
                border-radius: 12px;
                padding: 0.85rem 1.1rem;
                margin-bottom: 0.65rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                box-shadow: 0 1px 2px rgba(20, 45, 38, 0.03);
            }
            .rec-title {
                font-weight: 600;
                color: #142D26;
                font-size: 0.96rem;
            }
            .rec-sub {
                color: #5C6F68;
                font-size: 0.8rem;
                margin-left: 0.45rem;
                font-variant-numeric: tabular-nums;
            }
            .rec-badge {
                background: #ECFDF5;
                color: #047857;
                border: 1px solid #A7F3D0;
                border-radius: 999px;
                padding: 0.22rem 0.7rem;
                font-size: 0.78rem;
                font-weight: 600;
                white-space: nowrap;
                font-variant-numeric: tabular-nums;
            }
            .segment-box {
                background: #FFFFFF;
                border: 1px solid #DDE5DF;
                border-radius: 12px;
                padding: 1.25rem 1.4rem;
                margin-top: 0.75rem;
                margin-bottom: 1rem;
                box-shadow: 0 1px 3px rgba(20, 45, 38, 0.04);
            }
            .cluster-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                border-radius: 999px;
                padding: 0.24rem 0.72rem;
                font-weight: 700;
                font-size: 0.8rem;
                margin-bottom: 0.45rem;
            }

            /* Consistent 12px cards, rounded inputs, tables, tabs & alerts */
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #FFFFFF;
                border: 1px solid #DDE5DF;
                border-radius: 12px;
                box-shadow: 0 1px 3px rgba(20, 45, 38, 0.04);
            }
            div[data-baseweb="input"] > div,
            div[data-baseweb="select"] > div,
            div[data-testid="stNumberInput"] > div > div {
                border-radius: 8px;
                border-color: #DDE5DF;
            }
            div[data-testid="stDataFrame"] {
                border: 1px solid #DDE5DF;
                border-radius: 12px;
                overflow: hidden;
            }
            div[data-testid="stAlert"] {
                border-radius: 12px;
            }
            button[data-baseweb="tab"] {
                font-weight: 600;
                color: #5C6F68;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                color: #047857;
            }
            .ss-empty-state {
                background: #FFFFFF;
                border: 1px dashed #CBD5CF;
                border-radius: 12px;
                padding: 1.5rem;
                text-align: center;
                color: #5C6F68;
                margin: 0.75rem 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def validate_loaded_artifacts(
    pipeline: Any,
    cluster_map: dict,
    rec_lookup: dict,
    cosine_lookup: dict,
    hybrid_bundle: dict,
    metadata: dict,
    catalog_df: pd.DataFrame,
    expected_version: str | None = None,
) -> None:
    """Strictly validate EVERY loaded model artifact, schema, dimension, and version (Audit Item 07)."""
    # 1. Clustering pipeline compatibility
    if not hasattr(pipeline, "predict"):
        raise ValueError("Loaded clustering pipeline lacks .predict() method.")
    if not hasattr(pipeline, "steps") or len(pipeline.steps) < 2:
        raise ValueError("Clustering pipeline must include preprocessing steps and final estimator.")
    try:
        smoke_cid = int(pipeline.predict(np.array([[45.0, 3.0, 850.0]], dtype=np.float64))[0])
    except Exception as exc:
        raise ValueError(f"Clustering pipeline failed 3-feature compatibility check: {exc}") from exc

    # 2. Cluster label map & training bounds
    for key in ["version", "training_bounds", "cluster_to_segment", "segment_descriptions", "cluster_profiles"]:
        if key not in cluster_map:
            raise ValueError(f"cluster_label_map.json missing required key: {key}")
    if str(smoke_cid) not in cluster_map["cluster_to_segment"]:
        raise ValueError(f"Predicted cluster {smoke_cid} missing from cluster_to_segment map.")

    # 3. Product catalog integrity
    if catalog_df.empty or not {"StockCode", "Description"}.issubset(catalog_df.columns):
        raise ValueError("product_catalog.csv is empty or missing required columns.")
    if catalog_df["StockCode"].duplicated().any():
        raise ValueError("product_catalog.csv contains duplicate StockCode rows.")
    catalog_scs = set(catalog_df["StockCode"].astype(str).str.strip().str.upper())

    # 4. Validate BOTH item lookups
    for lookup_name, lkp in [("recommendation_lookup.json", rec_lookup), ("recommendation_lookup_cosine.json", cosine_lookup)]:
        if not isinstance(lkp, dict) or len(lkp) == 0:
            raise ValueError(f"{lookup_name} is empty or malformed.")
        if set(lkp.keys()) != catalog_scs:
            raise ValueError(f"{lookup_name} StockCode keys do not match product_catalog.csv.")

    # 5. Validate personalized hybrid bundle dimensions & finite values
    req_bundle = {"stockcodes", "sc_to_idx", "idf", "svd_components", "item_tfidf_l2", "popular_stockcodes", "pop_rank_map"}
    if not isinstance(hybrid_bundle, dict) or not req_bundle.issubset(hybrid_bundle.keys()):
        raise ValueError(f"personalized_hybrid_bundle.pkl missing required keys: {sorted(req_bundle)}")
    b_scs = hybrid_bundle["stockcodes"]
    n_items = len(b_scs)
    if set(b_scs) != catalog_scs:
        raise ValueError("personalized_hybrid_bundle.pkl stockcodes do not match product_catalog.csv.")
    if len(hybrid_bundle["idf"]) != n_items:
        raise ValueError("personalized_hybrid_bundle.pkl idf length mismatch.")
    if hybrid_bundle["svd_components"].shape[1] != n_items:
        raise ValueError("personalized_hybrid_bundle.pkl svd_components column mismatch.")
    if hybrid_bundle["item_tfidf_l2"].shape[0] != n_items:
        raise ValueError("personalized_hybrid_bundle.pkl item_tfidf_l2 row mismatch.")
    if not (np.isfinite(hybrid_bundle["idf"]).all() and np.isfinite(hybrid_bundle["svd_components"]).all()):
        raise ValueError("personalized_hybrid_bundle.pkl contains non-finite weights.")

    # 6. Strict version compatibility
    meta_ver = str(metadata.get("version", ""))
    map_ver = str(cluster_map.get("version", ""))
    if not meta_ver or meta_ver != map_ver:
        raise ValueError(f"Artifact version mismatch: metadata={meta_ver!r} vs cluster_map={map_ver!r}")
    if expected_version and meta_ver != str(expected_version):
        raise ValueError(f"Incompatible artifact version {meta_ver!r}; expected {expected_version!r}")


@st.cache_resource(show_spinner="Loading V6 pipeline and recommendation catalog...")
def load_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load and strictly validate V6 clustering, catalog, and recommender artifacts."""
    required = [
        "best_clustering_pipeline.pkl",
        "cluster_label_map.json",
        "product_catalog.csv",
        "recommendation_lookup.json",
        "recommendation_lookup_cosine.json",
        "personalized_hybrid_bundle.pkl",
        "model_metadata.json",
    ]
    missing = [name for name in required if not (models_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts in {models_dir}: {', '.join(missing)}")

    pipeline = joblib.load(models_dir / "best_clustering_pipeline.pkl")
    with open(models_dir / "cluster_label_map.json", "r", encoding="utf-8") as f:
        cluster_map = json.load(f)
    with open(models_dir / "recommendation_lookup.json", "r", encoding="utf-8") as f:
        rec_lookup = json.load(f)
    with open(models_dir / "recommendation_lookup_cosine.json", "r", encoding="utf-8") as f:
        cosine_lookup = json.load(f)
    with open(models_dir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    hybrid_bundle = joblib.load(models_dir / "personalized_hybrid_bundle.pkl")

    catalog_df = pd.read_csv(models_dir / "product_catalog.csv", dtype={"StockCode": str})
    catalog_df["StockCode"] = catalog_df["StockCode"].astype(str).str.strip().str.upper()
    catalog_df["Description"] = catalog_df["Description"].astype(str).str.strip().str.upper()

    expected_ver = CONFIG.get("expected_artifact_version", "6.0")
    validate_loaded_artifacts(
        pipeline=pipeline,
        cluster_map=cluster_map,
        rec_lookup=rec_lookup,
        cosine_lookup=cosine_lookup,
        hybrid_bundle=hybrid_bundle,
        metadata=metadata,
        catalog_df=catalog_df,
        expected_version=expected_ver,
    )

    desc_to_scs: dict[str, list[str]] = {}
    sc_to_row: dict[str, dict[str, Any]] = {}
    for row in catalog_df.to_dict(orient="records"):
        sc = row["StockCode"]
        desc = row["Description"]
        sc_to_row[sc] = row
        desc_to_scs.setdefault(desc, []).append(sc)

    profiles_path = models_dir / "cluster_profiles.csv"
    profiles_df = pd.read_csv(profiles_path) if profiles_path.exists() else pd.DataFrame(cluster_map.get("cluster_profiles", []))

    return {
        "pipeline": pipeline,
        "cluster_map": cluster_map,
        "rec_lookup": rec_lookup,
        "cosine_lookup": cosine_lookup,
        "hybrid_bundle": hybrid_bundle,
        "metadata": metadata,
        "catalog_df": catalog_df,
        "desc_to_scs": desc_to_scs,
        "sc_to_row": sc_to_row,
        "product_names": sorted(desc_to_scs.keys()),
        "profiles_df": profiles_df,
        "runtime_env": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "trained_sklearn_version": metadata.get("provenance", {}).get("scikit_learn_version", "unknown"),
        },
    }


@st.cache_data(show_spinner=False)
def load_results_tables(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Load offline evaluation, cohort retention, and performance benchmark outputs."""
    tables: dict[str, Any] = {}
    for key, fname in [
        ("clustering", "clustering_comparison.csv"),
        ("personalized_rec", "recommendation_comparison.csv"),
        ("item_rec", "item_recommendation_comparison.csv"),
        ("basket_rec", "basket_recommendation_comparison.csv"),
        ("segments", "customer_segments.csv"),
        ("segment_insights", "segment_insights.csv"),
        ("market_basket", "market_basket_rules.csv"),
        ("cohort_retention", "cohort_retention.csv"),
        ("top15_heatmap", "top15_heatmap_matrix.csv"),
    ]:
        fpath = results_dir / fname
        if fpath.exists():
            tables[key] = pd.read_csv(fpath, index_col=0 if key in ("cohort_retention", "top15_heatmap") else None)

    perf_path = results_dir / "performance_benchmarks.json"
    if perf_path.exists():
        with open(perf_path, "r", encoding="utf-8") as f:
            tables["performance_benchmarks"] = json.load(f)

    cov_path = results_dir / "coverage_summary.txt"
    if cov_path.exists():
        tables["coverage_summary"] = cov_path.read_text(encoding="utf-8")
    return tables


def predict_customer_segment(
    recency: float,
    frequency: float,
    monetary: float,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Validate RFM inputs (min & max bounds), predict segment, and compute standardized centroid distances."""
    cluster_map = artifacts["cluster_map"]
    bounds = cluster_map.get("training_bounds")
    ood_warnings = validate_rfm_inputs(recency, frequency, monetary, bounds=bounds)

    pipeline = artifacts["pipeline"]
    features = np.array([[float(recency), float(frequency), float(monetary)]], dtype=np.float64)
    cluster_id = int(pipeline.predict(features)[0])
    segment = cluster_map["cluster_to_segment"].get(str(cluster_id), f"Cluster {cluster_id}")
    description = cluster_map.get("segment_descriptions", {}).get(segment, "")

    profile = None
    for row in cluster_map.get("cluster_profiles", []):
        if row.get("Segment") == segment or str(row.get("Cluster")) == str(cluster_id):
            profile = row
            break

    centroid_info = compute_centroid_contributions(features, pipeline, cluster_id, cluster_map["cluster_to_segment"])
    explanation = {
        "recency_diff_days": round(float(recency) - float(profile.get("Recency_Mean", 0.0)), 1) if profile else 0.0,
        "frequency_diff_orders": round(float(frequency) - float(profile.get("Frequency_Mean", 0.0)), 2) if profile else 0.0,
        "monetary_diff_gbp": round(float(monetary) - float(profile.get("Monetary_Mean", 0.0)), 2) if profile else 0.0,
        **centroid_info,
    }

    return {
        "cluster_id": cluster_id,
        "segment": segment,
        "description": description,
        "profile": profile,
        "ood_warnings": ood_warnings,
        "explanation": explanation,
    }


def predict_batch_segments(df_in: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    """Validate and segment a batch DataFrame containing Recency, Frequency, Monetary."""
    required_cols = {"Recency", "Frequency", "Monetary"}
    missing = required_cols - set(df_in.columns)
    if missing:
        raise ValueError(f"Batch CSV missing required columns: {sorted(missing)}")
    if df_in.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    out_df = df_in.copy()
    bounds = artifacts["cluster_map"].get("training_bounds")
    oods = []
    for _, row in out_df.iterrows():
        ood = validate_rfm_inputs(row["Recency"], row["Frequency"], row["Monetary"], bounds=bounds)
        oods.append("; ".join(ood) if ood else "In-Distribution")

    X_batch = out_df[["Recency", "Frequency", "Monetary"]].astype(np.float64).values
    preds = artifacts["pipeline"].predict(X_batch)
    c_map = artifacts["cluster_map"]["cluster_to_segment"]
    out_df["Predicted_Cluster"] = [int(c) for c in preds]
    out_df["Predicted_Segment"] = [c_map.get(str(int(c)), f"Cluster {int(c)}") for c in preds]
    out_df["Range_Check"] = oods
    return out_df


def resolve_product_query(query: str, artifacts: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Resolve a user query to matching StockCode variants or fuzzy suggestions."""
    normalized = str(query).strip().upper()
    if not normalized:
        return [], []

    rec_lookup = artifacts["rec_lookup"]
    desc_to_scs = artifacts["desc_to_scs"]
    product_names = artifacts["product_names"]

    if normalized in rec_lookup:
        return [normalized], []
    if normalized in desc_to_scs:
        return [sc for sc in desc_to_scs[normalized] if sc in rec_lookup], []

    substr_hits = [p for p in product_names if normalized in p][:5]
    fuzzy_hits = get_close_matches(normalized, product_names, n=5, cutoff=0.45)
    suggestions = list(dict.fromkeys(substr_hits + fuzzy_hits))[:5]
    return [], suggestions


def get_product_recommendations(
    query: str,
    artifacts: dict[str, Any],
    top_n: int = 5,
    method: str = "winning",
    preferred_stock_code: str | None = None,
):
    """Return recommendations for a StockCode or product name using winning or cosine lookup."""
    lookup = artifacts["cosine_lookup"] if method == "cosine" else artifacts["rec_lookup"]
    variants, suggestions = resolve_product_query(query, artifacts)
    if not variants:
        return None, [], suggestions, []

    chosen_sc = preferred_stock_code if (preferred_stock_code in variants) else variants[0]
    entry = lookup[chosen_sc]
    return (
        {"stock_code": chosen_sc, "description": entry["description"]},
        entry["recommendations"][:top_n],
        [],
        variants,
    )


def recommend_personalized_hybrid_basket(
    selected_stockcodes: list[str],
    artifacts: dict[str, Any],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Call shared src.recommender.score_personalized_hybrid_from_items() identically to evaluation."""
    if not selected_stockcodes:
        return []

    bundle = artifacts["hybrid_bundle"]
    sc_to_idx = bundle["sc_to_idx"]
    active_indices = [sc_to_idx[s] for s in selected_stockcodes if s in sc_to_idx]
    if not active_indices:
        return []

    sc_to_desc = {sc: row["Description"] for sc, row in artifacts["sc_to_row"].items()}
    return score_personalized_hybrid_from_items(
        active_indices=active_indices,
        svd_components=bundle["svd_components"],
        item_tfidf_l2=bundle["item_tfidf_l2"],
        idf=bundle["idf"],
        stockcodes=bundle["stockcodes"],
        sc_to_desc=sc_to_desc,
        popular_stockcodes=bundle["popular_stockcodes"],
        pop_rank_map=bundle["pop_rank_map"],
        top_k=top_n,
        svd_weight=0.5,
    )
