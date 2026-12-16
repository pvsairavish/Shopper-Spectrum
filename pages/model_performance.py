import time

import altair as alt
import numpy as np
import streamlit as st

from utils import (
    FIGURES_DIR,
    MODELS_DIR,
    THEME_TOKENS,
    apply_custom_css,
    load_artifacts,
    load_results_tables,
    render_page_header,
    style_altair_chart,
)

apply_custom_css()

artifacts = load_artifacts()
results = load_results_tables()
meta = artifacts["metadata"]
splits = meta.get("splits", {})
env = artifacts["runtime_env"]
prov = meta.get("provenance", {})

render_page_header(
    "Model Performance",
    "Model performance & provenance",
    "Evaluation across Customer Segmentation, Personalized Recommendations, Item-to-Item Search & Held-Out Baskets (70% Train / 15% Validation / 15% Untouched Test).",
)

# 1. Customer Segmentation
st.markdown("### 1. Customer Segmentation (RFM Clustering)")
st.caption(
    f"Selected Pipeline: **{meta.get('selected_preprocessing', 'Log1p + StandardScaler')} → "
    f"{meta.get('selected_clustering_model', 'K-Means (k=4)')}** | "
    "30-iteration subsampling stability across 70%/80%/90% fractions (refitting full pipeline)."
)
clustering_df = results.get("clustering")
if clustering_df is not None and not clustering_df.empty:
    st.dataframe(clustering_df, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Silhouette Score by Algorithm")
            sil_chart = (
                alt.Chart(clustering_df)
                .mark_bar(color=THEME_TOKENS["primary"], cornerRadiusTopRight=6, cornerRadiusTopLeft=6)
                .encode(
                    x=alt.X("Model:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-15)),
                    y=alt.Y("Silhouette:Q", title="Silhouette Score"),
                    tooltip=["Model", "Silhouette"],
                )
                .properties(height=240)
            )
            st.altair_chart(style_altair_chart(sil_chart), width="stretch")
    with c2:
        with st.container(border=True):
            st.markdown("#### Mean Subsampling Stability (ARI)")
            stab_df = clustering_df.dropna(subset=["Stability_ARI_Mean"]).copy()
            ari_chart = (
                alt.Chart(stab_df)
                .mark_bar(color=THEME_TOKENS["accent"], cornerRadiusTopRight=6, cornerRadiusTopLeft=6)
                .encode(
                    x=alt.X("Model:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-15)),
                    y=alt.Y("Stability_ARI_Mean:Q", title="Mean Stability ARI"),
                    tooltip=["Model", "Stability_ARI_Mean"],
                )
                .properties(height=240)
            )
            st.altair_chart(style_altair_chart(ari_chart), width="stretch")

st.markdown("---")

# 2. Personalized User-History Recommendations
st.markdown("### 2. Personalized User-History Recommendations (15% Untouched Test)")
st.caption(
    f"Selected on Validation: **{meta.get('selected_personalized_recommender', 'Hybrid')}** (`SVD k={meta.get('best_svd_components', 75)}`) | "
    f"Evaluated on **{splits.get('test_warm_users', 1208):,}** warm test users."
)
pers_df = results.get("personalized_rec")
if pers_df is not None and not pers_df.empty:
    st.dataframe(pers_df, width="stretch", hide_index=True)
    pers_melted = pers_df.melt(id_vars=["Method"], value_vars=["HitRate@5", "NDCG@5"], var_name="Metric", value_name="Score")
    p1, p2 = st.columns(2)
    with p1:
        with st.container(border=True):
            st.markdown("#### Personalized HitRate@5 & NDCG@5")
            pers_chart = (
                alt.Chart(pers_melted)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusTopLeft=5)
                .encode(
                    x=alt.X("Method:N", title=None, axis=alt.Axis(labelAngle=-18)),
                    y=alt.Y("Score:Q", title="Score"),
                    xOffset="Metric:N",
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(domain=["HitRate@5", "NDCG@5"], range=[THEME_TOKENS["primary"], THEME_TOKENS["champagne"]]),
                    ),
                    tooltip=["Method", "Metric", "Score"],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair_chart(pers_chart), width="stretch")
    with p2:
        with st.container(border=True):
            st.markdown("#### Personalized Catalog Coverage (%)")
            cov_chart = (
                alt.Chart(pers_df)
                .mark_bar(color=THEME_TOKENS["accent"], cornerRadiusTopRight=5, cornerRadiusTopLeft=5)
                .encode(
                    x=alt.X("Method:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-18)),
                    y=alt.Y("Catalog_Coverage_Pct:Q", title="Coverage (%)"),
                    tooltip=["Method", "Catalog_Coverage_Pct"],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair_chart(cov_chart), width="stretch")

st.markdown("---")

# 3. Item-to-Item Search & Held-Out Basket Co-Occurrence
st.markdown("### 3. Item-to-Item Product Search & Held-Out Invoice Basket Evaluation (15% Untouched Test)")
st.caption(
    f"Random historical seeds: **{splits.get('test_item_random_queries', 3611):,}** queries across "
    f"**{splits.get('test_item_unique_seed_skus', 1593):,}** unique SKUs | "
    f"Held-out baskets: **{splits.get('test_basket_queries', 2318):,}** test invoices | "
    f"Cold-start baseline (`{splits.get('test_cold_start_users', 235):,}` new users): `HitRate@5 = {meta.get('cold_start_test_baseline', {}).get('HitRate@5', 0)*100:.2f}%`."
)
item_top = meta.get("item_test_top", {})
basket_top = meta.get("basket_test_top", {})
st.info(
    "**Trade-off Note:** Global `Item Popularity Baseline` recommends only top bestsellers (`0.17%` coverage), "
    f"whereas `{item_top.get('Method', 'Item Asymmetric Jaccard')}` delivers query-specific relevance, "
    f"**`{item_top.get('Catalog_Coverage_Pct', 53.89):.2f}%` catalog coverage** on future searches, and "
    f"**`{basket_top.get('HitRate@5', 0.5608) * 100:.2f}%` HitRate@5** on held-out basket co-occurrence."
)

item_df = results.get("item_rec")
basket_df = results.get("basket_rec")
if item_df is not None and not item_df.empty:
    st.markdown("#### A. Future Purchase Seed-SKU Search (Random & Recent Seeds)")
    st.dataframe(item_df, width="stretch", hide_index=True)

if basket_df is not None and not basket_df.empty:
    st.markdown("#### B. Held-Out Invoice Basket Co-Occurrence (Same-Invoice Prediction)")
    st.dataframe(basket_df, width="stretch", hide_index=True)
    bsk_melted = basket_df.melt(id_vars=["Method"], value_vars=["HitRate@5", "NDCG@5"], var_name="Metric", value_name="Score")
    b1, b2 = st.columns(2)
    with b1:
        with st.container(border=True):
            st.markdown("#### Basket Co-Occurrence HitRate@5 & NDCG@5")
            bsk_chart = (
                alt.Chart(bsk_melted)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusTopLeft=5)
                .encode(
                    x=alt.X("Method:N", title=None, axis=alt.Axis(labelAngle=-18)),
                    y=alt.Y("Score:Q", title="Score"),
                    xOffset="Metric:N",
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(domain=["HitRate@5", "NDCG@5"], range=[THEME_TOKENS["primary"], THEME_TOKENS["champagne"]]),
                    ),
                    tooltip=["Method", "Metric", "Score"],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair_chart(bsk_chart), width="stretch")
    with b2:
        with st.container(border=True):
            st.markdown("#### Basket Catalog Coverage (%)")
            bsk_cov = (
                alt.Chart(basket_df)
                .mark_bar(color=THEME_TOKENS["accent"], cornerRadiusTopRight=5, cornerRadiusTopLeft=5)
                .encode(
                    x=alt.X("Method:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-18)),
                    y=alt.Y("Catalog_Coverage_Pct:Q", title="Coverage (%)"),
                    tooltip=["Method", "Catalog_Coverage_Pct"],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair_chart(bsk_cov), width="stretch")

st.markdown("---")

# 4. System Performance, Provenance & Coverage
st.markdown("### 4. System Performance, Provenance & Diagnostic Figures")
perf_bench = results.get("performance_benchmarks", {})
total_artifact_kb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / 1024.0

if perf_bench:
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Single Inference (Mean / P95)", f"{perf_bench.get('single_rfm_mean_ms', 0):.2f} / {perf_bench.get('single_rfm_p95_ms', 0):.2f} ms")
    s2.metric("1,000-Row Batch Latency", f"{perf_bench.get('batch_1000_ms', 0):.2f} ms")
    s3.metric("Item Lookup (Mean / P95)", f"{perf_bench.get('item_lookup_mean_ms', 0):.4f} / {perf_bench.get('item_lookup_p95_ms', 0):.4f} ms")
    s4.metric("Models Footprint", f"{total_artifact_kb:,.1f} KB")
    st.caption(
        f"Benchmark Conditions: {perf_bench.get('os', 'Windows')} | {perf_bench.get('cpu_count', '')} CPUs | "
        f"Warm-up={perf_bench.get('warmup_runs', 5)} | Iterations={perf_bench.get('single_rfm_iterations', 100)} | "
        f"Cache={perf_bench.get('cache_state', 'warm')} | Date={perf_bench.get('timestamp', 'N/A')}"
    )
else:
    t_start = time.perf_counter()
    _ = artifacts["pipeline"].predict(np.array([[45.0, 3.0, 850.0]]))
    inf_ms = (time.perf_counter() - t_start) * 1000.0
    st.metric("Single RFM Inference Latency", f"{inf_ms:.2f} ms")

st.caption(
    f"**Python:** {env['python_version']} | **scikit-learn:** {env['scikit_learn_version']} | "
    f"**Dataset SHA-256:** `{prov.get('dataset_sha256', 'N/A')}`"
)

cov_txt = results.get("coverage_summary")
if cov_txt:
    with st.expander("Automated Test Coverage Report (`coverage report`)"):
        st.code(cov_txt, language="text")

if FIGURES_DIR.exists():
    fig_files = sorted(FIGURES_DIR.glob("*.png"))
    if fig_files:
        for i in range(0, len(fig_files), 2):
            cols = st.columns(2)
            for col, img_path in zip(cols, fig_files[i : i + 2]):
                with col:
                    with st.container(border=True):
                        st.image(
                            str(img_path),
                            caption=img_path.stem.replace("_", " ").title(),
                            width="stretch",
                        )
