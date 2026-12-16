import streamlit as st

from utils import CONFIG, apply_custom_css, load_artifacts

st.set_page_config(
    page_title=CONFIG.get("app_title", "Shopper Spectrum | E-Commerce Intelligence"),
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()

try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(f"Unable to load model artifacts: {exc}")
    st.info(
        "Run notebooks/Shopper_Spectrum_Complete.ipynb "
        "to regenerate the required model artifacts."
    )
    st.stop()

meta = artifacts["metadata"]
env = artifacts["runtime_env"]

with st.sidebar:
    st.markdown(
        """
        <div class="ss-brand-box">
            <div class="ss-brand-mark">SS</div>
            <div>
                <div class="ss-brand-title">Shopper Spectrum</div>
                <div class="ss-brand-sub">Retail Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pg = st.navigation(
    {
        "WORKSPACE": [
            st.Page("pages/dashboard.py", title="Executive Dashboard", icon=":material/dashboard:", default=True),
            st.Page("pages/segmentation.py", title="Customer Segmentation", icon=":material/groups:"),
            st.Page("pages/recommendations.py", title="Product Recommendations", icon=":material/shopping_cart:"),
            st.Page("pages/market_basket.py", title="Market Basket Analysis", icon=":material/shopping_basket:"),
            st.Page("pages/model_performance.py", title="Model Performance", icon=":material/monitoring:"),
        ]
    }
)

with st.sidebar:
    st.markdown(
        f"""
        <div class="ss-sidebar-footer">
            <div><span class="ss-status-dot"></span>Models available &middot; Version {meta.get('version', '6.0')}</div>
            <div style="margin-top:4px; color:#D4B483;">{meta.get('selected_clustering_model', 'K-Means (k=4)')}</div>
            <div>{meta.get('selected_item_recommender', 'Item Asymmetric Jaccard')}</div>
            <div style="margin-top:4px;">Catalog: {len(artifacts['catalog_df']):,} SKUs</div>
            <div>Python {env['python_version']} &middot; sklearn {env['scikit_learn_version']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if env["trained_sklearn_version"] != env["scikit_learn_version"]:
        st.warning(
            f"Version mismatch: trained on sklearn {env['trained_sklearn_version']}, "
            f"running on {env['scikit_learn_version']}."
        )

pg.run()
