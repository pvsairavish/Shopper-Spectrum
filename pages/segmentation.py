import altair as alt
import pandas as pd
import streamlit as st

from utils import (
    CONFIG,
    SEGMENT_STYLE,
    THEME_TOKENS,
    apply_custom_css,
    escape_html,
    get_segment_style,
    load_artifacts,
    predict_batch_segments,
    predict_customer_segment,
    render_page_header,
    style_altair_chart,
)

apply_custom_css()

artifacts = load_artifacts()
defaults = CONFIG.get("default_rfm_inputs", {"recency": 45, "frequency": 3, "monetary": 850.0})
bounds = artifacts["cluster_map"].get("training_bounds", {})

render_page_header(
    "Customer Segmentation",
    "Customer segmentation",
    "Predicts a customer's behavioral RFM tier using best_clustering_pipeline.pkl (Log1p + StandardScaler → K-Means k=4).",
)

tab_single, tab_batch = st.tabs(["Single Customer Prediction", "Batch CSV Segmentation"])

with tab_single:
    with st.form("rfm_segmentation_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            recency = st.number_input(
                "Recency (days since last purchase)",
                min_value=0,
                max_value=3650,
                value=int(defaults.get("recency", 45)),
                step=1,
                help=f"Training range: {int(bounds.get('Recency_min', 1))}–{int(bounds.get('Recency_max', 374))} days",
            )
        with f2:
            frequency = st.number_input(
                "Frequency (number of purchases)",
                min_value=1,
                max_value=5000,
                value=int(defaults.get("frequency", 3)),
                step=1,
                help=f"Training range: {int(bounds.get('Frequency_min', 1))}–{int(bounds.get('Frequency_max', 206))} orders",
            )
        with f3:
            monetary = st.number_input(
                "Monetary (total spend £)",
                min_value=0.0,
                max_value=10000000.0,
                value=float(defaults.get("monetary", 850.0)),
                step=50.0,
                format="%.2f",
                help=f"Training range: £{bounds.get('Monetary_min', 3.75):,.2f}–£{bounds.get('Monetary_max', 279138.02):,.2f}",
            )
        submitted = st.form_submit_button("Predict Segment", type="primary")

    if submitted:
        try:
            res = predict_customer_segment(recency, frequency, monetary, artifacts)
        except ValueError as err:
            st.error(f"Invalid RFM input: {err}")
        else:
            for warn in res["ood_warnings"]:
                st.warning(f"Out-of-distribution input: {warn} Prediction extrapolates outside training bounds.")

            seg_name = res["segment"]
            seg_style = get_segment_style(seg_name)
            seg_esc = escape_html(seg_name)
            desc_esc = escape_html(res["description"])
            seg_svg_paths = {
                "diamond": '<path d="M6 3h12l4 6-10 12L2 9l4-6zm1.5 2L5 9h14l-2.5-4h-9zM12 18.2 17.5 11h-11L12 18.2z"/>',
                "groups": '<path d="M16 11c1.66 0 2.99-1.34 2.99-3S17.66 5 16 5s-3 1.34-3 3 1.34 3 3 3zm-8 0c1.66 0 2.99-1.34 2.99-3S9.66 5 8 5 5 6.34 5 8s1.34 3 3 3zm0 2c-2.33 0-7 1.17-7 3.5V19h14v-2.5c0-2.33-4.67-3.5-7-3.5zm8 0c-.29 0-.62.02-.97.05 1.16.84 1.97 1.97 1.97 3.45V19h6v-2.5c0-2.33-4.67-3.5-7-3.5z"/>',
                "schedule": '<path d="M11.99 2C6.47 2 2 6.48 2 12s4.47 10 9.99 10C17.52 22 22 17.52 22 12S17.52 2 11.99 2zM12 20c-4.42 0-8-3.58-8-8s3.58-8 8-8 8 3.58 8 8-3.58 8-8 8zm.5-13H11v6l5.25 3.15.75-1.23-4.5-2.67z"/>',
                "warning": '<path d="M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z"/>',
            }
            icon_svg = (
                f'<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
                f'{seg_svg_paths.get(seg_style.get("icon", "groups"), seg_svg_paths["groups"])}</svg>'
            )
            st.markdown(
                f"""
                <div class="segment-box" style="border-left: 4px solid {seg_style['fg']};">
                    <div class="cluster-pill" style="background:{seg_style['bg']}; color:{seg_style['fg']}; border:1px solid {seg_style['border']};">
                        {icon_svg}<span>Cluster {res['cluster_id']} &middot; {seg_esc}</span>
                    </div>
                    <h3 style="margin: 0.25rem 0 0.45rem 0; color: #142D26;">
                        This customer belongs to: <span style="color:{seg_style['fg']};">{seg_esc} Shopper</span>
                    </h3>
                    <p style="margin:0; color:#5C6F68;">{desc_esc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if seg_name == "At-Risk":
                st.info(
                    "Note: **At-Risk** is an inactivity-based RFM segment (longest time since purchase and low order frequency), "
                    "not a supervised churn probability prediction."
                )

            profile = res["profile"]
            expl = res["explanation"]
            if profile:
                st.markdown("#### Segment Benchmark & Standardized Centroid Explanation")
                z_diff = expl.get("feature_z_diff_to_assigned_centroid", {})
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Customers in Tier", f"{profile.get('Customer_Count', 0):,}")
                m2.metric("Avg Recency", f"{profile.get('Recency_Mean', 0):.1f} d", delta=f"z-diff {z_diff.get('Recency', 0):+.2f}")
                m3.metric("Avg Frequency", f"{profile.get('Frequency_Mean', 0):.2f}", delta=f"z-diff {z_diff.get('Frequency', 0):+.2f}")
                m4.metric("Avg Monetary", f"£{profile.get('Monetary_Mean', 0):,.2f}", delta=f"z-diff {z_diff.get('Monetary', 0):+.2f}")

                distances = expl.get("distances", {})
                if distances:
                    dist_df = pd.DataFrame(
                        [{"Segment": k, "Standardized Euclidean Distance": v} for k, v in distances.items()]
                    )
                    seg_domain = list(dist_df["Segment"])
                    seg_colors = [SEGMENT_STYLE.get(s, {"fg": THEME_TOKENS["primary"]})["fg"] for s in seg_domain]
                    with st.container(border=True):
                        st.caption("Standardized z-space distances from this customer to every segment centroid (nearest wins):")
                        dist_chart = (
                            alt.Chart(dist_df)
                            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                            .encode(
                                x=alt.X("Standardized Euclidean Distance:Q", title="Distance to Centroid (Lower = Closer)"),
                                y=alt.Y("Segment:N", sort="x", title=None),
                                color=alt.Color("Segment:N", scale=alt.Scale(domain=seg_domain, range=seg_colors), legend=None),
                                tooltip=["Segment", "Standardized Euclidean Distance"],
                            )
                            .properties(height=180)
                        )
                        st.altair_chart(style_altair_chart(dist_chart), width="stretch")
                        st.dataframe(dist_df, width="stretch", hide_index=True)

with tab_batch:
    st.write("Upload a CSV with columns `Recency`, `Frequency`, `Monetary` (and optional `CustomerID`) to segment customers in bulk.")
    sample_batch = pd.DataFrame([
        {"CustomerID": 10001, "Recency": 10, "Frequency": 15, "Monetary": 6500.0},
        {"CustomerID": 10002, "Recency": 65, "Frequency": 4, "Monetary": 1500.0},
        {"CustomerID": 10003, "Recency": 220, "Frequency": 1, "Monetary": 180.0},
    ])
    st.download_button(
        "Download Sample Batch CSV Template",
        data=sample_batch.to_csv(index=False).encode("utf-8"),
        file_name="rfm_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload RFM CSV", type=["csv"])
    if uploaded is not None:
        try:
            in_df = pd.read_csv(uploaded)
            out_df = predict_batch_segments(in_df, artifacts)
            st.success(f"Segmented {len(out_df):,} customers successfully.")
            st.dataframe(out_df.head(50), width="stretch", hide_index=True)
            st.download_button(
                "Download Segmented Customers CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="segmented_customers_output.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as exc:
            st.error(f"Batch segmentation failed: {exc}")
