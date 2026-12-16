import altair as alt
import pandas as pd
import streamlit as st

from utils import (
    SEGMENT_STYLE,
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
audit = meta.get("dataset_audit", {})
profiles_df = artifacts["profiles_df"]
catalog_df = artifacts["catalog_df"]
segments_df = results.get("segments")
seg_insights_df = results.get("segment_insights")
cohort_df = results.get("cohort_retention")

render_page_header(
    "Overview",
    "Business overview",
    "Retail performance, customer segmentation share, and cohort retention insights.",
)

total_sales = float(audit.get("total_merchandise_sales", 8737227.64))
total_orders = int(audit.get("unique_invoices", 18402))
total_customers = int(audit.get("unique_customers", 4334))
aov = total_sales / max(total_orders, 1)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Revenue", f"£{total_sales / 1e6:.2f}M")
col2.metric("Customers", f"{total_customers:,}")
col3.metric("Total Orders", f"{total_orders:,}")
col4.metric("Avg Order Value", f"£{aov:,.2f}")
col5.metric("Product SKUs", f"{audit.get('unique_stockcodes', len(catalog_df)):,}")

st.markdown("### Customer Segment Revenue Contribution & Behavioral Insights")
if segments_df is not None and not segments_df.empty:
    seg_summary = (
        segments_df.groupby("Segment", as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            Total_Revenue=("Monetary", "sum"),
            Avg_Recency_Days=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Spend=("Monetary", "mean"),
            Avg_Unique_SKUs=("UniqueProducts", "mean"),
            Avg_Tenure_Days=("TenureDays", "mean"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    seg_summary["Revenue_Share_Pct"] = (seg_summary["Total_Revenue"] / seg_summary["Total_Revenue"].sum() * 100).round(2)
    seg_summary["Customer_Share_Pct"] = (seg_summary["Customers"] / seg_summary["Customers"].sum() * 100).round(2)
    seg_summary[["Total_Revenue", "Avg_Recency_Days", "Avg_Frequency", "Avg_Spend", "Avg_Unique_SKUs", "Avg_Tenure_Days"]] = seg_summary[
        ["Total_Revenue", "Avg_Recency_Days", "Avg_Frequency", "Avg_Spend", "Avg_Unique_SKUs", "Avg_Tenure_Days"]
    ].round(2)
elif seg_insights_df is not None and not seg_insights_df.empty:
    seg_summary = seg_insights_df.copy()
else:
    seg_summary = None

if seg_summary is not None and not seg_summary.empty:
    seg_domain = [s for s in ["High-Value", "Regular", "Occasional", "At-Risk"] if s in seg_summary["Segment"].values]
    for s in seg_summary["Segment"].tolist():
        if s not in seg_domain:
            seg_domain.append(s)
    seg_range = [SEGMENT_STYLE.get(s, {"fg": THEME_TOKENS["primary"]})["fg"] for s in seg_domain]
    seg_total = int(seg_summary["Customers"].sum())

    c1, c2 = st.columns([1.35, 1.0])
    with c1:
        with st.container(border=True):
            st.markdown("#### Revenue Share (%) by Segment")
            rev_chart = (
                alt.Chart(seg_summary)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Revenue_Share_Pct:Q", title="Revenue Share (%)"),
                    y=alt.Y("Segment:N", sort="-x", title=None),
                    color=alt.Color("Segment:N", scale=alt.Scale(domain=seg_domain, range=seg_range), legend=None),
                    tooltip=["Segment", "Customers", "Total_Revenue", "Revenue_Share_Pct", "Customer_Share_Pct"],
                )
                .properties(height=250)
            )
            st.altair_chart(style_altair_chart(rev_chart), width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown("#### Customer Segments")
            arc_chart = (
                alt.Chart(seg_summary)
                .mark_arc(innerRadius=58, outerRadius=95, padAngle=0.02)
                .encode(
                    theta=alt.Theta("Customers:Q"),
                    color=alt.Color("Segment:N", scale=alt.Scale(domain=seg_domain, range=seg_range), legend=alt.Legend(orient="right")),
                    tooltip=["Segment", "Customers", "Customer_Share_Pct"],
                )
            )
            center_df = pd.DataFrame([{"total": f"{seg_total:,}", "label": "Customers"}])
            center_val = (
                alt.Chart(center_df)
                .mark_text(fontSize=20, fontWeight=700, dy=-5, color=THEME_TOKENS["text_primary"])
                .encode(text="total:N")
            )
            center_sub = (
                alt.Chart(center_df)
                .mark_text(fontSize=10, fontWeight=500, dy=13, color=THEME_TOKENS["text_muted"])
                .encode(text="label:N")
            )
            donut_layered = alt.layer(arc_chart, center_val, center_sub).properties(height=250)
            st.altair_chart(style_altair_chart(donut_layered), width="stretch")

    st.dataframe(seg_summary, width="stretch", hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Segment Insights Report (CSV)",
            data=seg_summary.to_csv(index=False).encode("utf-8"),
            file_name="shopper_spectrum_segment_insights.csv",
            mime="text/csv",
        )
    if segments_df is not None and not segments_df.empty:
        with dl2:
            st.download_button(
                "Download All Customer RFM Segments (CSV)",
                data=segments_df.to_csv(index=False).encode("utf-8"),
                file_name="shopper_spectrum_customer_segments.csv",
                mime="text/csv",
            )
elif not profiles_df.empty:
    st.dataframe(profiles_df, width="stretch", hide_index=True)

st.markdown("### Retail Intelligence Modules")
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        '<div class="ss-module-card"><div class="ss-module-num">01 &middot; SEGMENTATION</div>'
        '<div class="ss-module-title">Customer Insights</div>'
        '<div class="ss-module-desc">Real-time RFM scoring and standardized centroid explanations</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        '<div class="ss-module-card"><div class="ss-module-num">02 &middot; RECOMMENDATIONS</div>'
        '<div class="ss-module-title">Product Discovery</div>'
        '<div class="ss-module-desc">Asymmetric Jaccard, Cosine TF-IDF &amp; Hybrid SVD ranking</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        '<div class="ss-module-card"><div class="ss-module-num">03 &middot; ASSOCIATIONS</div>'
        '<div class="ss-module-title">Market Basket</div>'
        '<div class="ss-module-desc">Invoice-level cross-sell Support, Confidence &amp; Lift rules</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("### Customer Cohort Retention (%)")
if cohort_df is not None and not cohort_df.empty:
    month_cols = [c for c in cohort_df.columns if str(c).isdigit() and int(c) > 0]
    if month_cols:
        heat_src = cohort_df[month_cols].copy()
        heat_src.index.name = "CohortMonth"
        heat_long = heat_src.reset_index().melt(id_vars=["CohortMonth"], var_name="Month", value_name="Retention_Pct")
        heat_long["Month_Num"] = heat_long["Month"].astype(int)
        heat_active = heat_long[heat_long["Retention_Pct"] > 0].copy()

        avg_ret_df = cohort_df[month_cols].mean(axis=0).round(2).reset_index()
        avg_ret_df.columns = ["Month", "Retention_Pct"]
        avg_ret_df["Month_Num"] = avg_ret_df["Month"].astype(int)

        ch1, ch2 = st.columns([1.25, 1.0])
        with ch1:
            with st.container(border=True):
                st.markdown("#### Cohort Retention Sequential Heatmap")
                base_hm = alt.Chart(heat_active).encode(
                    x=alt.X("Month_Num:O", title="Months Since First Purchase"),
                    y=alt.Y("CohortMonth:O", title="Acquisition Cohort"),
                )
                rects = base_hm.mark_rect(cornerRadius=3).encode(
                    color=alt.Color(
                        "Retention_Pct:Q",
                        title="Retention (%)",
                        scale=alt.Scale(range=[THEME_TOKENS["soft_tint"], THEME_TOKENS["accent"], THEME_TOKENS["primary"], THEME_TOKENS["deep_forest"]]),
                    ),
                    tooltip=["CohortMonth", "Month_Num", "Retention_Pct"],
                )
                text_hm = base_hm.mark_text(fontSize=10, fontWeight=600).encode(
                    text=alt.Text("Retention_Pct:Q", format=".0f"),
                    color=alt.condition(
                        alt.datum.Retention_Pct >= 30,
                        alt.value("#FFFFFF"),
                        alt.value(THEME_TOKENS["text_primary"]),
                    ),
                )
                st.altair_chart(style_altair_chart(rects + text_hm).properties(height=280), width="stretch")

        with ch2:
            with st.container(border=True):
                st.markdown("#### Mean Retention Trajectory (Months 1–12)")
                area_chart = (
                    alt.Chart(avg_ret_df)
                    .mark_area(
                        line={"color": THEME_TOKENS["primary"], "strokeWidth": 2.5},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color=THEME_TOKENS["soft_tint"], offset=0),
                                alt.GradientStop(color=THEME_TOKENS["accent"], offset=1),
                            ],
                            x1=1, x2=1, y1=1, y2=0,
                        ),
                        opacity=0.65,
                    )
                    .encode(
                        x=alt.X("Month_Num:O", title="Months Since First Purchase"),
                        y=alt.Y("Retention_Pct:Q", title="Average Retention (%)"),
                        tooltip=["Month_Num", "Retention_Pct"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(style_altair_chart(area_chart), width="stretch")

    with st.expander("View Full Cohort Retention Matrix (%)"):
        st.dataframe(cohort_df, width="stretch")

st.markdown("### Top 10 Catalog Products (by Order Volume)")
st.dataframe(
    catalog_df[["StockCode", "Description", "AvgUnitPrice", "TotalQuantity", "TotalRevenue", "UniqueBuyers"]].head(10),
    width="stretch",
    hide_index=True,
)
