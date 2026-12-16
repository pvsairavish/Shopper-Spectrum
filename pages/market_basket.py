import altair as alt
import streamlit as st

from utils import THEME_TOKENS, apply_custom_css, load_results_tables, render_page_header, style_altair_chart

apply_custom_css()

results = load_results_tables()
mb_df = results.get("market_basket")

render_page_header(
    "Market Basket Analysis",
    "Market basket analysis",
    "Pairwise invoice association rules mined from 18,402 cleaned baskets, quantifying cross-sell strength via Support, Confidence, and Lift.",
)

if mb_df is None or mb_df.empty:
    st.warning("`results/market_basket_rules.csv` not found. Run `notebooks/Shopper_Spectrum_Complete.ipynb` first.")
else:
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            min_lift = st.slider("Minimum Lift", min_value=1.5, max_value=float(mb_df["Lift"].max()), value=5.0, step=0.5)
        with c2:
            min_conf = st.slider("Minimum Confidence", min_value=0.25, max_value=0.90, value=0.40, step=0.05)
        with c3:
            search_txt = st.text_input("Filter by Product Name / Code", value="").strip().upper()

    filtered = mb_df[(mb_df["Lift"] >= min_lift) & (mb_df["Confidence"] >= min_conf)].copy()
    if search_txt:
        filtered = filtered[
            filtered["Antecedent"].str.contains(search_txt, na=False)
            | filtered["Consequent"].str.contains(search_txt, na=False)
            | filtered["Antecedent_Code"].astype(str).str.contains(search_txt, na=False)
            | filtered["Consequent_Code"].astype(str).str.contains(search_txt, na=False)
        ]

    k1, k2, k3 = st.columns(3)
    k1.metric("Matching Cross-Sell Rules", f"{len(filtered):,}")
    k2.metric("Peak Lift", f"{filtered['Lift'].max():.2f}x" if not filtered.empty else "0.00x")
    k3.metric("Mean Confidence", f"{filtered['Confidence'].mean() * 100:.1f}%" if not filtered.empty else "0.0%")

    if filtered.empty:
        st.markdown(
            '<div class="ss-empty-state">No association rules match the selected Lift, Confidence, or product filter. Try lowering the thresholds above.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.dataframe(filtered, width="stretch", hide_index=True)

        top_plot = filtered.head(12).copy()
        top_plot["Bundle"] = top_plot["Antecedent"].str[:22] + " → " + top_plot["Consequent"].str[:22]
        with st.container(border=True):
            st.markdown("#### Top Product Pairs by Lift")
            lift_chart = (
                alt.Chart(top_plot)
                .mark_bar(color=THEME_TOKENS["primary"], cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                .encode(
                    x=alt.X("Lift:Q", title="Lift"),
                    y=alt.Y("Bundle:N", sort="-x", title=None),
                    tooltip=["Antecedent", "Consequent", "Support", "Confidence", "Lift"],
                )
                .properties(height=340)
            )
            st.altair_chart(style_altair_chart(lift_chart), width="stretch")

        st.download_button(
            "Download Filtered Market Basket Rules (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="market_basket_rules_filtered.csv",
            mime="text/csv",
        )
