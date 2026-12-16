import altair as alt
import pandas as pd
import streamlit as st

from utils import (
    CONFIG,
    THEME_TOKENS,
    apply_custom_css,
    escape_html,
    get_product_recommendations,
    load_artifacts,
    recommend_personalized_hybrid_basket,
    render_page_header,
    style_altair_chart,
)

apply_custom_css()

artifacts = load_artifacts()
sc_to_row = artifacts["sc_to_row"]
catalog_df = artifacts["catalog_df"]
meta = artifacts["metadata"]

render_page_header(
    "Product Recommendations",
    "Product recommendations",
    "Item-to-item collaborative filtering and multi-item personalized hybrid recommendations.",
)

mode = st.radio(
    "Recommendation Mode",
    [
        "Item-to-Item Search (Winning Model)",
        "Item-to-Item Search (Cosine Similarity TF-IDF)",
        "Personalized Multi-Item Basket (Hybrid SVD + TF-IDF)",
    ],
    horizontal=True,
)


def render_rec_cards(recs: list[dict]):
    c_list, c_chart = st.columns([1.35, 1.0])
    with c_list:
        st.markdown("**Recommended Products:**")
        for idx, item in enumerate(recs, start=1):
            sc = str(item.get("stock_code", ""))
            prod_esc = escape_html(item.get("product", ""))
            sc_esc = escape_html(sc)
            price = sc_to_row.get(sc, {}).get("AvgUnitPrice")
            price_str = f" · Avg £{price:.2f}" if price is not None else ""
            sim_val = float(item.get("similarity", 0.0))
            src = item.get("source", "cf")
            if src == "popularity_fallback":
                badge_text = "Popular Fallback"
            elif src == "hybrid_personalized":
                badge_text = f"Hybrid score: {sim_val:.3f}"
            else:
                badge_text = f"Similarity score: {sim_val:.3f}"
            st.markdown(
                f"""
                <div class="rec-card">
                    <div>
                        <span class="rec-title">{idx}. {prod_esc}</span>
                        <span class="rec-sub">[{sc_esc}{escape_html(price_str)}]</span>
                    </div>
                    <span class="rec-badge">{escape_html(badge_text)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c_chart:
        score_rows = [
            {
                "Product": f"{i}. {str(item.get('product', ''))[:26]}",
                "Score": round(float(item.get("similarity", 0.0)), 4),
                "StockCode": str(item.get("stock_code", "")),
            }
            for i, item in enumerate(recs, start=1)
        ]
        if score_rows:
            with st.container(border=True):
                st.markdown("**Ranking Score Profile**")
                score_df = pd.DataFrame(score_rows)
                rank_chart = (
                    alt.Chart(score_df)
                    .mark_bar(color=THEME_TOKENS["primary"], cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
                    .encode(
                        x=alt.X("Score:Q", title="Relevance / Similarity Score"),
                        y=alt.Y("Product:N", sort=None, title=None),
                        tooltip=["Product", "StockCode", "Score"],
                    )
                    .properties(height=max(210, len(score_rows) * 44))
                )
                st.altair_chart(style_altair_chart(rank_chart), width="stretch")


if mode.startswith("Item-to-Item"):
    method_key = "cosine" if "Cosine Similarity" in mode else "winning"
    method_label = (
        "Item Cosine — Binary + TF-IDF"
        if method_key == "cosine"
        else meta.get("selected_item_recommender", "Item Asymmetric Jaccard")
    )
    st.caption(
        f"Mode: **{method_label}** over `CustomerID × StockCode` interactions (distinct product display names)."
    )

    if "rec_query" not in st.session_state:
        st.session_state.rec_query = CONFIG.get("default_product_query", "GREEN VINTAGE SPOT BEAKER")

    with st.form("product_rec_form"):
        product_input = st.text_input(
            "Enter Product Name or StockCode",
            value=st.session_state.rec_query,
            placeholder="e.g., GREEN VINTAGE SPOT BEAKER or 23288",
        )
        rec_submitted = st.form_submit_button("Get Recommendations", type="primary")

    st.caption(
        "Sample items: `GREEN VINTAGE SPOT BEAKER`, `REGENCY CAKESTAND 3 TIER`, "
        "`WHITE HANGING HEART T-LIGHT HOLDER`, `21815` (or try ambiguous description `COLUMBIAN CANDLE ROUND`)"
    )

    if rec_submitted or product_input:
        st.session_state.rec_query = product_input
        matched, recs, suggestions, variants = get_product_recommendations(
            product_input,
            artifacts,
            top_n=int(CONFIG.get("top_k_recommendations", 5)),
            method=method_key,
        )

        if len(variants) > 1:
            variant_labels = {
                sc: f"{sc} — {sc_to_row[sc]['Description']} (Avg £{sc_to_row[sc]['AvgUnitPrice']:.2f}, {sc_to_row[sc]['OrderCount']} orders)"
                for sc in variants
                if sc in sc_to_row
            }
            chosen_sc = st.selectbox(
                f"Multiple StockCode variants match `{product_input.strip().upper()}` — select variant:",
                options=variants,
                format_func=lambda s: variant_labels.get(s, s),
            )
            matched, recs, _, _ = get_product_recommendations(
                product_input,
                artifacts,
                top_n=int(CONFIG.get("top_k_recommendations", 5)),
                method=method_key,
                preferred_stock_code=chosen_sc,
            )

        if matched and recs:
            st.caption(f"Matched Catalog Item: **{matched['description']}** (`StockCode: {matched['stock_code']}`)")
            render_rec_cards(recs)
        elif str(product_input).strip():
            st.warning(f"No exact match found for `{product_input.strip().upper()}`.")
            if suggestions:
                st.markdown("**Did you mean one of these products?**")
                for sug in suggestions:
                    if st.button(sug, key=f"sug_{sug}"):
                        st.session_state.rec_query = sug
                        st.rerun()
        else:
            st.info("Please enter a product name or StockCode above to get recommendations.")
else:
    st.caption(
        f"Optional Personalized Hybrid Module (**{meta.get('selected_personalized_recommender', 'Hybrid SVD + TF-IDF')}**): "
        "uses the exact same scoring function evaluated offline. Full user-history ranking achieves `29.55%` HitRate@5, "
        "whereas 2-item manual basket selection achieves `8.94%` HitRate@5 with `40.67%` catalog coverage."
    )
    top_options = catalog_df.head(200)["StockCode"].tolist()
    option_labels = {sc: f"{sc_to_row[sc]['Description']} [{sc}]" for sc in top_options}
    default_picks = [s for s in ["23288", "22423"] if s in option_labels]
    selected_scs = st.multiselect(
        "Select Customer Basket Items (from Top 200 Popular SKUs)",
        options=top_options,
        default=default_picks,
        format_func=lambda s: option_labels.get(s, s),
    )
    if selected_scs:
        hyb_recs = recommend_personalized_hybrid_basket(
            selected_scs, artifacts, top_n=int(CONFIG.get("top_k_recommendations", 5))
        )
        render_rec_cards(hyb_recs)
    else:
        st.markdown(
            '<div class="ss-empty-state">Select at least one product above to generate personalized hybrid recommendations.</div>',
            unsafe_allow_html=True,
        )
