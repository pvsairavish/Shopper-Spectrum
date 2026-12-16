import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_cleaning import compute_rfm_features, fit_catalog_from_transactions, load_and_clean_transactions
from src.recommender import (
    build_item_topk_from_similarity,
    build_split_artifacts,
    chronological_three_way_split,
    compute_batched_item_topk,
    compute_ranking_metrics,
    rank_candidates_deterministic,
    score_personalized_hybrid_from_items,
)
from utils import (
    get_product_recommendations,
    load_artifacts,
    load_results_tables,
    predict_batch_segments,
    predict_customer_segment,
    recommend_personalized_hybrid_basket,
    validate_loaded_artifacts,
)

FIXTURE_CSV = ROOT_DIR / "tests" / "fixtures" / "synthetic_retail.csv"


class TestShopperSpectrumV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = load_artifacts()
        cls.results = load_results_tables()

    def test_synthetic_cleaning_split_and_no_future_description_leakage(self):
        """CI dataset-independent test: runs without 48MB CSV using synthetic_retail.csv."""
        self.assertTrue(FIXTURE_CSV.exists())
        raw_df, clean_df, meta = load_and_clean_transactions(FIXTURE_CSV)
        # Raw=32; drops: 1 missing CustomerID, 1 cancelled, 1 qty=0, 1 price=0, 1 exact dupe, 1 POST service -> 26 clean rows
        self.assertEqual(len(raw_df), 32)
        self.assertEqual(meta["audit"]["clean_rows"], 26)
        self.assertIn("RawDescription", clean_df.columns)

        tr, va, te, _, _ = chronological_three_way_split(clean_df)
        self.assertTrue(set(tr["InvoiceNo"]).isdisjoint(set(va["InvoiceNo"])))
        self.assertTrue(set(va["InvoiceNo"]).isdisjoint(set(te["InvoiceNo"])))
        self.assertLessEqual(tr["InvoiceDate"].max(), va["InvoiceDate"].min())
        self.assertLessEqual(va["InvoiceDate"].max(), te["InvoiceDate"].min())

        # Audit Item 01: Future rows rename 10001 -> 'FUTURE RENAMED LAMP', historical mapping MUST stay 'ALPHA LAMP'
        split_data = build_split_artifacts(tr, va, seed=42)
        self.assertEqual(split_data["sc_to_desc"]["10001"], "ALPHA LAMP")

        # Mutate future RawDescription aggressively and confirm historical mapping is unchanged
        va_mut = va.copy()
        va_mut["RawDescription"] = "CORRUPTED FUTURE LABEL"
        split_data_mut = build_split_artifacts(tr, va_mut, seed=42)
        self.assertEqual(split_data["sc_to_desc"], split_data_mut["sc_to_desc"])

        rfm_calc, _ = compute_rfm_features(clean_df)
        self.assertEqual(len(rfm_calc), clean_df["CustomerID"].nunique())

    def test_deterministic_tie_breaking_at_cutoff_and_permuted_order(self):
        """Audit Item 04 & 08: Exact ties at rank 5 & permuted input order yield identical Top-5."""
        stockcodes = ["A", "B", "C", "D", "E", "F", "G"]
        sc_to_desc = {s: f"DESC {s}" for s in stockcodes}
        # Popularity order: G most popular, then F, E, D, C, B, A
        popular_scs = ["G", "F", "E", "D", "C", "B", "A"]
        pop_rank_map = {sc: idx for idx, sc in enumerate(popular_scs)}

        # Seed index 0 ('A'): items B..G have identical tied score 0.500000
        scores = np.array([1.0, 0.5000001, 0.5000002, 0.5000000, 0.5000003, 0.5000004, 0.5000001], dtype=np.float64)
        # All round to 0.500000 at 6 decimals -> tie broken by popularity (G, F, E, D, C)!
        recs1 = rank_candidates_deterministic(
            scores=scores, exclude_indices={0}, stockcodes=stockcodes,
            sc_to_desc=sc_to_desc, pop_rank_map=pop_rank_map,
            popular_stockcodes=popular_scs, excluded_descriptions={"DESC A"}, top_k=5,
        )
        self.assertEqual([r["stock_code"] for r in recs1], ["G", "F", "E", "D", "C"])

        # Exact equal popularity & score -> tie broken by ascending StockCode
        flat_pop_map = {sc: 0 for sc in stockcodes}
        recs_lex = rank_candidates_deterministic(
            scores=np.array([1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
            exclude_indices={0}, stockcodes=stockcodes,
            sc_to_desc=sc_to_desc, pop_rank_map=flat_pop_map,
            popular_stockcodes=popular_scs, excluded_descriptions={"DESC A"}, top_k=5,
        )
        self.assertEqual([r["stock_code"] for r in recs_lex], ["B", "C", "D", "E", "F"])

        # Permuted StockCode input order returns exact same Top-5 SKUs
        perm = [6, 4, 2, 0, 5, 3, 1]
        p_scs = [stockcodes[i] for i in perm]
        p_scores = scores[perm]
        p_excl = {p_scs.index("A")}
        recs_perm = rank_candidates_deterministic(
            scores=p_scores, exclude_indices=p_excl, stockcodes=p_scs,
            sc_to_desc=sc_to_desc, pop_rank_map=pop_rank_map,
            popular_stockcodes=popular_scs, excluded_descriptions={"DESC A"}, top_k=5,
        )
        self.assertEqual([r["stock_code"] for r in recs_perm], [r["stock_code"] for r in recs1])

    def test_shared_hybrid_scoring_equivalence_and_heatmap_consistency(self):
        """Audit Item 02, 03 & 08: App hybrid function matches core src function; heatmap matches lookup."""
        basket = ["23288", "22423"]
        app_recs = recommend_personalized_hybrid_basket(basket, self.artifacts, top_n=5)

        b = self.artifacts["hybrid_bundle"]
        active = [b["sc_to_idx"][s] for s in basket]
        sc_to_desc = {sc: row["Description"] for sc, row in self.artifacts["sc_to_row"].items()}
        src_recs = score_personalized_hybrid_from_items(
            active_indices=active,
            svd_components=b["svd_components"],
            item_tfidf_l2=b["item_tfidf_l2"],
            idf=b["idf"],
            stockcodes=b["stockcodes"],
            sc_to_desc=sc_to_desc,
            popular_stockcodes=b["popular_stockcodes"],
            pop_rank_map=b["pop_rank_map"],
            top_k=5,
            svd_weight=0.5,
        )
        self.assertEqual(app_recs, src_recs)

        # Heatmap equivalence check: every recommended SKU appearing in top15_heatmap_matrix matches lookup
        hm = self.results["top15_heatmap"]
        hm.index = hm.index.astype(str)
        hm.columns = hm.columns.astype(str)
        lookup = self.artifacts["rec_lookup"]
        checked_pairs = 0
        for row_sc in hm.index:
            for rec in lookup[row_sc]["recommendations"]:
                col_sc = rec["stock_code"]
                if col_sc in hm.columns and rec["source"] == "cf":
                    self.assertAlmostEqual(float(hm.loc[row_sc, col_sc]), float(rec["similarity"]), places=3)
                    checked_pairs += 1
        self.assertGreater(checked_pairs, 10)

    def test_required_artifacts_and_strict_validation_failures(self):
        self.assertEqual(self.artifacts["metadata"]["version"], "6.0")
        self.assertEqual(self.artifacts["cluster_map"]["version"], "6.0")
        self.assertEqual(len(self.artifacts["metadata"]["provenance"]["dataset_sha256"]), 64)

        # Verify bundle mismatch, duplicate catalog SKU, unknown lookup SKU, and version mismatch all fail
        bad_bundle = dict(self.artifacts["hybrid_bundle"])
        bad_bundle["idf"] = bad_bundle["idf"][:-1]
        with self.assertRaises(ValueError):
            validate_loaded_artifacts(
                self.artifacts["pipeline"], self.artifacts["cluster_map"],
                self.artifacts["rec_lookup"], self.artifacts["cosine_lookup"],
                bad_bundle, self.artifacts["metadata"], self.artifacts["catalog_df"], expected_version="6.0",
            )

        bad_cos = dict(self.artifacts["cosine_lookup"])
        bad_cos.pop(next(iter(bad_cos)))
        with self.assertRaises(ValueError):
            validate_loaded_artifacts(
                self.artifacts["pipeline"], self.artifacts["cluster_map"],
                self.artifacts["rec_lookup"], bad_cos,
                self.artifacts["hybrid_bundle"], self.artifacts["metadata"], self.artifacts["catalog_df"], expected_version="6.0",
            )

        with self.assertRaises(ValueError):
            validate_loaded_artifacts(
                self.artifacts["pipeline"], self.artifacts["cluster_map"],
                self.artifacts["rec_lookup"], self.artifacts["cosine_lookup"],
                self.artifacts["hybrid_bundle"], self.artifacts["metadata"], self.artifacts["catalog_df"], expected_version="99.0",
            )

    def test_missing_and_corrupted_artifact_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_artifacts.__wrapped__(tmp_dir)

            for p in (ROOT_DIR / "models").iterdir():
                if p.is_file():
                    shutil.copy2(p, tmp_dir / p.name)
            (tmp_dir / "recommendation_lookup.json").write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                load_artifacts.__wrapped__(tmp_dir)

    def test_invalid_rfm_and_min_max_ood_warnings(self):
        for r, f, m in [(-1, 2, 100.0), (10, 0, 100.0), (10, 2.5, 100.0), (10, 2, -50.0), (float("nan"), 2, 100.0), (10, 2, float("inf"))]:
            with self.assertRaises(ValueError):
                predict_customer_segment(r, f, m, self.artifacts)

        self.assertEqual(len(predict_customer_segment(500, 300, 500000.0, self.artifacts)["ood_warnings"]), 3)
        self.assertEqual(len(predict_customer_segment(0, 1, 1.0, self.artifacts)["ood_warnings"]), 2)
        in_d = predict_customer_segment(45, 3, 850.0, self.artifacts)
        self.assertEqual(in_d["ood_warnings"], [])
        self.assertEqual(len(in_d["explanation"]["distances"]), 4)

    def test_clustering_batch_consistency_and_all_sku_invariants(self):
        samples = [(5, 20, 12000.0, "High-Value"), (60, 4, 1600.0, "Regular"), (15, 2, 400.0, "Occasional"), (250, 1, 200.0, "At-Risk")]
        batch_df = pd.DataFrame([{"Recency": r, "Frequency": f, "Monetary": m} for r, f, m, _ in samples])
        batch_out = predict_batch_segments(batch_df, self.artifacts)
        for idx, (r, f, m, exp) in enumerate(samples):
            single = predict_customer_segment(r, f, m, self.artifacts)
            self.assertEqual(single["segment"], exp)
            self.assertEqual(batch_out.loc[idx, "Predicted_Cluster"], single["cluster_id"])

        for lookup_key in ["rec_lookup", "cosine_lookup"]:
            lookup = self.artifacts[lookup_key]
            self.assertEqual(len(lookup), 3659)
            for sc, entry in lookup.items():
                recs = entry["recommendations"]
                self.assertEqual(len(recs), 10)
                self.assertNotIn(sc, [r["stock_code"] for r in recs])
                self.assertNotIn(entry["description"], [r["product"] for r in recs])
                self.assertEqual(len({r["stock_code"] for r in recs}), 10)
                self.assertEqual(len({r["product"] for r in recs}), 10)
                cf_sims = [r["similarity"] for r in recs if r.get("source") == "cf"]
                self.assertEqual(cf_sims, sorted(cf_sims, reverse=True))

    def test_recommendation_modes_variants_and_splits(self):
        splits = self.artifacts["metadata"]["splits"]
        self.assertLess(splits["val_cutoff_70pct"], splits["test_cutoff_85pct"])
        self.assertEqual(splits["train_rows_70pct"] + splits["val_rows_15pct"] + splits["test_rows_15pct"], 391150)

        m, recs, _, variants = get_product_recommendations("COLUMBIAN CANDLE ROUND", self.artifacts, top_n=5)
        self.assertIsNotNone(m)
        self.assertGreater(len(variants), 1)
        self.assertEqual(len(recs), 5)

        _, cos_recs, _, _ = get_product_recommendations("23288", self.artifacts, top_n=5, method="cosine")
        self.assertEqual(len(cos_recs), 5)

        m_miss, r_miss, s_miss, _ = get_product_recommendations("VINTAGE BEAKER", self.artifacts, top_n=5)
        self.assertIsNone(m_miss)
        self.assertEqual(r_miss, [])
        self.assertGreater(len(s_miss), 0)

        # Synthetic batched lookup + ranking metrics check
        toy_mat = csr_matrix([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype="float32")
        toy_lkp = compute_batched_item_topk(
            item_matrix=toy_mat, stockcodes=["A", "B", "C"],
            sc_to_desc={"A": "PROD A", "B": "PROD B", "C": "PROD C"},
            popular_stockcodes=["A", "B", "C"], mode="asym_jaccard",
            bin_item_csr=toy_mat, top_k=2, batch_size=2,
        )
        self.assertEqual(len(toy_lkp), 3)
        self.assertEqual(compute_ranking_metrics({0: [1, 2]}, {0: {1}}, 3, k=2)["HitRate@2"], 1.0)

    def test_app_navigation_and_all_five_pages_render(self):
        at_main = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20)
        at_main.run()
        self.assertFalse(at_main.exception, f"app.py raised: {at_main.exception}")

        for page_rel in [
            "pages/dashboard.py",
            "pages/segmentation.py",
            "pages/recommendations.py",
            "pages/market_basket.py",
            "pages/model_performance.py",
        ]:
            at = AppTest.from_file(str(ROOT_DIR / page_rel), default_timeout=20)
            at.run()
            self.assertFalse(at.exception, f"{page_rel} raised: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
