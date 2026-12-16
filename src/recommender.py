from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.data_cleaning import fit_catalog_from_transactions

# Numerical precision policy for deterministic tie resolution across evaluation & production
SIMILARITY_ROUND_DECIMALS = 6


def chronological_three_way_split(df: pd.DataFrame, train_q: float = 0.70, val_q: float = 0.85):
    """Split transactions chronologically into 70% Train / 15% Validation / 15% Test.

    Ensures zero InvoiceNo overlap at timestamp boundaries by shifting boundary invoices
    consistently into the earlier partition.
    """
    val_cutoff = df["InvoiceDate"].quantile(train_q)
    test_cutoff = df["InvoiceDate"].quantile(val_q)

    inv_min_dt = df.groupby("InvoiceNo")["InvoiceDate"].min()
    train_invs = set(inv_min_dt[inv_min_dt <= val_cutoff].index)
    val_invs = set(inv_min_dt[(inv_min_dt > val_cutoff) & (inv_min_dt <= test_cutoff)].index)
    test_invs = set(inv_min_dt[inv_min_dt > test_cutoff].index)

    train_tx = df[df["InvoiceNo"].isin(train_invs)].copy()
    val_tx = df[df["InvoiceNo"].isin(val_invs)].copy()
    test_tx = df[df["InvoiceNo"].isin(test_invs)].copy()
    return train_tx, val_tx, test_tx, val_cutoff, test_cutoff


def compute_ranking_metrics(
    top_k_dict: dict[int, list[int]],
    targets_dict: dict[int, set[int]],
    catalog_size: int,
    k: int = 5,
) -> dict[str, float]:
    """Compute Precision@K, Recall@K, NDCG@K, HitRate@K, and Catalog Coverage (%)."""
    if not targets_dict:
        return {
            f"Precision@{k}": 0.0,
            f"Recall@{k}": 0.0,
            f"NDCG@{k}": 0.0,
            f"HitRate@{k}": 0.0,
            "Catalog_Coverage_Pct": 0.0,
        }

    prec_l, rec_l, ndcg_l, hit_l = [], [], [], []
    rec_items = set()
    idcg_weights = [1.0 / math.log2(r + 2) for r in range(k)]

    for key, target_set in targets_dict.items():
        preds = top_k_dict.get(key, [])[:k]
        rec_items.update(preds)
        hits = [1.0 if it in target_set else 0.0 for it in preds]
        n_hits = sum(hits)
        prec_l.append(n_hits / float(k))
        rec_l.append(n_hits / float(len(target_set)))
        hit_l.append(1.0 if n_hits > 0 else 0.0)
        dcg = sum(h * idcg_weights[idx] for idx, h in enumerate(hits))
        idcg = sum(idcg_weights[: min(len(target_set), k)])
        ndcg_l.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"Precision@{k}": round(float(np.mean(prec_l)), 4),
        f"Recall@{k}": round(float(np.mean(rec_l)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcg_l)), 4),
        f"HitRate@{k}": round(float(np.mean(hit_l)), 4),
        "Catalog_Coverage_Pct": round(len(rec_items) / max(catalog_size, 1) * 100.0, 2),
    }


def rank_candidates_deterministic(
    scores: np.ndarray,
    exclude_indices: set[int],
    stockcodes: list[str],
    sc_to_desc: dict[str, str],
    pop_rank_map: dict[str, int],
    popular_stockcodes: list[str],
    excluded_descriptions: set[str] | None = None,
    top_k: int = 10,
    positive_source: str = "cf",
    pop_rank_arr: np.ndarray | None = None,
    sc_tie_arr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Deterministically rank candidate SKUs via stable C-level np.lexsort:
    1. Descending score (rounded to SIMILARITY_ROUND_DECIMALS = 6)
    2. Descending historical popularity (ascending pop_rank_map)
    3. Ascending StockCode
    Enforces exclusion of input SKUs, distinct StockCodes, and distinct display descriptions.
    """
    n_items = len(stockcodes)
    scores_arr = np.asarray(scores, dtype=np.float64)
    seen_sc = {stockcodes[idx] for idx in exclude_indices if 0 <= idx < n_items}
    seen_desc = set(excluded_descriptions or set())

    if pop_rank_arr is None:
        pop_rank_arr = np.array([pop_rank_map.get(sc, n_items + 1) for sc in stockcodes], dtype=np.int64)
    if sc_tie_arr is None:
        sc_tie_arr = np.array(stockcodes)

    excl_mask = np.zeros(n_items, dtype=bool)
    for idx in exclude_indices:
        if 0 <= idx < n_items:
            excl_mask[idx] = True

    pos_mask = (~excl_mask) & np.isfinite(scores_arr) & (scores_arr > 0.0)
    pos_idx = np.flatnonzero(pos_mask)

    recs: list[dict[str, Any]] = []
    if len(pos_idx) > 0:
        order = pos_idx[
            np.lexsort((sc_tie_arr[pos_idx], pop_rank_arr[pos_idx], -np.round(scores_arr[pos_idx], SIMILARITY_ROUND_DECIMALS)))
        ]
        for j in order:
            c_sc = stockcodes[j]
            c_desc = sc_to_desc[c_sc]
            if c_sc not in seen_sc and c_desc not in seen_desc:
                recs.append({
                    "stock_code": c_sc,
                    "product": c_desc,
                    "similarity": round(float(scores_arr[j]), 4),
                    "source": positive_source,
                })
                seen_sc.add(c_sc)
                seen_desc.add(c_desc)
            if len(recs) >= top_k:
                break

    if len(recs) < top_k:
        for p_sc in popular_stockcodes:
            p_desc = sc_to_desc[p_sc]
            if p_sc not in seen_sc and p_desc not in seen_desc:
                recs.append({
                    "stock_code": p_sc,
                    "product": p_desc,
                    "similarity": 0.0,
                    "source": "popularity_fallback",
                })
                seen_sc.add(p_sc)
                seen_desc.add(p_desc)
            if len(recs) >= top_k:
                break

    return recs


def compute_similarity_batch(
    item_matrix: csr_matrix | np.ndarray,
    start: int,
    end: int,
    mode: str = "cosine",
    bin_item_csr: csr_matrix | None = None,
    item_deg: np.ndarray | None = None,
    asym_alpha: float = 0.75,
) -> np.ndarray:
    """Compute exact batched similarity rows for cosine, jaccard, or asymmetric jaccard."""
    if mode == "jaccard":
        inter_b = (bin_item_csr[start:end] @ bin_item_csr.T).toarray().astype(np.float32)
        union_b = item_deg[start:end, None] + item_deg[None, :] - inter_b
        return np.divide(inter_b, union_b, out=np.zeros_like(inter_b), where=union_b > 0)
    if mode == "asym_jaccard":
        inter_b = (bin_item_csr[start:end] @ bin_item_csr.T).toarray().astype(np.float32)
        denom = (np.power(item_deg[start:end, None], asym_alpha) * np.power(item_deg[None, :], 1.0 - asym_alpha)).astype(np.float32)
        return np.divide(inter_b, denom, out=np.zeros_like(inter_b), where=denom > 0)
    return cosine_similarity(item_matrix[start:end], item_matrix, dense_output=True).astype(np.float32)


def build_item_topk_from_similarity(
    sim_rows: np.ndarray,
    start_idx: int,
    stockcodes: list[str],
    sc_to_desc: dict[str, str],
    popular_stockcodes: list[str],
    pop_rank_map: dict[str, int] | None = None,
    top_k: int = 10,
) -> dict[str, dict[str, Any]]:
    """Shared deterministic item ranking used identically by evaluation and production export."""
    n_items = len(stockcodes)
    if pop_rank_map is None:
        pop_rank_map = {sc: idx for idx, sc in enumerate(popular_stockcodes)}
    pop_rank_arr = np.array([pop_rank_map.get(sc, n_items + 1) for sc in stockcodes], dtype=np.int64)
    sc_tie_arr = np.arange(n_items, dtype=np.int64) if stockcodes == sorted(stockcodes) else np.array(stockcodes)

    out: dict[str, dict[str, Any]] = {}
    for offset in range(sim_rows.shape[0]):
        i = start_idx + offset
        sc = stockcodes[i]
        own_desc = sc_to_desc[sc]
        recs = rank_candidates_deterministic(
            scores=sim_rows[offset],
            exclude_indices={i},
            stockcodes=stockcodes,
            sc_to_desc=sc_to_desc,
            pop_rank_map=pop_rank_map,
            popular_stockcodes=popular_stockcodes,
            excluded_descriptions={own_desc},
            top_k=top_k,
            positive_source="cf",
            pop_rank_arr=pop_rank_arr,
            sc_tie_arr=sc_tie_arr,
        )
        out[sc] = {"description": own_desc, "recommendations": recs}
    return out


def compute_batched_item_topk(
    item_matrix: csr_matrix | np.ndarray,
    stockcodes: list[str],
    sc_to_desc: dict[str, str],
    popular_stockcodes: list[str],
    mode: str = "cosine",
    bin_item_csr: csr_matrix | None = None,
    asym_alpha: float = 0.75,
    top_k: int = 10,
    batch_size: int = 500,
) -> dict[str, dict[str, Any]]:
    """Compute Top-K item-to-item recommendations in memory-safe batches."""
    n_items = len(stockcodes)
    item_deg = np.asarray(bin_item_csr.sum(axis=1)).ravel().astype(np.float32) if bin_item_csr is not None else None
    pop_rank_map = {sc: idx for idx, sc in enumerate(popular_stockcodes)}
    lookup: dict[str, dict[str, Any]] = {}

    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        sim_b = compute_similarity_batch(
            item_matrix=item_matrix,
            start=start,
            end=end,
            mode=mode,
            bin_item_csr=bin_item_csr,
            item_deg=item_deg,
            asym_alpha=asym_alpha,
        )
        lookup.update(
            build_item_topk_from_similarity(
                sim_rows=sim_b,
                start_idx=start,
                stockcodes=stockcodes,
                sc_to_desc=sc_to_desc,
                popular_stockcodes=popular_stockcodes,
                pop_rank_map=pop_rank_map,
                top_k=top_k,
            )
        )
    return lookup


def score_personalized_hybrid_from_items(
    active_indices: list[int],
    svd_components: np.ndarray,
    item_tfidf_l2: csr_matrix,
    idf: np.ndarray,
    stockcodes: list[str],
    sc_to_desc: dict[str, str],
    popular_stockcodes: list[str],
    pop_rank_map: dict[str, int] | None = None,
    top_k: int = 5,
    svd_weight: float = 0.5,
    precomputed_sim_tfidf: np.ndarray | None = None,
    pop_rank_arr: np.ndarray | None = None,
    sc_tie_arr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Single shared Hybrid (SVD + TF-IDF) scoring function used by BOTH evaluation and Streamlit."""
    if not active_indices:
        return []
    if pop_rank_map is None:
        pop_rank_map = {sc: idx for idx, sc in enumerate(popular_stockcodes)}

    unique_active = sorted(set(int(i) for i in active_indices))
    n_items = len(stockcodes)

    # 1. Construct L2-normalized TF-IDF user/basket vector identically to TfidfTransformer(norm='l2')
    weights = np.asarray([idf[i] for i in unique_active], dtype=np.float32)
    norm = float(np.linalg.norm(weights))
    if norm > 0:
        weights = weights / norm

    # 2. SVD latent projection score: u_tfidf @ V^T @ V
    u_latent = weights @ svd_components[:, unique_active].T
    sc_svd = (u_latent @ svd_components).ravel()

    # 3. Weighted TF-IDF item cosine score: u_tfidf . sim_tfidf
    if precomputed_sim_tfidf is not None:
        sim_sub = precomputed_sim_tfidf[unique_active]
    else:
        sim_sub = cosine_similarity(item_tfidf_l2[unique_active], item_tfidf_l2, dense_output=True).astype(np.float32)
    sc_tf = (weights @ sim_sub).ravel()

    # Min-max normalize both branches before weighted blend
    s1 = (sc_svd - sc_svd.min()) / (sc_svd.max() - sc_svd.min() + 1e-9)
    s2 = (sc_tf - sc_tf.min()) / (sc_tf.max() - sc_tf.min() + 1e-9)
    blended = (svd_weight * s1 + (1.0 - svd_weight) * s2).astype(np.float32)

    excluded_descs = {sc_to_desc[stockcodes[i]] for i in unique_active if 0 <= i < n_items}
    return rank_candidates_deterministic(
        scores=blended,
        exclude_indices=set(unique_active),
        stockcodes=stockcodes,
        sc_to_desc=sc_to_desc,
        pop_rank_map=pop_rank_map,
        popular_stockcodes=popular_stockcodes,
        excluded_descriptions=excluded_descs,
        top_k=top_k,
        positive_source="hybrid_personalized",
        pop_rank_arr=pop_rank_arr,
        sc_tie_arr=sc_tie_arr,
    )


def build_split_artifacts(hist_df: pd.DataFrame, future_df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """Construct split matrices and targets using historical-only catalog metadata (zero leakage)."""
    rng = np.random.default_rng(seed)

    # Fit canonical StockCode->Description strictly from hist_df (Audit Item 01)
    hist_sc_to_desc, hist_catalog_df = fit_catalog_from_transactions(hist_df)
    hist_popular_scs = hist_catalog_df["StockCode"].tolist()

    cp = hist_df.groupby(["CustomerID", "StockCode"], as_index=False)["Quantity"].sum()
    custs = sorted(cp["CustomerID"].unique())
    scs = sorted(cp["StockCode"].unique())
    c_map = {c: i for i, c in enumerate(custs)}
    s_map = {s: i for i, s in enumerate(scs)}

    qty_csr = csr_matrix(
        (cp["Quantity"].astype(np.float32).values, (cp["CustomerID"].map(c_map).values, cp["StockCode"].map(s_map).values)),
        shape=(len(custs), len(scs)),
    )
    bin_csr = qty_csr.copy()
    bin_csr.data = np.ones_like(bin_csr.data, dtype=np.float32)

    hist_items_by_c = cp.groupby("CustomerID")["StockCode"].apply(set).to_dict()
    last_sc_by_c = hist_df.sort_values(["InvoiceDate", "InvoiceNo"]).groupby("CustomerID")["StockCode"].last().to_dict()
    fut_valid = future_df[future_df["StockCode"].isin(s_map)]
    fut_items_by_c = fut_valid.groupby("CustomerID")["StockCode"].apply(set).to_dict()

    warm_targets: dict[int, set[int]] = {}
    cold_targets: dict[int, set[int]] = {}
    for cid, f_scs in fut_items_by_c.items():
        if cid in c_map:
            novel = {s_map[s] for s in f_scs if s not in hist_items_by_c.get(cid, set())}
            if novel:
                warm_targets[c_map[cid]] = novel
        else:
            cold_targets[cid] = {s_map[s] for s in f_scs}

    random_seed_queries, recent_seed_queries, basket_eval_queries = [], [], []
    for u_idx, tset in warm_targets.items():
        cid = custs[u_idx]
        h_items = bin_csr[u_idx].indices
        sampled = rng.choice(h_items, size=min(3, len(h_items)), replace=False)
        for sd in sampled:
            random_seed_queries.append((int(u_idx), int(sd), tset))
        recent_sc = last_sc_by_c.get(cid)
        if recent_sc in s_map:
            recent_seed_queries.append((int(u_idx), s_map[recent_sc], tset))

    for _, grp in fut_valid.groupby("InvoiceNo"):
        inv_items = sorted({s_map[s] for s in grp["StockCode"]})
        if len(inv_items) >= 2:
            seed_item = int(rng.choice(inv_items))
            basket_eval_queries.append((seed_item, {x for x in inv_items if x != seed_item}))

    return {
        "custs": custs,
        "scs": scs,
        "c_map": c_map,
        "s_map": s_map,
        "sc_to_desc": hist_sc_to_desc,
        "popular_scs": hist_popular_scs,
        "pop_rank_map": {sc: idx for idx, sc in enumerate(hist_popular_scs)},
        "qty_csr": qty_csr,
        "bin_csr": bin_csr,
        "warm_targets": warm_targets,
        "cold_targets": cold_targets,
        "random_seed_queries": random_seed_queries,
        "recent_seed_queries": recent_seed_queries,
        "basket_queries": basket_eval_queries,
    }
