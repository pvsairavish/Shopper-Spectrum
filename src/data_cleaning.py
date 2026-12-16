from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

REQUIRED_RAW_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
}

SERVICE_CODES = {"POST", "M", "C2", "DOT", "BANK CHARGES", "PADS", "CRUK", "D"}


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Ensure raw DataFrame contains all required Online Retail columns."""
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")


def fit_catalog_from_transactions(tx_df: pd.DataFrame) -> tuple[dict[str, str], pd.DataFrame]:
    """Fit canonical StockCode->Description mapping and catalog strictly on tx_df.

    Ties in description frequency are broken deterministically by ascending description.
    """
    desc_col = "RawDescription" if "RawDescription" in tx_df.columns else "Description"

    def _pick_canonical(series: pd.Series) -> str:
        vc = series.value_counts()
        max_cnt = vc.iloc[0]
        tied = sorted(vc[vc == max_cnt].index.tolist())
        return tied[0]

    canonical_map = tx_df.groupby("StockCode")[desc_col].agg(_pick_canonical).to_dict()
    work = tx_df.copy()
    work["Description"] = work["StockCode"].map(canonical_map)
    if "TotalPrice" not in work.columns:
        work["TotalPrice"] = work["Quantity"] * work["UnitPrice"]

    catalog_df = (
        work.groupby(["StockCode", "Description"], as_index=False)
        .agg(
            AvgUnitPrice=("UnitPrice", "mean"),
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("TotalPrice", "sum"),
            UniqueBuyers=("CustomerID", "nunique"),
            OrderCount=("InvoiceNo", "nunique"),
        )
        .sort_values(["OrderCount", "StockCode"], ascending=[False, True])
        .reset_index(drop=True)
    )
    catalog_df["AvgUnitPrice"] = catalog_df["AvgUnitPrice"].round(2)
    catalog_df["TotalRevenue"] = catalog_df["TotalRevenue"].round(2)
    return canonical_map, catalog_df


def load_and_clean_transactions(data_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load, audit, and clean transactions while preserving RawDescription (zero split leakage)."""
    try:
        raw_df = pd.read_csv(data_path, encoding="ISO-8859-1")
    except UnicodeDecodeError:
        raw_df = pd.read_csv(data_path, encoding="utf-8")

    validate_raw_schema(raw_df)
    funnel = [("Raw Dataset", len(raw_df))]

    df = raw_df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    invalid_dates = int(df["InvoiceDate"].isna().sum())
    df = df.dropna(subset=["InvoiceDate"])

    raw_missing_cust = int(raw_df["CustomerID"].isna().sum())
    raw_cancelled = int(raw_df["InvoiceNo"].astype(str).str.upper().str.startswith("C").sum())
    raw_dupes = int(raw_df.duplicated().sum())

    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    funnel.append(("Remove Missing CustomerID", len(df)))

    df = df[~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")].copy()
    funnel.append(("Exclude Cancelled Invoices", len(df)))

    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    funnel.append(("Positive Quantity & Price", len(df)))

    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["RawDescription"] = df["Description"].astype(str).str.strip().str.upper()
    df["Description"] = df["RawDescription"]
    df = df[df["RawDescription"].notna() & (df["RawDescription"] != "") & (df["RawDescription"] != "NAN")].copy()

    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dupes_actually_removed = before_dedup - len(df)
    funnel.append(("Remove Exact Duplicates", len(df)))

    service_mask = df["StockCode"].isin(SERVICE_CODES)
    service_rows_removed = int(service_mask.sum())
    df = df[~service_mask].copy().reset_index(drop=True)
    funnel.append(("Exclude Service Codes", len(df)))

    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["DateOnly"] = df["InvoiceDate"].dt.floor("D")
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["IsUK"] = np.where(df["Country"] == "United Kingdom", "United Kingdom", "International")

    funnel_df = pd.DataFrame(funnel, columns=["Stage", "Row_Count"])
    funnel_df["Retained_Pct"] = (funnel_df["Row_Count"] / funnel_df["Row_Count"].iloc[0] * 100).round(2)

    audit_stats = {
        "dataset_sha256": compute_file_sha256(data_path),
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(df)),
        "invalid_dates": invalid_dates,
        "raw_missing_customer_id": raw_missing_cust,
        "raw_cancelled_records": raw_cancelled,
        "raw_duplicate_rows": raw_dupes,
        "duplicates_actually_removed": int(dupes_actually_removed),
        "service_rows_removed": service_rows_removed,
        "unique_customers": int(df["CustomerID"].nunique()),
        "unique_invoices": int(df["InvoiceNo"].nunique()),
        "unique_stockcodes": int(df["StockCode"].nunique()),
        "total_merchandise_sales": float(round(df["TotalPrice"].sum(), 2)),
    }
    return raw_df, df, {"funnel_df": funnel_df, "audit": audit_stats}


def compute_rfm_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Compute canonical RFM and behavioral features using a single snapshot date."""
    snapshot_date = df["InvoiceDate"].max() + timedelta(days=1)
    rfm_df = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            FirstPurchase=("InvoiceDate", "min"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
            TotalQuantity=("Quantity", "sum"),
            UniqueProducts=("StockCode", "nunique"),
        )
    )
    rfm_df["Recency"] = (snapshot_date - rfm_df["LastPurchase"]).dt.days
    rfm_df["TenureDays"] = (rfm_df["LastPurchase"] - rfm_df["FirstPurchase"]).dt.days
    rfm_df["AvgOrderValue"] = rfm_df["Monetary"] / rfm_df["Frequency"]
    return rfm_df, snapshot_date
