from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_STATE = 42
RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
EXTENDED_FEATURES = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts", "TenureDays"]


def validate_rfm_inputs(recency: float, frequency: float, monetary: float, bounds: dict | None = None) -> list[str]:
    """Validate RFM inputs and check BOTH minimum and maximum training bounds."""
    vals = {"Recency": recency, "Frequency": frequency, "Monetary": monetary}
    for name, v in vals.items():
        if v is None or not np.isfinite(float(v)):
            raise ValueError(f"{name} must be a finite number.")

    if float(recency) < 0:
        raise ValueError("Recency cannot be negative.")
    if float(frequency) < 1 or not float(frequency).is_integer():
        raise ValueError("Frequency must be a whole integer >= 1.")
    if float(monetary) < 0:
        raise ValueError("Monetary spend cannot be negative.")

    warnings_list = []
    if bounds:
        r_min, r_max = bounds.get("Recency_min", 0.0), bounds.get("Recency_max", float("inf"))
        f_min, f_max = bounds.get("Frequency_min", 1.0), bounds.get("Frequency_max", float("inf"))
        m_min, m_max = bounds.get("Monetary_min", 0.0), bounds.get("Monetary_max", float("inf"))

        if float(recency) < r_min:
            warnings_list.append(f"Recency ({int(recency)} d) is below training minimum ({int(r_min)} d).")
        elif float(recency) > r_max:
            warnings_list.append(f"Recency ({int(recency)} d) exceeds training maximum ({int(r_max)} d).")

        if float(frequency) < f_min:
            warnings_list.append(f"Frequency ({int(frequency)}) is below training minimum ({int(f_min)}).")
        elif float(frequency) > f_max:
            warnings_list.append(f"Frequency ({int(frequency)}) exceeds training maximum ({int(f_max)}).")

        if float(monetary) < m_min:
            warnings_list.append(f"Monetary (£{float(monetary):,.2f}) is below training minimum (£{m_min:,.2f}).")
        elif float(monetary) > m_max:
            warnings_list.append(f"Monetary (£{float(monetary):,.2f}) exceeds training maximum (£{m_max:,.2f}).")

    return warnings_list


def compute_centroid_contributions(
    features: np.ndarray,
    pipeline,
    cluster_id: int,
    cluster_to_segment: dict[str, str],
) -> dict:
    """Compute standardized z-space distances to every segment centroid and per-feature contributions."""
    prep_steps = pipeline[:-1]
    model = pipeline[-1]
    x_z = prep_steps.transform(features)[0]

    centroids = getattr(model, "cluster_centers_", None)
    if centroids is None:
        return {"distances": {}, "feature_contributions": {}}

    distances = {}
    for cid in range(len(centroids)):
        seg = cluster_to_segment.get(str(cid), f"Cluster {cid}")
        dist = float(np.linalg.norm(x_z - centroids[cid]))
        distances[seg] = round(dist, 4)

    assigned_center = centroids[cluster_id]
    feature_contrib = {
        feat: round(float(x_z[i] - assigned_center[i]), 3)
        for i, feat in enumerate(RFM_FEATURES)
    }
    return {
        "input_z": {feat: round(float(x_z[i]), 3) for i, feat in enumerate(RFM_FEATURES)},
        "distances": dict(sorted(distances.items(), key=lambda kv: kv[1])),
        "feature_z_diff_to_assigned_centroid": feature_contrib,
    }
