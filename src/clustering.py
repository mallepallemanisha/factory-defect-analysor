"""Clustering utilities for the Manufacturing Defect Pattern Analyzer.

Performs KMeans clustering on numeric features with scaling, selects k using
silhouette score (k=2..4), and returns cluster assignments, summaries, PCA
2D coordinates, and silhouette score when available.
"""
from typing import Tuple, List, Dict, Any
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def cluster_analysis(df: pd.DataFrame, features: List[str] = None, min_samples: int = 20) -> Dict[str, Any]:
    """Perform clustering and return structured results.

    Returns a dict with keys:
    - labels: pd.Series of cluster labels (index aligned with filtered df)
    - summary: pd.DataFrame with per-cluster aggregated stats
    - features_used: list of feature names used
    - silhouette: float or None
    - pca_coords: pd.DataFrame with columns ['pc1','pc2'] and index aligned with labels
    - message: optional message if clustering not performed
    """
    result: Dict[str, Any] = {"labels": None, "summary": None, "features_used": None, "silhouette": None, "pca_coords": None, "message": None}

    if features is None:
        features = ["Defect_Count", "Defect_Rate", "Temperature", "Pressure", "Inspected_Count"]

    # Ensure features exist
    features = [f for f in features if f in df.columns]
    result["features_used"] = features

    if len(features) == 0:
        result["message"] = "No numeric features available for clustering."
        return result

    X = df[features].copy()
    # drop rows with missing values in the chosen features
    X_clean = X.dropna()
    n_samples = len(X_clean)
    result["n_samples"] = n_samples

    if n_samples < min_samples:
        result["message"] = f"Not enough samples for reliable clustering (have {n_samples}, need >= {min_samples})."
        return result

    # Standardize
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_clean.values)

    best_k = None
    best_score = -1.0
    best_labels = None

    # try k from 2 to 4 (ensure k < n_samples)
    for k in range(2, min(5, n_samples)):
        try:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(Xs)
            # silhouette requires at least 2 clusters and less than n samples
            if len(set(labels)) > 1 and len(set(labels)) < n_samples:
                score = silhouette_score(Xs, labels)
            else:
                score = -1.0
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels
        except Exception:
            continue

    if best_k is None or best_labels is None:
        result["message"] = "Clustering could not find a stable clustering solution."
        return result

    # Final fit with best_k to extract centers
    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels_final = km_final.fit_predict(Xs)
    result["silhouette"] = float(best_score) if best_score >= 0 else None

    # PCA for 2D visualization
    try:
        pca = PCA(n_components=2, random_state=42)
        pcs = pca.fit_transform(Xs)
        pca_df = pd.DataFrame(pcs, columns=["pc1", "pc2"], index=X_clean.index)
    except Exception:
        pca_df = pd.DataFrame(index=X_clean.index)

    labels_series = pd.Series(labels_final, index=X_clean.index, name="cluster")

    # Build cluster summary
    df_clusters = df.loc[X_clean.index].copy()
    df_clusters["cluster"] = labels_series

    summaries = []
    total = len(df_clusters)
    for cid in sorted(df_clusters["cluster"].unique()):
        part = df_clusters[df_clusters["cluster"] == cid]
        n = len(part)
        pct = n / total * 100.0 if total > 0 else 0.0
        dominant_defect = part["Defect_Type"].mode().iat[0] if not part["Defect_Type"].mode().empty else None
        common_machine = part["Machine_ID"].mode().iat[0] if not part["Machine_ID"].mode().empty else None
        common_shift = part["Shift"].mode().iat[0] if not part["Shift"].mode().empty else None
        summaries.append({
            "cluster_id": int(cid),
            "n_records": int(n),
            "pct_of_total": float(pct),
            "avg_defect_count": float(part["Defect_Count"].mean()),
            "avg_defect_rate": float(part["Defect_Rate"].mean()),
            "avg_temperature": float(part["Temperature"].mean()),
            "avg_pressure": float(part["Pressure"].mean()),
            "dominant_defect_type": dominant_defect,
            "common_machine": common_machine,
            "common_shift": common_shift,
        })

    summary_df = pd.DataFrame(summaries).sort_values("cluster_id").reset_index(drop=True)

    result.update({
        "labels": labels_series,
        "summary": summary_df,
        "pca_coords": pca_df,
    })
    return result


if __name__ == "__main__":
    # quick smoke test
    import os
    from .data_cleaning import clean_data
    p = os.path.join(os.path.dirname(__file__), "..", "data", "manufacturing_defects.csv")
    p = os.path.abspath(p)
    df, s = clean_data(p)
    res = cluster_analysis(df)
    print("Clustering message:", res.get("message"))
    if res.get("summary") is not None:
        print(res["summary"].to_string(index=False))
