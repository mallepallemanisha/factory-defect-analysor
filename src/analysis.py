"""Analysis functions for detecting shifts and summarizing defect rates.

This module provides interpretable, simple analyses such as rolling averages,
group summaries, and baseline comparisons used to detect shifts and recurring
patterns in defect data.
"""

from typing import List, Tuple, Dict
import pandas as pd
import numpy as np


def overall_stats(df: pd.DataFrame) -> Dict:
    """Return overall defect/inspection statistics."""
    total_inspected = df["Inspected_Count"].sum()
    total_defects = df["Defect_Count"].sum()
    overall_rate = (total_defects / total_inspected) * 100.0 if total_inspected > 0 else np.nan
    return {
        "total_records": int(len(df)),
        "total_inspected": int(total_inspected),
        "total_defects": int(total_defects),
        "overall_defect_rate": float(overall_rate),
    }


def _rate_by_period(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Aggregate defect rate by a time period (daily 'D' or weekly 'W')."""
    if df["Timestamp"].dtype == object:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    per = df.set_index("Timestamp").groupby(pd.Grouper(freq=freq)).agg({
        "Defect_Count": "sum",
        "Inspected_Count": "sum",
    })
    per["Defect_Rate"] = (per["Defect_Count"] / per["Inspected_Count"]) * 100.0
    per = per.fillna(0)
    per["rolling_mean_3"] = per["Defect_Rate"].rolling(window=3, min_periods=1).mean()
    per["pct_change"] = per["Defect_Rate"].pct_change().fillna(0) * 100.0
    return per.reset_index()


def defect_rate_by_day(df: pd.DataFrame) -> pd.DataFrame:
    """Return daily defect rate time series with simple rolling averages."""
    return _rate_by_period(df, freq="D")


def defect_rate_by_week(df: pd.DataFrame) -> pd.DataFrame:
    return _rate_by_period(df, freq="W")


def defect_rate_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Return defect rate aggregated by `group_col` (machine, shift, defect type, etc.)."""
    grp = df.groupby(group_col).agg({
        "Defect_Count": "sum",
        "Inspected_Count": "sum",
        "Timestamp": "count",
    }).rename(columns={"Timestamp": "records"})
    grp["Defect_Rate"] = (grp["Defect_Count"] / grp["Inspected_Count"]) * 100.0
    grp = grp.sort_values("Defect_Rate", ascending=False)
    return grp.reset_index()


def defect_rate_by_machine(df: pd.DataFrame) -> pd.DataFrame:
    return defect_rate_by_group(df, "Machine_ID")


def defect_rate_by_shift(df: pd.DataFrame) -> pd.DataFrame:
    return defect_rate_by_group(df, "Shift")


def defect_rate_by_defect_type(df: pd.DataFrame) -> pd.DataFrame:
    return defect_rate_by_group(df, "Defect_Type")


def detect_unusual_increases(df: pd.DataFrame, freq: str = "D", window: int = 7, pct_threshold: float = 50.0) -> pd.DataFrame:
    """Detect periods where defect rate increased unusually compared with a rolling baseline.

    Simple approach:
    - compute defect rate series by `freq`
    - compute rolling mean baseline over `window` periods
    - flag periods where the current value exceeds baseline by `pct_threshold` percent
    """
    series = _rate_by_period(df, freq=freq).copy()
    series = series.sort_values("Timestamp")
    series["baseline"] = series["Defect_Rate"].rolling(window=window, min_periods=1).mean().shift(1)
    # back-fill then replace remaining NaNs with 0 for baseline
    series["baseline"] = series["baseline"].bfill().fillna(0)
    # Percent difference relative to baseline
    series["pct_above_baseline"] = np.where(series["baseline"] > 0,
                                             (series["Defect_Rate"] - series["baseline"]) / series["baseline"] * 100.0,
                                             np.nan)
    flagged = series[series["pct_above_baseline"] > pct_threshold].copy()
    return flagged[["Timestamp", "Defect_Count", "Inspected_Count", "Defect_Rate", "baseline", "pct_above_baseline"]]


def analyze_combinations(df: pd.DataFrame, min_records: int = 30) -> pd.DataFrame:
    """Analyze combinations (Machine+Shift, Machine+Batch, Shift+Batch, Machine+Shift+Batch).

    Returns a DataFrame ranking groups by difference from overall baseline.
    """
    overall = overall_stats(df)["overall_defect_rate"]

    combos = [
        ("Machine_ID", "Shift"),
        ("Machine_ID", "Batch_ID"),
        ("Shift", "Batch_ID"),
        ("Machine_ID", "Shift", "Batch_ID"),
    ]

    records = []
    for cols in combos:
        grouped = df.groupby(list(cols)).agg({
            "Defect_Count": "sum",
            "Inspected_Count": "sum",
            "Defect_Type": lambda x: x.mode().iat[0] if len(x.mode()) > 0 else None,
            "Timestamp": "count",
        }).rename(columns={"Timestamp": "records"})

        grouped = grouped.reset_index()
        # compute metrics
        grouped["Defect_Rate"] = (grouped["Defect_Count"] / grouped["Inspected_Count"]) * 100.0
        grouped = grouped.replace([np.inf, -np.inf], np.nan).dropna(subset=["Inspected_Count"])
        # filter by sample size
        grouped = grouped[grouped["records"] >= min_records]

        for _, r in grouped.iterrows():
            defect_rate = float(r["Defect_Rate"]) if not np.isnan(r["Defect_Rate"]) else np.nan
            diff = defect_rate - overall if not np.isnan(defect_rate) else np.nan
            rel = (diff / overall * 100.0) if overall and not np.isnan(diff) else np.nan
            sample_size = int(r["records"])

            # Evidence strength rules (simple heuristics)
            evidence_strength = "LOW"
            if sample_size >= 50 and (diff >= 0.75 or (not np.isnan(rel) and rel >= 50.0)):
                evidence_strength = "HIGH"
            elif sample_size >= 30 and (diff >= 0.4 or (not np.isnan(rel) and rel >= 25.0)):
                evidence_strength = "MEDIUM"
            else:
                evidence_strength = "LOW"

            records.append({
                "combination": " + ".join([f"{c}:{r[c]}" for c in cols]),
                "group_cols": ",".join(cols),
                "sample_size": sample_size,
                "total_defects": int(r["Defect_Count"]),
                "avg_defect_count": float(r["Defect_Count"]) / float(r["records"]),
                "defect_rate": defect_rate,
                "baseline": float(overall),
                "diff_from_baseline": float(diff),
                "relative_change_pct": float(rel) if not np.isnan(rel) else np.nan,
                "dominant_defect_type": r["Defect_Type"],
                "evidence_strength": evidence_strength,
            })

    out = pd.DataFrame.from_records(records)
    if out.empty:
        return out
    out = out.sort_values(by=["diff_from_baseline", "defect_rate"], ascending=False).reset_index(drop=True)
    return out


def analyze_process_variable(df: pd.DataFrame, column: str, bins: List[float] = None) -> pd.DataFrame:
    """Analyze a numeric process variable (Temperature or Pressure) by ranges.

    If `bins` is None, create sensible bins using quantiles.
    """
    if column not in df.columns:
        raise ValueError(f"Column {column} not in DataFrame")

    ser = df[column].dropna()
    if bins is None:
        # create bins at quartiles plus extremes
        q = ser.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).unique().tolist()
        # ensure monotonic increasing
        bins = sorted(list(set(q)))
        if len(bins) < 4:
            # fallback to small fixed bins
            bins = np.linspace(ser.min(), ser.max(), 5).tolist()

    labels = [f"{round(bins[i],1)}-{round(bins[i+1],1)}" for i in range(len(bins)-1)]
    df["_var_bin"] = pd.cut(df[column], bins=bins, labels=labels, include_lowest=True)

    agg = df.groupby("_var_bin").agg({
        "Defect_Count": "sum",
        "Inspected_Count": "sum",
        "_var_bin": "count",
    }).rename(columns={"_var_bin": "records"})
    agg["Defect_Rate"] = (agg["Defect_Count"] / agg["Inspected_Count"]) * 100.0
    overall = overall_stats(df)["overall_defect_rate"]
    agg["baseline"] = overall
    agg["diff_from_baseline"] = agg["Defect_Rate"] - overall
    agg = agg.reset_index()
    # remove helper column
    df.drop(columns=["_var_bin"], inplace=True, errors="ignore")
    return agg.sort_values("diff_from_baseline", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    # small smoke test
    import os
    from .data_cleaning import clean_data
    p = os.path.join(os.path.dirname(__file__), "..", "data", "manufacturing_defects.csv")
    p = os.path.abspath(p)
    df, s = clean_data(p)
    print("Overall:", overall_stats(df))
    print("Top machines:\n", defect_rate_by_machine(df).head().to_string(index=False))
