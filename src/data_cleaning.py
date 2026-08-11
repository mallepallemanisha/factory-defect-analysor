"""Data cleaning utilities.

Provides reusable functions to load and clean the manufacturing defects
dataset. Functions return a cleaned DataFrame and a short data-quality
summary suitable for reporting or automated checks.
"""

from typing import Tuple, Dict
import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Load CSV into a DataFrame without modifying content.

    Parameters
    - path: path to `manufacturing_defects.csv`
    """
    return pd.read_csv(path)


def data_quality_summary(df: pd.DataFrame) -> Dict:
    """Return a small data-quality summary dictionary."""
    missing = df.isna().sum().to_dict()
    dtypes = {c: str(t) for c, t in df.dtypes.items()}
    n_duplicates = int(df.duplicated().sum())
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "missing_per_column": missing,
        "dtypes": dtypes,
        "n_duplicates": n_duplicates,
    }


def clean_data(df_or_path) -> Tuple[pd.DataFrame, Dict]:
    """Load (if path) and clean the dataset.

    Cleaning steps:
    - load CSV if a path is provided
    - remove exact duplicate rows
    - coerce numeric columns
    - coerce `Timestamp` to datetime
    - standardize categorical/text columns
    - calculate `Defect_Rate` (percent) safely

    Returns (cleaned_df, summary)
    """
    if isinstance(df_or_path, str):
        df = load_data(df_or_path)
    else:
        df = df_or_path.copy()

    summary = {}
    summary["n_rows_before"] = int(len(df))

    # Missing and basic info
    summary.update(data_quality_summary(df))

    # Drop exact duplicates
    n_dup_before = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    n_dup_after = int(df.duplicated().sum())
    summary["n_duplicates_removed"] = n_dup_before - n_dup_after

    # Standardize column names (strip)
    df.columns = [c.strip() for c in df.columns]

    # Coerce numeric counts
    for col in ("Defect_Count", "Inspected_Count"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Coerce Timestamp
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    # Standardize categorical fields
    def _clean_str_col(col, func=lambda x: x.strip()):
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("")
            df[col] = df[col].apply(lambda x: func(x) if x is not None else x)

    _clean_str_col("Machine_ID", lambda s: s.strip().upper())
    _clean_str_col("Batch_ID", lambda s: s.strip().upper())
    _clean_str_col("Shift", lambda s: s.strip().title())
    _clean_str_col("Defect_Type", lambda s: s.strip().title())

    # Handle invalid / negative values
    if "Defect_Count" in df.columns:
        df.loc[df["Defect_Count"].lt(0), "Defect_Count"] = np.nan
    if "Inspected_Count" in df.columns:
        df.loc[df["Inspected_Count"].lt(0), "Inspected_Count"] = np.nan

    # Replace Inspected_Count zeros with NaN to avoid divide-by-zero; keep record for auditing
    if "Inspected_Count" in df.columns:
        df.loc[df["Inspected_Count"] == 0, "Inspected_Count"] = np.nan

    # Calculate Defect_Rate
    if all(c in df.columns for c in ("Defect_Count", "Inspected_Count")):
        df["Defect_Rate"] = (df["Defect_Count"] / df["Inspected_Count"]) * 100.0
    else:
        df["Defect_Rate"] = np.nan

    # Final housekeeping: optional fill for small issues (do not hide problems)
    # Keep invalid numeric values as NaN so callers can choose to drop or impute.

    summary["n_rows_after"] = int(len(df))
    summary["sample_invalid_timestamp"] = int(df["Timestamp"].isna().sum()) if "Timestamp" in df.columns else 0
    summary["n_missing_defect_or_inspected"] = int(df[[c for c in ("Defect_Count","Inspected_Count") if c in df.columns]].isna().any(axis=1).sum())

    return df, summary


if __name__ == "__main__":
    # quick local smoke test
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "data", "manufacturing_defects.csv")
    p = os.path.abspath(p)
    try:
        df, s = clean_data(p)
        print("Loaded and cleaned:", p)
        print(s)
        print(df.head().to_string(index=False))
    except Exception as e:
        print("Quick test failed:", e)
