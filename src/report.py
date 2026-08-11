"""Reporting helpers to format findings and export CSVs (placeholder)."""

import pandas as pd


def export_findings(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)
    return path
