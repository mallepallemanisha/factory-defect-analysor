"""Recommendation engine for Manufacturing Defect Pattern Analyzer.

Generate prioritized investigative recommendations from analytical findings.
Each recommendation contains: Priority, Finding, Evidence, Suggested Action,
Evidence Strength, Disclaimer.
"""

from typing import List, Dict, Any


DISCLAIMER = "This is an observed association and does not prove causation."


def _priority_from_strength(strength: str) -> str:
    return {"HIGH": "HIGH", "MEDIUM": "MEDIUM", "LOW": "LOW"}.get(strength, "LOW")


def generate_recommendations(combos_df: any, process_df: any = None, overall_baseline: float = None, max_recs: int = 10) -> List[Dict[str, Any]]:
    """Generate recommendation dicts from combination and process-variable analyses.

    Parameters
    - combos_df: DataFrame produced by `analyze_combinations`
    - process_df: DataFrame produced by `analyze_process_variable` (optional)
    - overall_baseline: overall defect rate (percent) for statements
    """
    recs: List[Dict[str, Any]] = []
    if combos_df is None or combos_df.empty:
        return recs

    # Process combination findings first (already sorted by diff)
    for _, r in combos_df.head(50).iterrows():
        sample = int(r.get("sample_size", r.get("records", 0)))
        defect_rate = float(r.get("defect_rate", float('nan')))
        baseline = float(r.get("baseline", overall_baseline if overall_baseline is not None else float('nan')))
        diff = float(r.get("diff_from_baseline", 0.0))
        rel = float(r.get("relative_change_pct", float('nan')))
        strength = r.get("evidence_strength", "LOW")

        # compose finding text (readable)
        finding = r.get("combination")
        # evidence summary
        evidence = f"{sample} records, {defect_rate:.2f}% defect rate compared with {baseline:.2f}% overall baseline (delta {diff:.2f} pct points, {rel:.1f}% relative)."

        # Determine recommendation action based on group_cols content
        group_cols = r.get("group_cols", "")
        suggested = "Perform targeted investigation and cross-check process logs."
        if "Machine_ID" in group_cols and "Shift" in group_cols:
            suggested = "Inspect machine condition and verify calibration and process settings during the specific shift; compare settings across shifts."
        elif "Machine_ID" in group_cols and "Batch_ID" in group_cols:
            suggested = "Review machine condition and inspect batch-specific material and process records for that batch."
        elif "Batch_ID" in group_cols:
            suggested = "Review batch-specific material/process records and QA logs."
        elif "Machine_ID" in group_cols:
            suggested = "Inspect machine condition and calibration; review recent maintenance records."

        priority = _priority_from_strength(strength)

        recs.append({
            "priority": priority,
            "finding": f"{finding} is associated with an elevated defect rate",
            "evidence": evidence,
            "suggested_action": suggested,
            "evidence_strength": strength,
            "disclaimer": DISCLAIMER,
        })

    # Process-variable based recommendations
    if process_df is not None and not process_df.empty:
        for _, r in process_df.head(20).iterrows():
            bin_label = r.get(process_df.columns[0])
            dr = float(r.get("Defect_Rate", 0.0))
            baseline = float(r.get("baseline", overall_baseline if overall_baseline is not None else float('nan')))
            diff = float(r.get("diff_from_baseline", dr - baseline))
            records = int(r.get("records", 0))
            # evidence strength heuristic for variables
            if records >= 50 and diff > 0.5:
                strength = "HIGH"
            elif records >= 30 and diff > 0.25:
                strength = "MEDIUM"
            else:
                strength = "LOW"

            priority = _priority_from_strength(strength)
            finding = f"{process_df.columns[0]} range {bin_label} shows an elevated defect rate"
            evidence = f"{records} records, {dr:.2f}% defect rate vs {baseline:.2f}% baseline (delta {diff:.2f} pct points)."
            suggested = "Verify temperature settings and operating limits." if "Temperature" in str(process_df.columns[0]) or "Temperature" in str(bin_label) else "Verify pressure settings and equipment condition."

            recs.append({
                "priority": priority,
                "finding": finding,
                "evidence": evidence,
                "suggested_action": suggested,
                "evidence_strength": strength,
                "disclaimer": DISCLAIMER,
            })

    # sort recommendations by priority
    priority_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    recs = sorted(recs, key=lambda x: priority_order.get(x["priority"], 3))
    return recs[:max_recs]


if __name__ == "__main__":
    # smoke test using analysis functions
    import os
    from .data_cleaning import clean_data
    from .analysis import analyze_combinations, analyze_process_variable, overall_stats

    p = os.path.join(os.path.dirname(__file__), "..", "data", "manufacturing_defects.csv")
    p = os.path.abspath(p)
    df, s = clean_data(p)
    combos = analyze_combinations(df, min_records=20)
    proc = analyze_process_variable(df, "Temperature")
    overall = overall_stats(df)["overall_defect_rate"]
    recs = generate_recommendations(combos, proc, overall_baseline=overall)
    for r in recs[:5]:
        print(r)
