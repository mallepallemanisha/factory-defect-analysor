"""Run full analysis pipeline and report results for verification."""
from src.data_cleaning import clean_data
from src.analysis import (
    overall_stats,
    defect_rate_by_machine,
    defect_rate_by_shift,
    defect_rate_by_defect_type,
    defect_rate_by_day,
    detect_unusual_increases,
    analyze_combinations,
    analyze_process_variable,
)
from src.clustering import cluster_analysis
from src.recommendations import generate_recommendations
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "manufacturing_defects.csv")


def main():
    print("Loading and cleaning data...")
    df, summary = clean_data(DATA_PATH)
    print("Data quality summary:", summary)

    overall = overall_stats(df)
    print("Overall stats:", overall)

    # Trend checks
    daily = defect_rate_by_day(df)
    weekly = detect_unusual_increases(df, freq='W', window=4, pct_threshold=50.0)
    print("Detected weekly unusual increases (head):")
    print(weekly.head().to_string(index=False))

    # Group summaries
    by_machine = defect_rate_by_machine(df)
    print("Top machines:\n", by_machine.head().to_string(index=False))

    by_shift = defect_rate_by_shift(df)
    print("By shift:\n", by_shift.to_string(index=False))

    by_defect = defect_rate_by_defect_type(df)
    print("By defect type:\n", by_defect.to_string(index=False))

    # Combination analysis
    combos = analyze_combinations(df, min_records=20)
    print("Top combination associations:\n", combos.head(10).to_string(index=False))

    # Process variable analysis
    temp_analysis = analyze_process_variable(df, "Temperature")
    pressure_analysis = analyze_process_variable(df, "Pressure")
    print("Top temperature ranges:\n", temp_analysis.head(5).to_string(index=False))
    print("Top pressure ranges:\n", pressure_analysis.head(5).to_string(index=False))

    # Clustering
    cluster_res = cluster_analysis(df)
    print("Clustering message:", cluster_res.get("message"))
    if cluster_res.get("summary") is not None:
        print("Cluster summary:\n", cluster_res["summary"].to_string(index=False))

    # Recommendations
    recs = generate_recommendations(combos, temp_analysis, overall_baseline=overall["overall_defect_rate"], max_recs=10)
    print("Top recommendations:")
    for r in recs:
        print(r)

    # Verify deliberate patterns: look for Machine M02 + Night with Crack dominant, Temperature bins >90 with Scratch dominant, Machine M04 with Wrong Size dominant, and a time window with higher defect rate
    print("\nVerifying deliberate patterns (data-driven checks):")
    # 1. M02 + Night -> cracks
    m02_night = combos[combos['combination'].str.contains('Machine_ID:M02') & combos['combination'].str.contains('Shift:Night')]
    print("M02+Night matches:")
    print(m02_night.head().to_string(index=False))

    # 2. Temperature > 90 -> Scratch
    temp_bins_high = temp_analysis[temp_analysis[temp_analysis.columns[0]].astype(str).str.contains('90') | temp_analysis[temp_analysis.columns[0]].astype(str).str.contains('109')]
    print("Temperature-high bins:")
    print(temp_bins_high.head().to_string(index=False))

    # 3. Machine M04 wrong size
    m04 = combos[combos['combination'].str.contains('Machine_ID:M04')]
    print("M04 combos:")
    print(m04.head().to_string(index=False))

    # 4. Time window increases (daily)
    daily_spikes = detect_unusual_increases(df, freq='D', window=7, pct_threshold=50.0)
    print("Daily spikes (head):")
    print(daily_spikes.head().to_string(index=False))


if __name__ == '__main__':
    main()
