"""Demo runner to validate cleaning and analysis functions."""
from src.data_cleaning import clean_data
from src.analysis import (
    overall_stats,
    defect_rate_by_day,
    defect_rate_by_machine,
    detect_unusual_increases,
    analyze_combinations,
    analyze_process_variable,
)
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "manufacturing_defects.csv")


def run_demo():
    print("Loading and cleaning data...")
    df, summary = clean_data(DATA_PATH)
    print("Data quality summary:", summary)

    print("\nOverall stats:")
    print(overall_stats(df))

    print("\nTop machines by defect rate:")
    print(defect_rate_by_machine(df).head().to_string(index=False))

    print("\nRecent unusual increases (daily):")
    inc = detect_unusual_increases(df, freq='D', window=7, pct_threshold=50.0)
    print(inc.head().to_string(index=False))

    print("\nTop combination associations:")
    combos = analyze_combinations(df, min_records=20)
    print(combos.head(10).to_string(index=False))

    print("\nProcess variable: Temperature ranges with highest defect rate:")
    temp_analysis = analyze_process_variable(df, "Temperature")
    print(temp_analysis.head(10).to_string(index=False))


if __name__ == '__main__':
    run_demo()
