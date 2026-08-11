"""
generate_data.py

Generates a synthetic manufacturing defects dataset and saves it to
`data/manufacturing_defects.csv`.

The script also prints a short verification summary after saving.
"""

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

RNG_SEED = 42
N_RECORDS = 1500

def generate_dataset(n=N_RECORDS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)

    machines = ["M01", "M02", "M03", "M04"]
    defect_types = ["Scratch", "Crack", "Wrong Size", "Dent", "Surface Mark"]
    shifts = ["Morning", "Evening", "Night"]

    start_dt = datetime.now() - timedelta(days=120)
    end_dt = datetime.now()
    total_seconds = int((end_dt - start_dt).total_seconds())

    rows = []

    # Choose a defect-rate-increase window (pattern 4)
    incr_start = start_dt + timedelta(days=40)
    incr_end = incr_start + timedelta(days=10)

    for i in range(n):
        ts = start_dt + timedelta(seconds=int(rng.integers(0, total_seconds)))
        machine = rng.choice(machines)
        shift = rng.choice(shifts, p=[0.42, 0.38, 0.20])
        batch_id = f"B{rng.integers(1, 300):04d}"

        # Inspected count per record
        inspected = int(rng.integers(80, 301))

        # Temperature: baseline around 70, some high-temp outliers
        if rng.random() < 0.06:
            temperature = float(rng.uniform(91, 110))
        else:
            temperature = float(rng.normal(75, 8))
            if temperature < 40:
                temperature = 40.0

        # Pressure: reasonable range
        pressure = float(rng.normal(7.5, 1.8))
        if pressure < 1:
            pressure = 1.0

        # Base defect probabilities (per inspected item)
        base_probs = {
            "Scratch": 0.015,
            "Crack": 0.008,
            "Wrong Size": 0.010,
            "Dent": 0.012,
            "Surface Mark": 0.018,
        }

        # For each defect type, compute counts using modifiers to seed hidden patterns
        for d in defect_types:
            p = base_probs[d]

            # Pattern 1: M02 Night -> more Crack defects
            if machine == "M02" and shift == "Night" and d == "Crack":
                p *= 4.0

            # Pattern 2: Temperature > 90 -> more Scratch defects
            if temperature > 90 and d == "Scratch":
                p *= 3.5

            # Pattern 3: M04 -> more Wrong Size defects
            if machine == "M04" and d == "Wrong Size":
                p *= 3.0

            # Pattern 4: time window where defect rates increase
            if incr_start <= ts <= incr_end:
                p *= 2.2

            # Keep probabilities sensible
            p = min(max(p, 0.0), 0.6)

            defect_count = int(rng.binomial(inspected, p))

            rows.append({
                "Defect_Type": d,
                "Defect_Count": int(defect_count),
                "Inspected_Count": int(inspected),
                "Timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Machine_ID": machine,
                "Batch_ID": batch_id,
                "Shift": shift,
                "Temperature": round(float(temperature), 2),
                "Pressure": round(float(pressure), 2),
            })

    df = pd.DataFrame(rows)
    # Calculate defect rate percentage
    df["Defect_Rate"] = (df["Defect_Count"] / df["Inspected_Count"].replace(0, 1)) * 100.0
    return df


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "manufacturing_defects.csv")

    df = generate_dataset()
    df.to_csv(out_path, index=False)

    print("Saved dataset to:", out_path)
    print("Number of records:", len(df))
    print("Columns:", ", ".join(df.columns.tolist()))
    print("First 5 rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
