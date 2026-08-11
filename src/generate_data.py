import pandas as pd
import numpy as np

# Make the random data repeatable
np.random.seed(42)

# Number of production records
n = 1000

# Basic information
machines = ["M01", "M02", "M03", "M04"]
batches = [f"B{i:03d}" for i in range(101, 151)]
shifts = ["Morning", "Evening", "Night"]
defects = ["Scratch", "Crack", "Wrong Size", "Dent"]

# Generate data
data = {
    "Defect_Type": np.random.choice(defects, n),
    "Defect_Count": np.random.randint(1, 15, n),
    "Timestamp": pd.date_range(
        start="2026-01-01",
        periods=n,
        freq="h"
    ),
    "Machine_ID": np.random.choice(machines, n),
    "Batch_ID": np.random.choice(batches, n),
    "Shift": np.random.choice(shifts, n),
    "Temperature": np.random.randint(70, 101, n),
    "Pressure": np.random.randint(4, 9, n)
}

df = pd.DataFrame(data)

# ---------------------------------------------------
# CREATE DELIBERATE PATTERNS
# ---------------------------------------------------

# Pattern 1:
# M02 + Night shift -> more Crack defects
pattern1 = (df["Machine_ID"] == "M02") & (df["Shift"] == "Night")

df.loc[pattern1, "Defect_Type"] = "Crack"
df.loc[pattern1, "Defect_Count"] += 10

# Pattern 2:
# High temperature -> more Scratch defects
pattern2 = df["Temperature"] >= 95

df.loc[pattern2, "Defect_Type"] = "Scratch"
df.loc[pattern2, "Defect_Count"] += 5

# Pattern 3:
# M04 -> more Wrong Size defects
pattern3 = df["Machine_ID"] == "M04"

df.loc[pattern3, "Defect_Type"] = "Wrong Size"
df.loc[pattern3, "Defect_Count"] += 5

# Save dataset
df.to_csv("data/manufacturing_defects.csv", index=False)

print("Dataset created successfully!")
print(f"Number of records: {len(df)}")
print("\nFirst 5 records:")
print(df.head())