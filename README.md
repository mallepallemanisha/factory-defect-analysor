# Manufacturing Defect Pattern Analyzer (MVP)

Problem statement
-----------------
Defects vary across machines, batches, shifts and process settings. Manual analysis often misses multi-factor patterns. This MVP identifies recurring defect patterns, detects shifts in defect rates over time, and highlights likely contributing process variables to drive investigative checks.

Proposed solution
-----------------
An interactive Streamlit dashboard that loads inspection data, runs lightweight analytics (rolling baselines, group summaries), clusters similar defect records, and generates prioritized investigative recommendations. All findings include evidence and strength labels; nothing in this MVP claims causation.

MVP features
------------
- Data cleaning and validation
- Trend detection (rolling averages, unusual-period detection)
- Recurring pattern detection (Machine/Shift/Batch combinations)
- Process-variable association analysis (Temperature, Pressure bins)
- KMeans clustering with PCA 2D coordinates for visualization
- Evidence-strength classification and prioritized recommendations
- Streamlit dashboard with interactive filters and CSV exports

Project structure
-----------------
```
defect-pattern-analyser/
│
├── app.py
├── generate_data.py
├── requirements.txt
├── README.md
│
├── data/
│   └── manufacturing_defects.csv
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── analysis.py
│   ├── clustering.py
│   ├── recommendations.py
│   └── report.py
│
└── reports/
```

Dataset
-------
The repository includes `generate_data.py` which creates a synthetic dataset in `data/manufacturing_defects.csv` with at least 1,500 inspection groups (5 defect-types per group → 7,500 rows). Columns:

- `Defect_Type`, `Defect_Count`, `Inspected_Count`, `Timestamp`, `Machine_ID`, `Batch_ID`, `Shift`, `Temperature`, `Pressure`, `Defect_Rate`

Deliberate hidden patterns injected into the synthetic data (discovered, not hard-coded):

1. `M02` + `Night` shift → higher `Crack` defects
2. Temperature > 90°C → higher `Scratch` defects
3. `M04` → higher `Wrong Size` defects
4. A specific time window with increased overall defect rates

Technologies
------------
- Python, Pandas, NumPy
- Scikit-learn (KMeans, PCA)
- Streamlit (dashboard)
- Plotly (interactive charts)

Algorithms / Techniques
----------------------
- Rolling averages and percent-change for trend detection
- Group aggregations for combination analysis (Machine/Shift/Batch)
- Binned analysis for process variables (Temperature, Pressure)
- KMeans clustering with silhouette-based k selection and PCA for visualization
- Simple heuristic evidence-strength classification (HIGH / MEDIUM / LOW)

Dashboard features
------------------
- Interactive filters: date range, machine, shift, defect type, batch
- KPI cards and overview charts
- Time-series defect-rate trend with rolling baseline and flagged spikes
- Top recurring patterns table with evidence and priority
- Process variable association charts and findings
- Cluster visualization and summaries
- Top findings and recommended investigative actions with disclaimers
- Data-quality panel and CSV export buttons

Guardrails and ethics
--------------------
- No worker-level scoring or rankings
- All findings are presented as associations, not causes
- Recommendations are framed as investigative checks, not blame

Installation
------------
Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate the synthetic dataset:

```bash
python generate_data.py
```

Run the dashboard:

```bash
streamlit run app.py
```

Future scope
------------
- Add unit tests for analysis functions
- Add more robust statistical tests if formal inference is required
- Improve UI with drill-downs and exportable PDF reports
- Add authentication and role-based views for production use (out of scope for hackathon MVP)

License / Notes
----------------
This project is an MVP for demonstration and hackathon use. Use responsibly and verify findings with domain experts before taking corrective actions.

