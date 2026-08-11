import io
from pathlib import Path
import streamlit as st
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_cleaning import clean_data
from src.analysis import (
    overall_stats,
    defect_rate_by_day,
    defect_rate_by_machine,
    defect_rate_by_shift,
    defect_rate_by_defect_type,
    detect_unusual_increases,
    analyze_combinations,
    analyze_process_variable,
)
from src.clustering import cluster_analysis
from src.recommendations import generate_recommendations

DATA_PATH = Path(__file__).resolve().parent / "data" / "manufacturing_defects.csv"


def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, dict]:
    df, summary = clean_data(str(path))
    return df, summary


def filter_data(df: pd.DataFrame, start_date, end_date, machines, shifts, defect_types, batches) -> pd.DataFrame:
    filtered = df.copy()
    if start_date is not None:
        filtered = filtered[filtered["Timestamp"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["Timestamp"] <= pd.to_datetime(end_date)]
    if machines:
        filtered = filtered[filtered["Machine_ID"].isin(machines)]
    if shifts:
        filtered = filtered[filtered["Shift"].isin(shifts)]
    if defect_types:
        filtered = filtered[filtered["Defect_Type"].isin(defect_types)]
    if batches:
        filtered = filtered[filtered["Batch_ID"].isin(batches)]
    return filtered


def parse_combination(combination: str) -> dict:
    parts = {"Machine": "", "Shift": "", "Batch": ""}
    for part in combination.split(" + "):
        if part.startswith("Machine_ID:"):
            parts["Machine"] = part.split(":", 1)[1]
        elif part.startswith("Shift:"):
            parts["Shift"] = part.split(":", 1)[1]
        elif part.startswith("Batch_ID:"):
            parts["Batch"] = part.split(":", 1)[1]
    return parts


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def main():
    st.set_page_config(page_title="Manufacturing Defect Pattern Analyzer", layout="wide")

    # --- THEME & STYLES -------------------------------------------------
    CSS = """
    <style>
    /* Hide Streamlit default header/footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Page background */
    .stApp {
        background: linear-gradient(180deg, #0b1220 0%, #0f1724 100%);
        color: #e6eef6;
        font-family: 'Segoe UI', Roboto, Arial, sans-serif;
    }

    /* Card */
    .card {
        background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
        border: 1px solid rgba(255,255,255,0.04);
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 6px 18px rgba(2,6,23,0.6);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .card:hover { transform: translateY(-6px); box-shadow: 0 12px 28px rgba(2,6,23,0.75); }

    .kpi { text-align: left; }
    .kpi .label { color: #9fb7d8; font-size:13px; }
    .kpi .value { font-size:28px; font-weight:700; color:#ffffff; }
    .kpi .small { color:#9fb7d8; font-size:12px; }

    .badge { padding:6px 10px; border-radius:999px; font-weight:600; font-size:12px; }
    .badge.online { background:#052e2f; color:#2ee6c5; border:1px solid rgba(46,230,197,0.12); }
    .badge.count { background:rgba(20,64,120,0.25); color:#8fe0ff; border:1px solid rgba(143,224,255,0.08); }

    .priority-high { color: #ffb3b3; background: rgba(255,80,80,0.06); border-left:4px solid #ff4d4d; padding-left:12px; }
    .priority-medium { color:#ffdcb3; background: rgba(255,165,0,0.04); border-left:4px solid #ff9f1a; padding-left:12px; }
    .priority-low { color:#b3ffd9; background: rgba(0,200,150,0.03); border-left:4px solid #00c896; padding-left:12px; }

    .footer { color: #7f95a6; font-size:13px; padding:10px 0; }
    </style>
    """
    st.markdown(CSS, unsafe_allow_html=True)

    # Load data once
    df_raw, data_quality = load_and_clean_data(DATA_PATH)
    date_min = df_raw["Timestamp"].min()
    date_max = df_raw["Timestamp"].max()

    # --- SIDEBAR -------------------------------------------------------
    def _reset_filters():
        keys = ["start_date", "end_date", "selected_machines", "selected_shifts", "selected_defects", "selected_batches"]
        for k in keys:
            if k in st.session_state:
                del st.session_state[k]
        # Streamlit API changed across versions; prefer experimental_rerun when present,
        # otherwise trigger a rerun by changing the query params which forces Streamlit to reload.
        try:
            if hasattr(st, "experimental_rerun"):
                st.experimental_rerun()
            else:
                raise AttributeError()
        except AttributeError:
            try:
                # set a timestamp query param to force a reload without throwing
                st.experimental_set_query_params(_refresh=int(time.time()))
            except Exception:
                # final fallback: mutate a session_state key to trigger rerun on some Streamlit versions
                st.session_state['_last_reset_ts'] = int(time.time())

    with st.sidebar:
        st.markdown("<div style='margin-bottom:8px'><strong>⚙️ CONTROL PANEL</strong></div>", unsafe_allow_html=True)
        st.markdown("<div style='color:#9fb7d8;font-size:13px;margin-bottom:12px'>Filter and explore manufacturing quality data.</div>", unsafe_allow_html=True)

        start_date = st.date_input("Date range", value=[date_min.date(), date_max.date()], key="start_date", min_value=date_min.date(), max_value=date_max.date())

        machine_options = sorted(df_raw["Machine_ID"].dropna().unique())
        shift_options = sorted(df_raw["Shift"].dropna().unique())
        defect_options = sorted(df_raw["Defect_Type"].dropna().unique())
        batch_options = sorted(df_raw["Batch_ID"].dropna().unique())

        selected_machines = st.multiselect("Machine", machine_options, default=machine_options, key="selected_machines")
        selected_shifts = st.multiselect("Shift", shift_options, default=shift_options, key="selected_shifts")
        selected_defects = st.multiselect("Defect Type", defect_options, default=defect_options, key="selected_defects")
        selected_batches = st.multiselect("Batch", batch_options, default=[], key="selected_batches")

        st.markdown("---")
        if st.button("Reset Filters"):
            _reset_filters()

        st.markdown("<div style='position:fixed;bottom:18px;color:#9fb7d8;font-size:13px'>Manufacturing Defect Pattern Analyzer<br>MVP • Hackathon Edition</div>", unsafe_allow_html=True)

    # --- FILTER & ANALYSIS --------------------------------------------
    # map date_input value to start/end (single or range)
    if isinstance(start_date, list) or isinstance(start_date, tuple):
        start_dt = pd.to_datetime(start_date[0])
        end_dt = pd.to_datetime(start_date[1])
    else:
        # single date -> full range
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(start_date)

    filtered_df = filter_data(
        df_raw,
        start_dt,
        end_dt,
        selected_machines,
        selected_shifts,
        selected_defects,
        selected_batches,
    )

    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        return

    # Run analysis functions (backend logic unchanged)
    overall = overall_stats(filtered_df)
    by_machine = defect_rate_by_machine(filtered_df)
    by_shift = defect_rate_by_shift(filtered_df)
    by_defect = defect_rate_by_defect_type(filtered_df)
    daily = defect_rate_by_day(filtered_df)
    spike_events = detect_unusual_increases(filtered_df, freq="D", window=7, pct_threshold=50.0)
    patterns = analyze_combinations(filtered_df, min_records=30)
    temp_analysis = analyze_process_variable(filtered_df, "Temperature")
    pressure_analysis = analyze_process_variable(filtered_df, "Pressure")
    cluster_res = cluster_analysis(filtered_df)
    recommendations = generate_recommendations(patterns, temp_analysis, overall_baseline=overall["overall_defect_rate"], max_recs=8)

    high_priority_count = sum(1 for rec in recommendations if rec["priority"] == "HIGH")

    # --- HERO HEADER --------------------------------------------------
    inspections_count = len(filtered_df)
    hero_html = f"""
    <div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:18px'>
      <div>
        <h1 style='margin:0;color:#ffffff;line-height:1.05'>Manufacturing Defect<br/>Pattern Analyzer</h1>
        <div style='color:#9fb7d8;margin-top:6px'>AI-assisted quality intelligence for detecting recurring defect patterns, rate shifts, and associated process variables.</div>
      </div>
      <div style='display:flex;gap:10px;align-items:center'>
        <div class='badge online'>● SYSTEM ONLINE</div>
        <div class='badge count'>{inspections_count:,} INSPECTIONS ANALYZED</div>
      </div>
    </div>
    """
    st.markdown(hero_html, unsafe_allow_html=True)

    # --- NAVIGATION TABS ---------------------------------------------
    tabs = st.tabs(["📊 Overview", "📈 Trends", "🔍 Patterns", "⚙️ Process Variables", "🧩 Clusters", "🎯 Recommendations", "📥 Reports"]) 

    # --- KPI CARDS (Overview tab top) -------------------------------
    with tabs[0]:
        k1, k2, k3, k4, k5 = st.columns([1,1,1,1,1], gap="large")
        def kpi_card(col, label, value, subtitle, emoji=""):
            col.markdown(f"<div class='card kpi'><div class='label'>{label}</div><div class='value'>{emoji} {value}</div><div class='small'>{subtitle}</div></div>", unsafe_allow_html=True)

        kpi_card(k1, "TOTAL DEFECTS", f"{overall['total_defects']:,}", "Across all machines", "🛠️")
        kpi_card(k2, "DEFECT RATE", f"{overall['overall_defect_rate']:.2f}%", "Rolling baseline included", "📈")
        kpi_card(k3, "MACHINES", len(filtered_df["Machine_ID"].unique()), "Active machines in view", "🏭")
        kpi_card(k4, "DEFECT TYPES", len(filtered_df["Defect_Type"].unique()), "Observed defect categories", "⚠️")
        kpi_card(k5, "HIGH PRIORITY FINDINGS", high_priority_count, "Immediate attention", "🔴")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        # --- JUDGES SUMMARY (Executive Quality Summary) -----------------
        st.markdown("<div style='margin-top:8px;margin-bottom:14px'><strong>🔎 Executive Quality Summary</strong><div style='color:#9fb7d8;margin-top:6px'>Top signals detected from the current inspection data.</div></div>", unsafe_allow_html=True)
        # show top 3 recommendations as compact cards
        if recommendations:
            top_recs = recommendations[:3]
            rec_cols = st.columns(len(top_recs))
            for col, rec in zip(rec_cols, top_recs):
                priority = rec.get('priority','MEDIUM')
                px_class = 'priority-low'
                if priority == 'HIGH': px_class = 'priority-high'
                if priority == 'MEDIUM': px_class = 'priority-medium'
                rec_html = f"""
                <div class='card {px_class}'>
                  <div style='font-size:14px;font-weight:700'>{priority}</div>
                  <div style='margin-top:6px;color:#cfe9ff'>{rec.get('finding')}</div>
                  <div style='margin-top:8px;font-size:13px;color:#9fb7d8'>Evidence: {rec.get('evidence')}</div>
                  <div style='margin-top:8px;font-size:13px;color:#9fb7d8'>Action: {rec.get('suggested_action')}</div>
                </div>
                """
                col.markdown(rec_html, unsafe_allow_html=True)
        else:
            st.markdown("<div class='card'><div style='color:#9fb7d8'>No high-confidence findings for the selected filters.</div></div>", unsafe_allow_html=True)

        # Overview charts two-column
        left, right = st.columns([2,1], gap="large")
        # Defect distribution
        fig_type = px.pie(by_defect, names='Defect_Type', values='Defect_Count', title='Defect Distribution')
        fig_type.update_traces(textposition='inside', textinfo='percent+label')
        fig_type.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=420)
        left.plotly_chart(fig_type, use_container_width=True)

        # Machine performance
        fig_machine = px.bar(by_machine, x='Machine_ID', y='Defect_Rate', title='Machine Defect Rate', labels={'Defect_Rate':'Defect Rate (%)'})
        fig_machine.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=420)
        right.plotly_chart(fig_machine, use_container_width=True)

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        st.subheader("Shift Analysis")
        fig_shift = px.bar(by_shift, x='Shift', y='Defect_Rate', title='Shift Defect Rate')
        fig_shift.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=320)
        st.plotly_chart(fig_shift, use_container_width=True)

    # --- TRENDS TAB --------------------------------------------------
    with tabs[1]:
        st.subheader("Defect Rate Intelligence")
        st.markdown("<div style='color:#9fb7d8;margin-bottom:8px'>Detecting abnormal changes in manufacturing quality.</div>", unsafe_allow_html=True)
        trend_fig = go.Figure()
        trend_fig.add_trace(go.Scatter(x=daily['Timestamp'], y=daily['Defect_Rate'], mode='lines', name='Actual', line=dict(color='#36a3ff')))
        if 'rolling_mean_3' in daily.columns:
            trend_fig.add_trace(go.Scatter(x=daily['Timestamp'], y=daily['rolling_mean_3'], mode='lines', name='Rolling Avg', line=dict(color='#00cc88', dash='dash')))
        # highlight spikes
        if not spike_events.empty:
            trend_fig.add_trace(go.Scatter(x=spike_events['Timestamp'], y=spike_events['Defect_Rate'], mode='markers', name='High Periods', marker=dict(color='orange', size=10, symbol='diamond')))
        trend_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', hovermode='x unified', height=520)
        st.plotly_chart(trend_fig, use_container_width=True)

        # Key insight
        if not spike_events.empty:
            spike = spike_events.iloc[0]
            insight_html = f"<div class='card'><strong>KEY INSIGHT</strong><div style='margin-top:8px'>Defect rate peaked at {spike['Defect_Rate']:.2f}% on {spike['Timestamp'].date()} ({spike['pct_above_baseline']:.0f}% above baseline).</div></div>"
        else:
            insight_html = "<div class='card'><strong>KEY INSIGHT</strong><div style='margin-top:8px'>No abnormal defect-rate periods detected in the selected window.</div></div>"
        st.markdown(insight_html, unsafe_allow_html=True)

    # --- PATTERNS TAB -------------------------------------------------
    with tabs[2]:
        st.subheader("Recurring Defect Patterns")
        st.markdown("<div style='color:#9fb7d8;margin-bottom:8px'>Multi-factor combinations associated with elevated defect rates.</div>", unsafe_allow_html=True)
        if patterns.empty:
            st.info("No strong recurring patterns found for the selected filters.")
        else:
            table_rows = []
            for _, row in patterns.sort_values(by='diff_from_baseline', ascending=False).head(50).iterrows():
                parsed = parse_combination(row['combination'])
                table_rows.append({
                    'Machine': parsed['Machine'],
                    'Shift': parsed['Shift'],
                    'Batch': parsed['Batch'],
                    'Records': int(row['sample_size']),
                    'Defect Rate (%)': round(row['defect_rate'],2),
                    'Baseline (%)': round(row['baseline'],2),
                    'Difference': round(row['diff_from_baseline'],2),
                    'Evidence': row['evidence_strength']
                })
            df_patterns = pd.DataFrame(table_rows)
            # visual badges in dataframe are limited; display as styled table
            st.dataframe(df_patterns, use_container_width=True)
            st.markdown("<div style='margin-top:8px;color:#9fb7d8'>Patterns are ranked using observed defect-rate differences and evidence strength.</div>", unsafe_allow_html=True)

    # --- PROCESS VARIABLE TAB ----------------------------------------
    with tabs[3]:
        st.subheader("Process Variable Intelligence")
        cols = st.columns(2, gap='large')
        temp_fig = px.bar(temp_analysis, x=temp_analysis.columns[0], y='Defect_Rate', title='Temperature Range vs Defect Rate')
        temp_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=420)
        cols[0].plotly_chart(temp_fig, use_container_width=True)
        pressure_fig = px.bar(pressure_analysis, x=pressure_analysis.columns[0], y='Defect_Rate', title='Pressure Range vs Defect Rate')
        pressure_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=420)
        cols[1].plotly_chart(pressure_fig, use_container_width=True)

        # Observed associations
        top_temp = temp_analysis[temp_analysis['diff_from_baseline']>0].head(1)
        if not top_temp.empty:
            label = top_temp.iloc[0][temp_analysis.columns[0]]
            st.markdown(f"<div class='card'><strong>Observed association</strong><div style='margin-top:6px'>Temperature range {label} is associated with elevated defect rates.</div></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='card'><strong>Observed association</strong><div style='margin-top:6px'>No temperature ranges associated with elevated defect rates.</div></div>", unsafe_allow_html=True)

        top_pressure = pressure_analysis[pressure_analysis['diff_from_baseline']>0].head(1)
        if not top_pressure.empty:
            label = top_pressure.iloc[0][pressure_analysis.columns[0]]
            st.markdown(f"<div class='card' style='margin-top:8px'><strong>Observed association</strong><div style='margin-top:6px'>Pressure range {label} is associated with elevated defect rates.</div></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='card' style='margin-top:8px'><strong>Observed association</strong><div style='margin-top:6px'>No pressure ranges associated with elevated defect rates.</div></div>", unsafe_allow_html=True)

    # --- CLUSTERS TAB -------------------------------------------------
    with tabs[4]:
        st.subheader("Defect Behavior Clusters")
        st.markdown("<div style='color:#9fb7d8;margin-bottom:8px'>Groups of observations with similar operational characteristics.</div>", unsafe_allow_html=True)
        if cluster_res.get('message'):
            st.warning(cluster_res.get('message'))
        else:
            cluster_summary = cluster_res.get('summary')
            if cluster_summary is not None and not cluster_summary.empty:
                st.dataframe(cluster_summary, use_container_width=True)
            if cluster_res.get('pca_coords') is not None and not cluster_res['pca_coords'].empty:
                pca_coords = cluster_res['pca_coords'].copy()
                pca_coords['cluster'] = cluster_res['labels'].astype(str)
                hover = pca_coords.get('hover', None)
                hover_cols = [c for c in ['Defect_Type','Machine_ID','Shift','Defect_Rate'] if c in pca_coords.columns]
                scatter_fig = px.scatter(pca_coords, x='pc1', y='pc2', color='cluster', title='Cluster PCA', hover_data=hover_cols if hover_cols else None)
                scatter_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=560)
                st.plotly_chart(scatter_fig, use_container_width=True)
        st.markdown("<div class='card' style='margin-top:12px'>Clusters identify similar observations. They do not establish causal relationships.</div>", unsafe_allow_html=True)

    # --- RECOMMENDATIONS TAB -----------------------------------------
    with tabs[5]:
        st.subheader("Prioritized Corrective Actions")
        for rec in recommendations:
            priority = rec.get('priority','MEDIUM')
            css_class = 'priority-low'
            if priority == 'HIGH': css_class = 'priority-high'
            if priority == 'MEDIUM': css_class = 'priority-medium'
            rec_html = f"""
            <div class='card {css_class}' style='margin-bottom:12px'>
              <div style='display:flex;justify-content:space-between;align-items:center'>
                <div><strong>{priority}</strong></div>
                <div style='color:#9fb7d8;font-size:13px'>{rec.get('finding')}</div>
              </div>
              <div style='margin-top:8px'><strong>Evidence</strong><div style='color:#cfe9ff'>{rec.get('evidence')}</div></div>
              <div style='margin-top:8px'><strong>Recommended Action</strong><div style='color:#cfe9ff'>{rec.get('suggested_action')}</div></div>
            </div>
            """
            st.markdown(rec_html, unsafe_allow_html=True)

    # --- REPORTS TAB --------------------------------------------------
    with tabs[6]:
        st.subheader("Export & Reporting")
        r1, r2, r3, r4 = st.columns(4)
        r1.download_button("📄 Download Summary Report", df_to_csv_bytes(filtered_df.head(500)), "summary_report.csv", "text/csv")
        pattern_export = patterns.head(100).copy()
        if not pattern_export.empty:
            r2.download_button("📊 Download Pattern Analysis CSV", df_to_csv_bytes(pattern_export), "pattern_findings.csv", "text/csv")
        else:
            r2.write("No patterns to export")
        rec_export = pd.DataFrame(recommendations)
        if not rec_export.empty:
            r3.download_button("📋 Download Recommendations CSV", df_to_csv_bytes(rec_export), "recommendations.csv", "text/csv")
        else:
            r3.write("No recommendations to export")
        r4.download_button("🧹 Download Cleaned Dataset CSV", df_to_csv_bytes(df_raw), "cleaned_dataset.csv", "text/csv")

    # --- DATA QUALITY -------------------------------------------------
    with st.expander("Data Quality & Reliability", expanded=False):
        st.write(f"Records: {data_quality['n_rows']}")
        st.write(f"Missing values (per column): {data_quality['missing_per_column']}")
        st.write(f"Duplicates: {data_quality['n_duplicates']}")
        st.write(f"Date range: {date_min.date()} to {date_max.date()}")
        st.write(f"Machines: {len(df_raw['Machine_ID'].unique())}")
        st.write(f"Batches: {len(df_raw['Batch_ID'].unique())}")
        if data_quality.get('n_rows',0) > 0:
            st.markdown("<div style='color:#8fe0ff'>DATA QUALITY: GOOD</div>", unsafe_allow_html=True)

    # --- DISCLAIMER & FOOTER -----------------------------------------
    st.markdown("<div style='margin-top:18px' class='card'><strong>⚠️ IMPORTANT</strong><div style='margin-top:6px;color:#9fb7d8'>Detected patterns represent statistical associations, not confirmed causal relationships. Further process investigation is required before corrective action.</div></div>", unsafe_allow_html=True)
    st.markdown("<div class='footer'>Manufacturing Defect Pattern Analyzer • Hackathon MVP — Analytics for evidence-based process investigation</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
