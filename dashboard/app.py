"""
BioPulse IoT Smart Healthcare Live Interactive Dashboard
Sensors : AD8232 Single-Lead ECG + MAX30102 Dual-Wavelength Optical PPG
Dataset : 1,800,000 Patient Records in SQLite (`smart_healthcare.db`)
Models  : Linear Regression, Logistic Regression, Isolation Forest,
          HistGradientBoosting, Random Forest, Decision Tree, MLP Neural Net
Cohort  : 100 Varying Patients processed live in the dashboard
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RISK_LABELS,
    RISK_COLORS,
    SYMPTOM_DISPLAY_NAMES,
    METRICS_JSON_PATH,
)
from database.db_manager import SmartHealthDB
from sensors.ad8232_ecg import AD8232Sensor
from sensors.max30102_ppg import MAX30102Sensor
from clinical.recommendations import (
    assess_patient_conditions,
    get_recommended_diet,
    get_recommended_exercise,
    DIET_LIBRARY,
    EXERCISE_LIBRARY,
)
from models.inference import LiveRiskPredictor

st.set_page_config(
    page_title="IoT Smart Healthcare System | AD8232 & MAX30102",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom medical command-center styling
st.markdown(
    """
    <style>
    .main { background-color: #0B1120; }
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 8px;
    }
    .metric-label { color: #94A3B8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { color: #F8FAFC; font-size: 1.55rem; font-weight: 700; margin-top: 2px; }
    .risk-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #FFFFFF;
    }
    .clinical-box {
        background-color: #111827;
        border-left: 4px solid #38BDF8;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 12px;
    }
    .warn-box {
        background-color: #2A1215;
        border-left: 4px solid #EF4444;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_db() -> SmartHealthDB:
    return SmartHealthDB()


@st.cache_resource
def get_predictor() -> LiveRiskPredictor:
    return LiveRiskPredictor()


@st.cache_data(ttl=60)
def load_100_cohort() -> pd.DataFrame:
    return get_db().get_dashboard_cohort()


@st.cache_data(ttl=120)
def load_db_summary() -> dict:
    return get_db().get_database_summary()


@st.cache_data(ttl=120)
def load_model_metrics() -> dict:
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def risk_badge_html(category: str) -> str:
    color = RISK_COLORS.get(category, "#64748B")
    return f"<span class='risk-badge' style='background-color:{color};'>{category}</span>"


def build_ecg_figure(ecg_data: dict, title: str = "AD8232 Single-Lead ECG (250 Hz)") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ecg_data["time_sec"],
            y=ecg_data["filtered_ecg_mv"],
            mode="lines",
            name="Filtered ECG (0.5-40 Hz)",
            line=dict(color="#10B981", width=2),
        )
    )
    if len(ecg_data["r_peak_indices"]) > 0:
        fig.add_trace(
            go.Scatter(
                x=ecg_data["r_peak_times"],
                y=ecg_data["filtered_ecg_mv"][ecg_data["r_peak_indices"]],
                mode="markers",
                name="R-Peaks",
                marker=dict(color="#EF4444", size=8, symbol="triangle-down"),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (mV)",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_ppg_figure(ppg_data: dict, title: str = "MAX30102 Dual-Wavelength PPG (Red 660nm & IR 880nm)") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ppg_data["time_sec"],
            y=ppg_data["ir_ac"],
            mode="lines",
            name="IR 880nm AC",
            line=dict(color="#38BDF8", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ppg_data["time_sec"],
            y=ppg_data["red_ac"],
            mode="lines",
            name="Red 660nm AC",
            line=dict(color="#F43F5E", width=1.8, dash="dot"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Optical AC Counts",
        template="plotly_dark",
        height=300,
        margin=dict(l=40, r=20, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_risk_gauge(score: float, category: str) -> go.Figure:
    color = RISK_COLORS.get(category, "#38BDF8")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 28}},
            title={"text": f"Predicted Risk Factor ({category})", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 18], "color": "rgba(16,185,129,0.22)"},
                    {"range": [18, 33], "color": "rgba(59,130,246,0.22)"},
                    {"range": [33, 52], "color": "rgba(245,158,11,0.22)"},
                    {"range": [52, 72], "color": "rgba(249,115,22,0.22)"},
                    {"range": [72, 100], "color": "rgba(239,68,68,0.28)"},
                ],
            },
        )
    )
    fig.update_layout(template="plotly_dark", height=250, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def format_symptoms(row: dict) -> str:
    active = [label for col, label in SYMPTOM_DISPLAY_NAMES.items() if int(row.get(col, 0)) == 1]
    return ", ".join(active) if active else "Asymptomatic"


def main():
    db = get_db()
    if not os.path.exists(db.db_path):
        st.error(f"Database not found at `{db.db_path}`. Run the pipeline first.")
        st.stop()

    cohort_df = load_100_cohort()
    db_summary = load_db_summary()
    metrics_json = load_model_metrics()
    eval_df = db.get_model_evaluations()

    # Sidebar
    with st.sidebar:
        st.title("🫀 BioPulse IoT Health")
        st.caption("AD8232 ECG + MAX30102 PPG Clinical Intelligence")
        st.markdown("---")
        st.metric("1.8M Database Records", f"{db_summary['total_patients']:,}")
        st.metric("Dashboard Cohort Size", f"{len(cohort_df)} Varying Patients")
        st.metric("Trained ML Models", f"{len(eval_df)} Models")
        st.metric("DB Isolation Anomalies", f"{db_summary['total_anomalies']:,}")
        st.markdown("---")
        st.markdown("**Quick Cohort Filter (100 Patients)**")
        risk_filter = st.multiselect(
            "Risk Categories",
            options=["Critical Risk", "High Risk", "Moderate Risk", "Low Risk", "Normal"],
            default=["Critical Risk", "High Risk", "Moderate Risk", "Low Risk", "Normal"],
        )
        anomaly_only = st.checkbox("Only Isolation Forest Anomalies", value=False)
        search_q = st.text_input("Search Patient Name / ID / Profile", "")

    # Header & KPI Row
    st.markdown("## 🏥 IoT Smart Healthcare System — Live Command Dashboard")
    st.caption(
        f"Hardware: **AD8232 Single-Lead ECG** & **MAX30102 Pulse Oximeter** | "
        f"Training Corpus: **{db_summary['total_patients']:,} patients** | "
        f"Active Live Dashboard Cohort: **{len(cohort_df)} varying patients**"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    crit_cnt = int((cohort_df["predicted_risk_category"] == "Critical Risk").sum())
    high_cnt = int((cohort_df["predicted_risk_category"] == "High Risk").sum())
    anom_cnt = int((cohort_df["iso_anomaly_flag"] == 1).sum())
    k1.metric("Active Patients", len(cohort_df))
    k2.metric("Critical Risk", crit_cnt, delta="Immediate Action", delta_color="inverse")
    k3.metric("High Risk", high_cnt)
    k4.metric("ECG/PPG Anomalies", anom_cnt)
    k5.metric("Cohort Avg SpO2", f"{cohort_df['spo2'].mean():.1f}%")
    k6.metric("Cohort Avg Risk", f"{cohort_df['ensemble_risk_score'].mean():.1f}/100")

    # Apply sidebar filters to the 100-patient cohort
    filtered_df = cohort_df[cohort_df["predicted_risk_category"].isin(risk_filter)].copy()
    if anomaly_only:
        filtered_df = filtered_df[filtered_df["iso_anomaly_flag"] == 1]
    if search_q.strip():
        q = search_q.strip().lower()
        filtered_df = filtered_df[
            filtered_df["patient_id"].str.lower().str.contains(q)
            | filtered_df["patient_name"].str.lower().str.contains(q)
            | filtered_df["clinical_profile"].str.lower().str.contains(q)
        ]

    tabs = st.tabs([
        "🚨 100-Patient Triage (High → Low)",
        "🩺 Symptom & Vitals Risk Predictor",
        "🥗 Recommended Diets",
        "🏃 Recommended Exercises",
        "📡 AD8232 & MAX30102 Live Sensors",
        "🗄️ ML Models & 1.8M DB Accessor",
    ])

    # TAB 1: 100-PATIENT TRIAGE SORTED HIGH RISK -> LOW RISK
    with tabs[0]:
        st.subheader("Live 100-Patient Risk Triage (Sorted High Risk → Low Risk)")
        c_sort, c_info = st.columns([2, 3])
        with c_sort:
            sort_order = st.radio(
                "Risk Sorting Order",
                options=["High Risk → Low Risk (Default)", "Low Risk → High Risk"],
                horizontal=True,
            )
        asc = sort_order == "Low Risk → High Risk"
        view_df = filtered_df.sort_values(
            by=["ensemble_risk_score", "news2_score"], ascending=[asc, asc]
        ).reset_index(drop=True)

        with c_info:
            st.info(f"Showing **{len(view_df)}** of **{len(cohort_df)}** varying dashboard patients processed through all 7 ML models.")

        # Distribution bar chart across the 100 patients
        col_ch1, col_ch2 = st.columns([1.2, 1.8])
        with col_ch1:
            tier_counts = (
                cohort_df["predicted_risk_category"]
                .value_counts()
                .reindex(["Critical Risk", "High Risk", "Moderate Risk", "Low Risk", "Normal"], fill_value=0)
                .reset_index()
            )
            tier_counts.columns = ["Risk Category", "Patients"]
            fig_bar = px.bar(
                tier_counts,
                x="Risk Category",
                y="Patients",
                color="Risk Category",
                color_discrete_map=RISK_COLORS,
                title="100-Patient Cohort Risk Distribution",
            )
            fig_bar.update_layout(template="plotly_dark", height=270, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_ch2:
            fig_scat = px.scatter(
                cohort_df,
                x="spo2",
                y="bp_systolic",
                size="ensemble_risk_score",
                color="predicted_risk_category",
                color_discrete_map=RISK_COLORS,
                hover_data=["patient_name", "patient_id", "heart_rate", "body_temp_c", "ensemble_risk_score"],
                title="SpO2 vs Systolic BP Risk Landscape (100 Patients)",
                labels={"spo2": "O2 Saturation SpO2 (%)", "bp_systolic": "Systolic BP (mmHg)"},
            )
            fig_scat.update_layout(template="plotly_dark", height=270, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_scat, use_container_width=True)

        display_cols = [
            "patient_id", "patient_name", "ward_room", "age", "gender",
            "spo2", "heart_rate", "bp_systolic", "bp_diastolic", "body_temp_c",
            "respiratory_rate", "ad8232_hrv_ms", "ad8232_st_dev_mv", "max30102_r_ratio",
            "news2_score", "symptom_count", "iso_anomaly_flag",
            "lr_risk_score", "ensemble_risk_score", "predicted_risk_category",
            "clinical_profile", "recommended_diet_name", "recommended_exercise_name",
        ]
        st.dataframe(
            view_df[display_cols].rename(columns={
                "patient_id": "ID",
                "patient_name": "Patient",
                "ward_room": "Ward",
                "spo2": "O2 (%)",
                "heart_rate": "HR (BPM)",
                "bp_systolic": "SBP",
                "bp_diastolic": "DBP",
                "body_temp_c": "Temp (°C)",
                "respiratory_rate": "RR",
                "ad8232_hrv_ms": "ECG HRV (ms)",
                "ad8232_st_dev_mv": "ECG ST (mV)",
                "max30102_r_ratio": "PPG R",
                "news2_score": "NEWS2",
                "symptom_count": "Symptoms",
                "iso_anomaly_flag": "Anomaly",
                "lr_risk_score": "LinReg Score",
                "ensemble_risk_score": "Risk Score",
                "predicted_risk_category": "Risk Tier",
                "clinical_profile": "Clinical Profile",
                "recommended_diet_name": "Recommended Diet",
                "recommended_exercise_name": "Recommended Exercise",
            }),
            use_container_width=True,
            height=360,
        )

        # Patient Detail Inspector
        if len(view_df) > 0:
            st.markdown("---")
            st.subheader("🔍 Individual Patient Clinical Dossier & 7-Model Consensus")
            options_map = {
                f"{r['patient_name']} ({r['patient_id']}) — {r['predicted_risk_category']} ({r['ensemble_risk_score']}/100)": idx
                for idx, r in view_df.iterrows()
            }
            selected_label = st.selectbox("Select Patient from Sorted List", list(options_map.keys()))
            p = view_df.iloc[options_map[selected_label]].to_dict()

            d1, d2, d3 = st.columns([1.2, 1.2, 1.4])
            with d1:
                st.markdown(f"### {p['patient_name']} (`{p['patient_id']}`)")
                st.markdown(risk_badge_html(p["predicted_risk_category"]), unsafe_allow_html=True)
                st.write(f"**Age / Gender:** {p['age']} yrs / {p['gender']} | **Ward:** {p['ward_room']}")
                st.write(f"**Profile:** {p['clinical_profile']}")
                st.write(f"**Symptoms:** {format_symptoms(p)}")
                st.write(f"**Clinical Findings:** {p['conditions_summary']}")
            with d2:
                st.markdown("**Vitals & Sensor Telemetry**")
                st.write(f"- **SpO2 (MAX30102):** `{p['spo2']}%` (R={p['max30102_r_ratio']}, PI={p['max30102_pi_pct']}%)")
                st.write(f"- **Heart Rate:** `{p['heart_rate']} BPM` | **RR:** `{p['respiratory_rate']}/min`")
                st.write(f"- **Blood Pressure:** `{p['bp_systolic']}/{p['bp_diastolic']} mmHg` (MAP={p['map_mmhg']})")
                st.write(f"- **Body Temp:** `{p['body_temp_c']} °C` | **NEWS2:** `{p['news2_score']}`")
                st.write(f"- **AD8232 ECG:** QRS=`{p['ad8232_qrs_ms']} ms`, HRV=`{p['ad8232_hrv_ms']} ms`, ST=`{p['ad8232_st_dev_mv']} mV`")
            with d3:
                st.markdown("**7-Model Predictions Stored in Database**")
                model_verdicts = pd.DataFrame([
                    {"Model": "Linear Regression", "Output": f"{p['lr_risk_score']:.1f} / 100"},
                    {"Model": "Logistic Regression", "Output": f"{RISK_LABELS[int(p['logreg_risk_code'])]} ({p['logreg_high_risk_prob']*100:.1f}% high-risk)"},
                    {"Model": "Isolation Forest", "Output": f"{'ANOMALY' if p['iso_anomaly_flag'] else 'Normal'} (score {p['iso_anomaly_score']:.3f})"},
                    {"Model": "HistGradientBoosting", "Output": RISK_LABELS[int(p["hgb_risk_code"])]},
                    {"Model": "Random Forest", "Output": RISK_LABELS[int(p["rf_risk_code"])]},
                    {"Model": "Decision Tree", "Output": RISK_LABELS[int(p["dt_risk_code"])]},
                    {"Model": "MLP Neural Network", "Output": RISK_LABELS[int(p["mlp_risk_code"])]},
                ])
                st.dataframe(model_verdicts, use_container_width=True, hide_index=True, height=260)

            # ECG + PPG plots for selected patient
            ecg_sim = AD8232Sensor().synthesize_ecg_waveform(
                heart_rate_bpm=p["heart_rate"],
                hrv_ms=p["ad8232_hrv_ms"],
                qrs_ms=p["ad8232_qrs_ms"],
                st_dev_mv=p["ad8232_st_dev_mv"],
                arrhythmia_prob=0.25 if p["predicted_risk_code"] >= 3 else 0.0,
                seed=int(abs(hash(p["patient_id"])) % 10000),
            )
            ppg_sim = MAX30102Sensor().synthesize_ppg_waveform(
                heart_rate_bpm=p["heart_rate"],
                target_spo2=p["spo2"],
                perfusion_index_pct=p["max30102_pi_pct"],
                seed=int(abs(hash(p["patient_id"])) % 10000),
            )
            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(build_ecg_figure(ecg_sim, f"AD8232 ECG — {p['patient_name']}"), use_container_width=True)
            with g2:
                st.plotly_chart(build_ppg_figure(ppg_sim, f"MAX30102 PPG — {p['patient_name']}"), use_container_width=True)

    # TAB 2: SYMPTOM & VITALS RISK PREDICTOR
    with tabs[1]:
        st.subheader("🩺 Real-Time Symptom & Vitals Risk Factor Predictor")
        st.write("Enter patient **symptoms**, **O2 (SpO2)**, **heart rate**, **blood pressure**, **body temperature**, and sensor parameters to predict risk across all 7 trained ML models and generate tailored **Diet** & **Exercise** plans.")

        preset = st.radio(
            "Quick Clinical Presets (or customize below):",
            ["Custom Input", "Healthy Baseline", "Hypoxic Distress", "Hypertensive Crisis", "High Fever / Sepsis", "Cardiac Arrhythmia"],
            horizontal=True,
        )
        defaults = {
            "Custom Input": dict(age=48, gender="Male", spo2=96.0, hr=84, sbp=128, dbp=82, temp=37.0, rr=17, hrv=38.0, qrs=94.0, st=0.02, pi=2.4, chest=False, sob=False, fever=False, dizz=False, fatig=False, palp=False),
            "Healthy Baseline": dict(age=34, gender="Female", spo2=98.5, hr=70, sbp=114, dbp=74, temp=36.7, rr=14, hrv=56.0, qrs=86.0, st=0.0, pi=3.4, chest=False, sob=False, fever=False, dizz=False, fatig=False, palp=False),
            "Hypoxic Distress": dict(age=66, gender="Male", spo2=85.0, hr=114, sbp=126, dbp=80, temp=37.4, rr=28, hrv=20.0, qrs=104.0, st=0.06, pi=1.0, chest=False, sob=True, fever=False, dizz=True, fatig=True, palp=False),
            "Hypertensive Crisis": dict(age=63, gender="Male", spo2=95.0, hr=104, sbp=194, dbp=118, temp=37.0, rr=21, hrv=21.0, qrs=108.0, st=0.14, pi=1.6, chest=True, sob=False, fever=False, dizz=True, fatig=False, palp=True),
            "High Fever / Sepsis": dict(age=57, gender="Female", spo2=91.0, hr=126, sbp=90, dbp=56, temp=39.6, rr=27, hrv=15.0, qrs=98.0, st=0.05, pi=0.8, chest=False, sob=True, fever=True, dizz=True, fatig=True, palp=False),
            "Cardiac Arrhythmia": dict(age=68, gender="Male", spo2=92.5, hr=138, sbp=138, dbp=86, temp=36.9, rr=22, hrv=12.0, qrs=132.0, st=0.26, pi=1.1, chest=True, sob=True, fever=False, dizz=True, fatig=True, palp=True),
        }[preset]

        with st.form("live_predictor_form"):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                p_label = st.text_input("Patient Name / Label", value="Walk-In Patient")
                in_age = st.number_input("Age (years)", min_value=18, max_value=100, value=defaults["age"])
                in_gender = st.selectbox("Gender", ["Male", "Female"], index=0 if defaults["gender"] == "Male" else 1)
                in_spo2 = st.slider("O2 Saturation / SpO2 (%) [MAX30102]", 68.0, 100.0, float(defaults["spo2"]), step=0.5)
                in_hr = st.slider("Heart Rate (BPM) [AD8232/MAX30102]", 35, 185, int(defaults["hr"]))
            with fc2:
                in_sbp = st.slider("Systolic Blood Pressure (mmHg)", 65, 235, int(defaults["sbp"]))
                in_dbp = st.slider("Diastolic Blood Pressure (mmHg)", 40, 140, int(defaults["dbp"]))
                in_temp = st.slider("Body Temperature (°C)", 34.5, 41.5, float(defaults["temp"]), step=0.1)
                in_rr = st.slider("Respiratory Rate (breaths/min)", 8, 40, int(defaults["rr"]))
            with fc3:
                st.markdown("**Reported Symptoms**")
                sym_chest = st.checkbox("Chest Pain / Tightness", value=defaults["chest"])
                sym_sob = st.checkbox("Shortness of Breath", value=defaults["sob"])
                sym_fever = st.checkbox("Fever / Chills", value=defaults["fever"])
                sym_dizz = st.checkbox("Dizziness / Lightheadedness", value=defaults["dizz"])
                sym_fatig = st.checkbox("Severe Fatigue / Weakness", value=defaults["fatig"])
                sym_palp = st.checkbox("Heart Palpitations", value=defaults["palp"])

            with st.expander("Advanced AD8232 ECG & MAX30102 PPG Sensor Parameters", expanded=False):
                sc1, sc2, sc3, sc4 = st.columns(4)
                in_hrv = sc1.slider("AD8232 HRV RMSSD (ms)", 5.0, 110.0, float(defaults["hrv"]))
                in_qrs = sc2.slider("AD8232 QRS Duration (ms)", 65.0, 170.0, float(defaults["qrs"]))
                in_st = sc3.slider("AD8232 ST Deviation (mV)", -0.40, 0.50, float(defaults["st"]), step=0.01)
                in_pi = sc4.slider("MAX30102 Perfusion Index (%)", 0.2, 7.0, float(defaults["pi"]), step=0.1)

            submitted = st.form_submit_button("🔮 Predict Risk Factor & Generate Care Plan", type="primary")

        if submitted:
            payload = {
                "age": in_age,
                "gender": in_gender,
                "spo2": in_spo2,
                "heart_rate": in_hr,
                "bp_systolic": in_sbp,
                "bp_diastolic": min(in_dbp, in_sbp - 10),
                "body_temp_c": in_temp,
                "respiratory_rate": in_rr,
                "ad8232_hrv_ms": in_hrv,
                "ad8232_qrs_ms": in_qrs,
                "ad8232_st_dev_mv": in_st,
                "max30102_pi_pct": in_pi,
                "symptom_chest_pain": int(sym_chest),
                "symptom_shortness_breath": int(sym_sob),
                "symptom_fever": int(sym_fever),
                "symptom_dizziness": int(sym_dizz),
                "symptom_fatigue": int(sym_fatig),
                "symptom_palpitations": int(sym_palp),
            }
            predictor = get_predictor()
            res = predictor.predict(payload)

            sym_names = [label for k, label in SYMPTOM_DISPLAY_NAMES.items() if payload[k] == 1]
            sym_text = ", ".join(sym_names) if sym_names else "None"

            db.log_live_prediction({
                "patient_label": p_label,
                "age": in_age,
                "spo2": in_spo2,
                "heart_rate": in_hr,
                "bp_systolic": in_sbp,
                "bp_diastolic": payload["bp_diastolic"],
                "body_temp_c": in_temp,
                "respiratory_rate": in_rr,
                "symptoms_text": sym_text,
                "lr_risk_score": res["lr_risk_score"],
                "logreg_high_risk_prob": res["logreg_high_risk_prob"],
                "iso_anomaly_flag": res["iso_anomaly_flag"],
                "ensemble_risk_score": res["ensemble_risk_score"],
                "predicted_risk_category": res["predicted_risk_category"],
                "recommended_diet": res["recommended_diet"]["plan_name"],
                "recommended_exercise": res["recommended_exercise"]["protocol_name"],
            })

            r1, r2 = st.columns([1.1, 1.9])
            with r1:
                st.plotly_chart(build_risk_gauge(res["ensemble_risk_score"], res["predicted_risk_category"]), use_container_width=True)
                st.markdown(f"**Anomaly Status (Isolation Forest):** `{'ANOMALY DETECTED' if res['iso_anomaly_flag'] else 'Normal Pattern'}` (Score: `{res['iso_anomaly_score']:.3f}`)")
                st.markdown(f"**NEWS2 Score:** `{res['features']['news2_score']}` | **Shock Index:** `{res['features']['shock_index']:.2f}`")
            with r2:
                st.markdown("#### Multi-Model Prediction Breakdown (All 7 Models)")
                m_df = pd.DataFrame([
                    {"Model": "Linear Regression", "Prediction": f"{res['lr_risk_score']:.1f} / 100"},
                    {"Model": "Logistic Regression", "Prediction": f"{res['logreg_risk_label']} (High-Risk Prob: {res['logreg_high_risk_prob']*100:.1f}%)"},
                    {"Model": "Isolation Forest", "Prediction": f"{'ANOMALY' if res['iso_anomaly_flag'] else 'Normal'} ({res['iso_anomaly_score']:.3f})"},
                    {"Model": "HistGradientBoosting", "Prediction": res["hgb_risk_label"]},
                    {"Model": "Random Forest", "Prediction": res["rf_risk_label"]},
                    {"Model": "Decision Tree", "Prediction": res["dt_risk_label"]},
                    {"Model": "MLP Neural Network", "Prediction": res["mlp_risk_label"]},
                ])
                st.dataframe(m_df, use_container_width=True, hide_index=True)
                st.markdown("**Clinical Assessment:** " + " • ".join(res["conditions"]))

            rec1, rec2 = st.columns(2)
            with rec1:
                diet = res["recommended_diet"]
                st.markdown(f"<div class='clinical-box'><h4>🥗 Recommended Diet: {diet['plan_name']}</h4>"
                            f"<p><b>Calories:</b> {diet['target_calories']} | <b>Sodium:</b> {diet['sodium_limit']}<br>"
                            f"<b>Hydration:</b> {diet['hydration']}</p>"
                            f"<p><b>Eat:</b> {', '.join(diet['foods_to_eat'][:2])}<br>"
                            f"<b>Avoid:</b> {', '.join(diet['foods_to_avoid'][:2])}</p></div>", unsafe_allow_html=True)
            with rec2:
                ex = res["recommended_exercise"]
                st.markdown(f"<div class='clinical-box'><h4>🏃 Recommended Exercise: {ex['protocol_name']}</h4>"
                            f"<p><b>Clearance:</b> {ex['clearance_status']}<br>"
                            f"<b>Intensity:</b> {ex['intensity']} | <b>Target HR:</b> {ex['target_hr_zone']}</p>"
                            f"<p><b>Routine:</b> {ex['routines'][0]}</p>"
                            f"<p><b>Stop Warning:</b> {ex['stop_warnings'][0]}</p></div>", unsafe_allow_html=True)

            st.success("Prediction saved to SQLite `live_predictions_log` (viewable in Tab 6 / db_accessor.py).")

    # TAB 3: RECOMMENDED DIETS SECTION
    with tabs[2]:
        st.subheader("🥗 Clinical Recommended Diets Section (100-Patient Cohort)")
        dc1, dc2 = st.columns([1.2, 1.8])
        with dc1:
            diet_counts = cohort_df["recommended_diet_name"].value_counts().reset_index()
            diet_counts.columns = ["Diet Protocol", "Patients"]
            fig_diet = px.pie(
                diet_counts,
                names="Diet Protocol",
                values="Patients",
                hole=0.42,
                title="Diet Protocol Allocation Across 100 Patients",
            )
            fig_diet.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_diet, use_container_width=True)
        with dc2:
            sel_diet_patient = st.selectbox(
                "Inspect Personalized Diet Prescription for Patient (Sorted High → Low Risk):",
                [f"{r['patient_name']} ({r['patient_id']}) — {r['predicted_risk_category']} | {r['recommended_diet_name']}" for _, r in cohort_df.iterrows()],
                key="diet_patient_sel",
            )
            idx_dp = [f"{r['patient_name']} ({r['patient_id']}) — {r['predicted_risk_category']} | {r['recommended_diet_name']}" for _, r in cohort_df.iterrows()].index(sel_diet_patient)
            dp_row = cohort_df.iloc[idx_dp].to_dict()
            dp_plan = get_recommended_diet(dp_row)

            st.markdown(f"### {dp_plan['plan_name']}")
            st.write(f"**Patient:** {dp_row['patient_name']} (`{dp_row['patient_id']}`) | **Profile:** {dp_row['clinical_profile']} | **SpO2:** {dp_row['spo2']}% | **BP:** {dp_row['bp_systolic']}/{dp_row['bp_diastolic']} | **Temp:** {dp_row['body_temp_c']}°C")
            m1, m2, m3 = st.columns(3)
            m1.metric("Daily Calories", dp_plan["target_calories"])
            m2.metric("Sodium Target", dp_plan["sodium_limit"])
            m3.metric("Hydration", dp_plan["hydration"])
            st.write("**Key Therapeutic Nutrients:** " + " • ".join(dp_plan["key_nutrients"]))
            ec1, ec2 = st.columns(2)
            with ec1:
                st.markdown("**✅ Recommended Foods**")
                for item in dp_plan["foods_to_eat"]:
                    st.write(f"- {item}")
            with ec2:
                st.markdown("**⛔ Foods & Triggers to Avoid**")
                for item in dp_plan["foods_to_avoid"]:
                    st.write(f"- {item}")
            st.info(f"**Sample Daily Meal Schedule:** {dp_plan['meal_schedule']}")

        st.markdown("---")
        st.markdown("#### Complete Clinical Diet Protocol Reference & Patient Mapping")
        for key, plan in DIET_LIBRARY.items():
            matched_cnt = int((cohort_df["recommended_diet_name"] == plan["plan_name"]).sum())
            with st.expander(f"🥗 {plan['plan_name']} — Assigned to {matched_cnt} patients in dashboard cohort"):
                st.write(f"**Calories:** {plan['target_calories']} | **Sodium:** {plan['sodium_limit']} | **Hydration:** {plan['hydration']}")
                st.write(f"**Schedule:** {plan['meal_schedule']}")

   
    # TAB 4: RECOMMENDED EXERCISES SECTION
    with tabs[3]:
        st.subheader("🏃 Personalized Exercise & Cardiopulmonary Rehabilitation Section")
        ex_c1, ex_c2 = st.columns([1.2, 1.8])
        with ex_c1:
            ex_counts = cohort_df["recommended_exercise_name"].value_counts().reset_index()
            ex_counts.columns = ["Exercise Protocol", "Patients"]
            fig_ex = px.bar(
                ex_counts,
                y="Exercise Protocol",
                x="Patients",
                orientation="h",
                title="Exercise Clearance Distribution (100 Patients)",
                color="Patients",
                color_continuous_scale="Teal",
            )
            fig_ex.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_ex, use_container_width=True)
        with ex_c2:
            sel_ex_patient = st.selectbox(
                "Inspect Personalized Exercise Protocol for Patient (Sorted High → Low Risk):",
                [f"{r['patient_name']} ({r['patient_id']}) — {r['predicted_risk_category']} | {r['recommended_exercise_name']}" for _, r in cohort_df.iterrows()],
                key="ex_patient_sel",
            )
            idx_ep = [f"{r['patient_name']} ({r['patient_id']}) — {r['predicted_risk_category']} | {r['recommended_exercise_name']}" for _, r in cohort_df.iterrows()].index(sel_ex_patient)
            ep_row = cohort_df.iloc[idx_ep].to_dict()
            ep_plan = get_recommended_exercise(ep_row, ep_row["predicted_risk_category"])
            max_hr = 220 - int(ep_row["age"])

            st.markdown(f"### {ep_plan['protocol_name']}")
            st.write(f"**Patient:** {ep_row['patient_name']} (Age {ep_row['age']}, Est. Max HR {max_hr} BPM) | **Current HR:** {ep_row['heart_rate']} BPM | **SpO2:** {ep_row['spo2']}%")
            st.warning(f"**Medical Clearance Status:** {ep_plan['clearance_status']}")
            xm1, xm2, xm3 = st.columns(3)
            xm1.metric("Safe Intensity", ep_plan["intensity"])
            xm2.metric("Target HR Zone", ep_plan["target_hr_zone"])
            xm3.metric("Frequency", ep_plan["weekly_frequency"])

            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown("**🏋️ Prescribed Routine**")
                for step in ep_plan["routines"]:
                    st.write(f"- {step}")
            with rc2:
                st.markdown("**⚠️ Safety Stop Rules & Contraindications**")
                for warn in ep_plan["stop_warnings"]:
                    st.markdown(f"<div class='warn-box'>{warn}</div>", unsafe_allow_html=True)

        st.markdown("---")
        for key, plan in EXERCISE_LIBRARY.items():
            matched_cnt = int((cohort_df["recommended_exercise_name"] == plan["protocol_name"]).sum())
            with st.expander(f"🏃 {plan['protocol_name']} ({matched_cnt} patients) — {plan['clearance_status']}"):
                st.write(f"**Intensity:** {plan['intensity']} | **Frequency:** {plan['weekly_frequency']}")
                for r in plan["routines"]:
                    st.write(f"- {r}")

  
    # TAB 5: AD8232 & MAX30102 LIVE SENSOR TELEMETRY LAB
    with tabs[4]:
        st.subheader("📡 AD8232 ECG & MAX30102 Optical PPG Live Sensor Workbench")
        st.write("Inspect real-time biopotential ECG (AD8232, 250 Hz) and dual-wavelength Red/IR PPG (MAX30102, 100 Hz) physics & signal processing for any patient.")

        sel_sensor_pt = st.selectbox(
            "Select Patient Telemetry Feed",
            [f"{r['patient_name']} ({r['patient_id']}) — HR {r['heart_rate']} BPM | SpO2 {r['spo2']}%" for _, r in cohort_df.iterrows()],
            key="sensor_pt_sel",
        )
        idx_sp = [f"{r['patient_name']} ({r['patient_id']}) — HR {r['heart_rate']} BPM | SpO2 {r['spo2']}%" for _, r in cohort_df.iterrows()].index(sel_sensor_pt)
        sp_row = cohort_df.iloc[idx_sp].to_dict()

        noise_seed = st.slider("Live Frame / Stream Offset (seconds)", 0, 50, 1)
        ecg_out = AD8232Sensor().synthesize_ecg_waveform(
            heart_rate_bpm=sp_row["heart_rate"],
            duration_sec=6.0,
            hrv_ms=sp_row["ad8232_hrv_ms"],
            qrs_ms=sp_row["ad8232_qrs_ms"],
            st_dev_mv=sp_row["ad8232_st_dev_mv"],
            arrhythmia_prob=0.25 if sp_row["predicted_risk_code"] >= 3 else 0.0,
            seed=noise_seed + idx_sp,
        )
        ppg_out = MAX30102Sensor().synthesize_ppg_waveform(
            heart_rate_bpm=sp_row["heart_rate"],
            target_spo2=sp_row["spo2"],
            perfusion_index_pct=sp_row["max30102_pi_pct"],
            duration_sec=6.0,
            seed=noise_seed + idx_sp,
        )

        sm1, sm2, sm3, sm4, sm5 = st.columns(5)
        sm1.metric("AD8232 Measured HR", f"{ecg_out['measured_hr_bpm']} BPM")
        sm2.metric("AD8232 HRV (RMSSD)", f"{ecg_out['measured_hrv_rmssd_ms']} ms")
        sm3.metric("AD8232 QRS / ST", f"{ecg_out['qrs_duration_ms']} ms / {ecg_out['st_deviation_mv']} mV")
        sm4.metric("MAX30102 SpO2", f"{ppg_out['measured_spo2']}%")
        sm5.metric("MAX30102 R / PI", f"{ppg_out['r_ratio']} / {ppg_out['perfusion_index_pct']}%")

        sg1, sg2 = st.columns(2)
        with sg1:
            st.plotly_chart(build_ecg_figure(ecg_out), use_container_width=True)
        with sg2:
            st.plotly_chart(build_ppg_figure(ppg_out), use_container_width=True)

    
    # TAB 6: ML MODELS & 1.8M DATABASE EXPLORER (LIVE ACCESSOR)
    with tabs[5]:
        st.subheader("🗄️ 7-Model Evaluation & 1.8 Million Patient Database Accessor")
        st.markdown(f"**SQLite Database Path:** `{db.db_path}` | **Total Patients:** `{db_summary['total_patients']:,}` | **Stored ML Results:** `{db_summary['total_model_results']:,}`")

        st.markdown("#### 1. Model Training & Evaluation Results (1,800,000 Patient Records)")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

        mc1, mc2 = st.columns(2)
        with mc1:
            cls_eval = eval_df[eval_df["accuracy"].notna()].copy()
            fig_acc = px.bar(
                cls_eval,
                x="model_name",
                y=["accuracy", "f1_weighted"],
                barmode="group",
                title="Classification Accuracy & Weighted F1 Across Models",
                range_y=[0, 1.05],
            )
            fig_acc.update_layout(template="plotly_dark", height=320, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_acc, use_container_width=True)
        with mc2:
            fi_items = list(metrics_json["feature_importances"].items())[:12]
            fi_df = pd.DataFrame(fi_items, columns=["Feature", "Importance"])
            fig_fi = px.bar(
                fi_df.iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 12 Clinical & Sensor Feature Importances (Random Forest)",
            )
            fig_fi.update_layout(template="plotly_dark", height=320, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 2. Interactive 1.8M Database Record Accessor")
        acc_mode = st.radio(
            "Accessor Mode",
            ["Browse & Filter 1.8M Records", "Lookup Single Patient ID", "Custom Read-Only SQL Query", "Live Predictor History Log"],
            horizontal=True,
        )

        if acc_mode == "Browse & Filter 1.8M Records":
            f1, f2, f3, f4, f5 = st.columns(5)
            q_risk = f1.selectbox("Risk Category", ["All", "Critical Risk", "High Risk", "Moderate Risk", "Low Risk", "Normal"])
            q_anom = f2.checkbox("Anomalies Only", value=False)
            q_max_o2 = f3.number_input("Max SpO2 (%)", min_value=65.0, max_value=100.0, value=100.0, step=1.0)
            q_min_sbp = f4.number_input("Min Systolic BP", min_value=60.0, max_value=240.0, value=60.0, step=5.0)
            q_page = f5.number_input("Page (50 rows/page)", min_value=1, max_value=36000, value=1)

            rows_df = db.query_joined_records(
                risk_category=q_risk,
                only_anomalies=q_anom,
                max_spo2=q_max_o2 if q_max_o2 < 100.0 else None,
                min_sbp=q_min_sbp if q_min_sbp > 60.0 else None,
                sort_desc=True,
                limit=50,
                offset=(int(q_page) - 1) * 50,
            )
            st.dataframe(rows_df, use_container_width=True, height=340)
            st.download_button(
                "⬇️ Export Current Slice to CSV",
                data=rows_df.to_csv(index=False).encode("utf-8"),
                file_name="db_slice_export.csv",
                mime="text/csv",
            )

        elif acc_mode == "Lookup Single Patient ID":
            pid_input = st.text_input("Enter Patient ID (`PAT-0000001` to `PAT-1800000`)", value="PAT-0000042")
            if st.button("Fetch Record from 1.8M DB"):
                rec = db.get_patient_record(pid_input)
                if rec:
                    st.json(rec)
                else:
                    st.warning("Patient ID not found.")

        elif acc_mode == "Custom Read-Only SQL Query":
            default_sql = (
                "SELECT p.clinical_profile, COUNT(*) AS patient_count, "
                "ROUND(AVG(p.spo2), 2) AS avg_spo2, "
                "ROUND(AVG(p.heart_rate), 1) AS avg_hr, "
                "ROUND(AVG(m.ensemble_risk_score), 2) AS avg_pred_risk "
                "FROM patients p JOIN model_results m ON p.patient_id = m.patient_id "
                "GROUP BY p.clinical_profile ORDER BY avg_pred_risk DESC"
            )
            sql_text = st.text_area("SQL Query (SELECT / WITH / PRAGMA only)", value=default_sql, height=110)
            if st.button("Execute SQL Query"):
                try:
                    sql_res = db.run_readonly_sql(sql_text, max_rows=200)
                    st.dataframe(sql_res, use_container_width=True)
                except Exception as exc:
                    st.error(f"SQL Error: {exc}")

        else:
            log_df = db.get_live_predictions_log(limit=100)
            st.dataframe(log_df, use_container_width=True)


if __name__ == "__main__":
    main()
