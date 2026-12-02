"""
Central configuration for the IoT Smart Healthcare System (AD8232 + MAX30102).
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models", "artifacts")
DATABASE_DIR = os.path.join(BASE_DIR, "database")

DATASET_PARQUET_PATH = os.path.join(DATA_DIR, "patients_1_8m.parquet")
DASHBOARD_COHORT_CSV_PATH = os.path.join(DATA_DIR, "dashboard_100_patients.csv")
DB_PATH = os.path.join(DATABASE_DIR, "smart_healthcare.db")
METRICS_JSON_PATH = os.path.join(MODELS_DIR, "model_metrics.json")

DATASET_SIZE = 1_800_000
DASHBOARD_PATIENT_COUNT = 100
RANDOM_SEED = 42

RISK_LABELS = {
    0: "Normal",
    1: "Low Risk",
    2: "Moderate Risk",
    3: "High Risk",
    4: "Critical Risk",
}

RISK_COLORS = {
    "Critical Risk": "#EF4444",
    "High Risk": "#F97316",
    "Moderate Risk": "#F59E0B",
    "Low Risk": "#3B82F6",
    "Normal": "#10B981",
}

FEATURE_COLUMNS = [
    "age",
    "gender_code",
    "spo2",
    "heart_rate",
    "bp_systolic",
    "bp_diastolic",
    "body_temp_c",
    "respiratory_rate",
    "ad8232_ecg_mv",
    "ad8232_hrv_ms",
    "ad8232_qrs_ms",
    "ad8232_st_dev_mv",
    "max30102_r_ratio",
    "max30102_pi_pct",
    "map_mmhg",
    "pulse_pressure",
    "shock_index",
    "news2_score",
    "symptom_chest_pain",
    "symptom_shortness_breath",
    "symptom_fever",
    "symptom_dizziness",
    "symptom_fatigue",
    "symptom_palpitations",
    "symptom_count",
]

SYMPTOM_COLUMNS = [
    "symptom_chest_pain",
    "symptom_shortness_breath",
    "symptom_fever",
    "symptom_dizziness",
    "symptom_fatigue",
    "symptom_palpitations",
]

SYMPTOM_DISPLAY_NAMES = {
    "symptom_chest_pain": "Chest Pain / Tightness",
    "symptom_shortness_breath": "Shortness of Breath (Dyspnea)",
    "symptom_fever": "Fever / Chills",
    "symptom_dizziness": "Dizziness / Lightheadedness",
    "symptom_fatigue": "Severe Fatigue / Weakness",
    "symptom_palpitations": "Heart Palpitations",
}
