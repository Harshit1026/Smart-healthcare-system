"""
1.8 Million Patient IoT Healthcare Dataset Generator
Generates 1,800,000 patient records combining:
- Demographics (age, gender)
- Vitals (SpO2 / O2 %, Heart Rate BPM, Systolic & Diastolic BP, Body Temp °C, Respiratory Rate)
- AD8232 Single-Lead ECG telemetry (Peak QRS mV, HRV RMSSD ms, QRS duration ms, ST deviation mV)
- MAX30102 Dual-Wavelength PPG telemetry (Ratio-of-Ratios R, Perfusion Index %)
- Derived clinical features (MAP, Pulse Pressure, Shock Index, NEWS2 Score)
- Patient symptoms (chest pain, shortness of breath, fever, dizziness, fatigue, palpitations)
- Continuous clinical risk_score (0-100), risk_code (0..4), risk_category, is_high_risk, clinical_profile

"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_SIZE,
    DASHBOARD_PATIENT_COUNT,
    DATASET_PARQUET_PATH,
    DASHBOARD_COHORT_CSV_PATH,
    RANDOM_SEED,
    RISK_LABELS,
)

PROFILE_NAMES = [
    "Healthy Baseline",
    "Mild Hypertension / Pre-Metabolic",
    "Moderate Cardiopulmonary Stress",
    "Hypoxemia / Respiratory Distress",
    "Hypertensive Crisis",
    "Sepsis / High Pyrexia",
    "Cardiac Arrhythmia / Ischemia",
]

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan", "Krishna", "Ishaan",
    "Ananya", "Diya", "Saanvi", "Aadhya", "Pari", "Kiara", "Myra", "Sara", "Ira", "Meera",
    "Liam", "Noah", "Oliver", "Elijah", "James", "Lucas", "Mason", "Ethan", "Logan", "Jacob",
    "Emma", "Olivia", "Ava", "Sophia", "Isabella", "Mia", "Amelia", "Harper", "Evelyn", "Abigail",
    "Rohan", "Kabir", "Nikhil", "Priya", "Neha", "Kavya", "Vikram", "Siddharth", "Pooja", "Riya",
]

LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Reddy", "Nair", "Mehta", "Gupta", "Iyer", "Singh", "Kulkarni",
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Wilson", "Taylor",
    "Das", "Bhat", "Joshi", "Rao", "Chopra", "Malhotra", "Bose", "Sen", "Khan", "kapoor",
]


def _compute_news2_vectorized(
    spo2: np.ndarray,
    hr: np.ndarray,
    sbp: np.ndarray,
    temp: np.ndarray,
    rr: np.ndarray,
) -> np.ndarray:
    score = np.zeros(len(spo2), dtype=np.int16)

    # Respiration rate
    score += np.where((rr <= 8) | (rr >= 25), 3,
             np.where((rr >= 21) & (rr <= 24), 2,
             np.where((rr >= 9) & (rr <= 11), 1, 0)))

    # SpO2
    score += np.where(spo2 <= 91, 3,
             np.where((spo2 >= 92) & (spo2 <= 93), 2,
             np.where((spo2 >= 94) & (spo2 <= 95), 1, 0)))

    # Systolic BP
    score += np.where((sbp <= 90) | (sbp >= 220), 3,
             np.where((sbp >= 91) & (sbp <= 100), 2,
             np.where((sbp >= 101) & (sbp <= 110), 1, 0)))

    # Heart rate
    score += np.where((hr <= 40) | (hr >= 131), 3,
             np.where((hr >= 111) & (hr <= 130), 2,
             np.where(((hr >= 41) & (hr <= 50)) | ((hr >= 91) & (hr <= 110)), 1, 0)))

    # Body temperature
    score += np.where(temp <= 35.0, 3,
             np.where(temp >= 39.1, 2,
             np.where(((temp >= 35.1) & (temp <= 36.0)) | ((temp >= 38.1) & (temp <= 39.0)), 1, 0)))

    return score


def generate_patient_records(n_records: int = DATASET_SIZE, seed: int = RANDOM_SEED) -> pd.DataFrame:
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Clinical profile proportions summing to 1.0
    # 0: Healthy (36%), 1: Mild (24%), 2: Moderate (16%), 3: Hypoxemia (7%),
    # 4: Hypertensive Crisis (6%), 5: Sepsis/Pyrexia (6%), 6: Arrhythmia/Ischemia (5%)
    probs = [0.36, 0.24, 0.16, 0.07, 0.06, 0.06, 0.05]
    profile_idx = rng.choice(len(PROFILE_NAMES), size=n_records, p=probs).astype(np.int8)

    age = np.empty(n_records, dtype=np.int16)
    spo2 = np.empty(n_records, dtype=np.float32)
    hr = np.empty(n_records, dtype=np.float32)
    sbp = np.empty(n_records, dtype=np.float32)
    dbp = np.empty(n_records, dtype=np.float32)
    temp = np.empty(n_records, dtype=np.float32)
    rr = np.empty(n_records, dtype=np.float32)

    ecg_mv = np.empty(n_records, dtype=np.float32)
    hrv_ms = np.empty(n_records, dtype=np.float32)
    qrs_ms = np.empty(n_records, dtype=np.float32)
    st_dev_mv = np.empty(n_records, dtype=np.float32)
    pi_pct = np.empty(n_records, dtype=np.float32)

    # Parameter distributions per clinical profile
    specs = {
        0: dict(age=(38, 13), spo2=(98.2, 0.9), hr=(72, 8), sbp=(116, 8), dbp=(74, 6), temp=(36.7, 0.28), rr=(15, 2), ecg=(1.15, 0.12), hrv=(52, 14), qrs=(88, 7), st=(0.0, 0.025), pi=(3.2, 0.8)),
        1: dict(age=(50, 13), spo2=(96.3, 1.1), hr=(83, 10), sbp=(134, 10), dbp=(85, 7), temp=(36.9, 0.32), rr=(17, 2.2), ecg=(1.10, 0.14), hrv=(38, 11), qrs=(94, 8), st=(0.01, 0.035), pi=(2.5, 0.7)),
        2: dict(age=(58, 13), spo2=(93.8, 1.5), hr=(97, 13), sbp=(148, 14), dbp=(92, 9), temp=(37.4, 0.45), rr=(20, 2.8), ecg=(1.02, 0.16), hrv=(28, 9), qrs=(102, 11), st=(0.05, 0.055), pi=(1.9, 0.6)),
        3: dict(age=(64, 13), spo2=(86.2, 3.4), hr=(109, 15), sbp=(124, 16), dbp=(78, 10), temp=(37.3, 0.55), rr=(27, 4.0), ecg=(0.95, 0.18), hrv=(21, 8), qrs=(104, 12), st=(0.06, 0.06), pi=(1.1, 0.45)),
        4: dict(age=(62, 12), spo2=(94.8, 1.8), hr=(99, 14), sbp=(188, 15), dbp=(114, 11), temp=(37.0, 0.35), rr=(21, 3.0), ecg=(1.22, 0.20), hrv=(22, 8), qrs=(108, 12), st=(0.11, 0.07), pi=(1.6, 0.55)),
        5: dict(age=(56, 17), spo2=(91.5, 2.8), hr=(122, 15), sbp=(94, 14), dbp=(59, 9), temp=(39.4, 0.65), rr=(26, 3.8), ecg=(0.88, 0.18), hrv=(16, 6), qrs=(98, 10), st=(0.04, 0.05), pi=(0.9, 0.4)),
        6: dict(age=(66, 12), spo2=(92.5, 2.4), hr=(134, 18), sbp=(136, 22), dbp=(84, 13), temp=(36.9, 0.40), rr=(22, 3.5), ecg=(0.85, 0.25), hrv=(14, 6), qrs=(128, 16), st=(0.24, 0.10), pi=(1.2, 0.5)),
    }

    for pid, sp in specs.items():
        mask = profile_idx == pid
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        age[mask] = np.clip(rng.normal(*sp["age"], cnt), 18, 95).astype(np.int16)
        spo2[mask] = np.clip(rng.normal(*sp["spo2"], cnt), 68.0, 100.0).astype(np.float32)
        hr[mask] = np.clip(rng.normal(*sp["hr"], cnt), 34.0, 185.0).astype(np.float32)
        sbp[mask] = np.clip(rng.normal(*sp["sbp"], cnt), 65.0, 235.0).astype(np.float32)
        dbp[mask] = np.clip(rng.normal(*sp["dbp"], cnt), 40.0, 140.0).astype(np.float32)
        temp[mask] = np.clip(rng.normal(*sp["temp"], cnt), 34.2, 41.5).astype(np.float32)
        rr[mask] = np.clip(rng.normal(*sp["rr"], cnt), 8.0, 40.0).astype(np.float32)
        ecg_mv[mask] = np.clip(rng.normal(*sp["ecg"], cnt), 0.35, 2.00).astype(np.float32)
        hrv_ms[mask] = np.clip(rng.normal(*sp["hrv"], cnt), 5.0, 115.0).astype(np.float32)
        qrs_ms[mask] = np.clip(rng.normal(*sp["qrs"], cnt), 65.0, 175.0).astype(np.float32)
        signs = rng.choice([-1.0, 1.0], size=cnt, p=[0.3, 0.7])
        st_dev_mv[mask] = np.clip(signs * np.abs(rng.normal(*sp["st"], cnt)), -0.45, 0.55).astype(np.float32)
        pi_pct[mask] = np.clip(rng.normal(*sp["pi"], cnt), 0.2, 7.5).astype(np.float32)

    # Ensure DBP < SBP - 12
    dbp = np.minimum(dbp, sbp - 12.0).astype(np.float32)
    gender_code = rng.integers(0, 2, size=n_records, dtype=np.int8)  # 0: Female, 1: Male

    # MAX30102 Red/IR ratio-of-ratios derived from SpO2 + optical sensor noise
    r_ratio = np.clip((110.0 - spo2) / 25.0 + rng.normal(0.0, 0.018, n_records), 0.35, 1.90).astype(np.float32)

    # Derived clinical indices
    pulse_pressure = (sbp - dbp).astype(np.float32)
    map_mmhg = (dbp + pulse_pressure / 3.0).astype(np.float32)
    shock_index = (hr / np.maximum(sbp, 1.0)).astype(np.float32)
    news2 = _compute_news2_vectorized(spo2, hr, sbp, temp, rr)

    # Symptoms conditioned on physiological state + stochastic variability
    p_chest = np.clip(0.03 + 0.32 * (np.abs(st_dev_mv) > 0.14) + 0.20 * (sbp > 165) + 0.15 * (hr > 120), 0.02, 0.92)
    p_sob = np.clip(0.04 + 0.55 * (spo2 < 92) + 0.25 * (rr > 22), 0.02, 0.95)
    p_fever = np.clip(0.03 + 0.72 * (temp > 37.9), 0.02, 0.95)
    p_dizz = np.clip(0.04 + 0.35 * (sbp < 95) + 0.25 * (sbp > 175) + 0.20 * (spo2 < 90), 0.02, 0.90)
    p_fatig = np.clip(0.08 + 0.25 * (news2 >= 3) + 0.25 * (hrv_ms < 22), 0.04, 0.88)
    p_palp = np.clip(0.04 + 0.45 * (hr > 112) + 0.25 * (qrs_ms > 118) + 0.18 * (hr < 50), 0.02, 0.92)

    sym_chest = (rng.random(n_records) < p_chest).astype(np.int8)
    sym_sob = (rng.random(n_records) < p_sob).astype(np.int8)
    sym_fever = (rng.random(n_records) < p_fever).astype(np.int8)
    sym_dizz = (rng.random(n_records) < p_dizz).astype(np.int8)
    sym_fatig = (rng.random(n_records) < p_fatig).astype(np.int8)
    sym_palp = (rng.random(n_records) < p_palp).astype(np.int8)
    sym_count = (sym_chest + sym_sob + sym_fever + sym_dizz + sym_fatig + sym_palp).astype(np.int8)

    # Continuous clinical risk score (0-100) from vitals, AD8232, MAX30102, NEWS2, symptoms
    hypoxia_pen = np.clip((97.5 - spo2) * 3.1, 0.0, 38.0)
    bp_pen = np.clip(np.maximum(sbp - 125.0, 0.0) * 0.32 + np.maximum(95.0 - sbp, 0.0) * 0.55, 0.0, 26.0)
    hr_pen = np.clip(np.maximum(hr - 88.0, 0.0) * 0.26 + np.maximum(55.0 - hr, 0.0) * 0.50, 0.0, 20.0)
    temp_pen = np.clip(np.maximum(temp - 37.3, 0.0) * 7.5 + np.maximum(35.8 - temp, 0.0) * 8.0, 0.0, 20.0)
    ecg_pen = np.clip(np.abs(st_dev_mv) * 42.0 + np.maximum(qrs_ms - 105.0, 0.0) * 0.22 + np.maximum(28.0 - hrv_ms, 0.0) * 0.35, 0.0, 22.0)
    sym_pen = sym_chest * 5.5 + sym_sob * 5.0 + sym_fever * 2.5 + sym_dizz * 3.0 + sym_palp * 3.5 + sym_fatig * 1.5
    age_pen = np.clip((age - 45) * 0.14, 0.0, 7.0)

    raw_score = (
        4.0 + hypoxia_pen + bp_pen + hr_pen + temp_pen + ecg_pen + sym_pen + age_pen
        + rng.normal(0.0, 2.2, n_records)
    )
    risk_score = np.clip(raw_score, 1.0, 99.5).astype(np.float32)

    # 5-tier risk categorization: 0=Normal, 1=Low, 2=Moderate, 3=High, 4=Critical
    risk_code = np.where(risk_score >= 72.0, 4,
                np.where(risk_score >= 52.0, 3,
                np.where(risk_score >= 33.0, 2,
                np.where(risk_score >= 18.0, 1, 0)))).astype(np.int8)

    is_high_risk = (risk_code >= 3).astype(np.int8)
    profile_arr = np.array(PROFILE_NAMES, dtype=object)
    risk_label_arr = np.array([RISK_LABELS[i] for i in range(5)], dtype=object)

    patient_ids = np.array([f"PAT-{i:07d}" for i in range(1, n_records + 1)], dtype=object)

    df = pd.DataFrame({
        "patient_id": patient_ids,
        "age": age,
        "gender_code": gender_code,
        "gender": np.where(gender_code == 1, "Male", "Female"),
        "spo2": np.round(spo2, 2),
        "heart_rate": np.round(hr, 1),
        "bp_systolic": np.round(sbp, 1),
        "bp_diastolic": np.round(dbp, 1),
        "body_temp_c": np.round(temp, 2),
        "respiratory_rate": np.round(rr, 1),
        "ad8232_ecg_mv": np.round(ecg_mv, 3),
        "ad8232_hrv_ms": np.round(hrv_ms, 1),
        "ad8232_qrs_ms": np.round(qrs_ms, 1),
        "ad8232_st_dev_mv": np.round(st_dev_mv, 3),
        "max30102_r_ratio": np.round(r_ratio, 4),
        "max30102_pi_pct": np.round(pi_pct, 2),
        "map_mmhg": np.round(map_mmhg, 1),
        "pulse_pressure": np.round(pulse_pressure, 1),
        "shock_index": np.round(shock_index, 3),
        "news2_score": news2,
        "symptom_chest_pain": sym_chest,
        "symptom_shortness_breath": sym_sob,
        "symptom_fever": sym_fever,
        "symptom_dizziness": sym_dizz,
        "symptom_fatigue": sym_fatig,
        "symptom_palpitations": sym_palp,
        "symptom_count": sym_count,
        "risk_score": np.round(risk_score, 2),
        "risk_code": risk_code,
        "risk_category": risk_label_arr[risk_code],
        "is_high_risk": is_high_risk,
        "clinical_profile": profile_arr[profile_idx],
    })

    elapsed = time.time() - t0
    print(f"Generated {len(df):,} patient records in {elapsed:.2f}s")
    return df


def build_dashboard_100_cohort(df: pd.DataFrame, n_patients: int = DASHBOARD_PATIENT_COUNT, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 99)
    quotas = {4: 20, 3: 22, 2: 23, 1: 20, 0: 15}  # Sums to 100 varying patients
    slices = []
    for code, count in quotas.items():
        subset = df[df["risk_code"] == code]
        sampled = subset.sample(n=count, random_state=seed + code)
        slices.append(sampled)

    cohort = pd.concat(slices, ignore_index=True)
    # Assign human-readable patient names & ward/room numbers
    firsts = rng.choice(FIRST_NAMES, size=n_patients, replace=True)
    lasts = rng.choice(LAST_NAMES, size=n_patients, replace=True)
    cohort["patient_name"] = [f"{f} {l.title()}" for f, l in zip(firsts, lasts)]
    cohort["ward_room"] = [
        f"{'ICU' if rc >= 4 else ('HDU' if rc == 3 else ('WARD' if rc == 2 else 'OPD'))}-{101 + i}"
        for i, rc in enumerate(cohort["risk_code"])
    ]
    cohort = cohort.sort_values(by=["risk_score", "news2_score"], ascending=[False, False]).reset_index(drop=True)
    return cohort


def run_generation():
    os.makedirs(os.path.dirname(DATASET_PARQUET_PATH), exist_ok=True)
    df = generate_patient_records(DATASET_SIZE, RANDOM_SEED)
    df.to_parquet(DATASET_PARQUET_PATH, index=False)
    print(f"Saved 1.8M dataset to {DATASET_PARQUET_PATH}")

    cohort_100 = build_dashboard_100_cohort(df, DASHBOARD_PATIENT_COUNT, RANDOM_SEED)
    cohort_100.to_csv(DASHBOARD_COHORT_CSV_PATH, index=False)
    print(f"Saved 100-patient dashboard cohort to {DASHBOARD_COHORT_CSV_PATH}")

    print("\nRisk Category Distribution (1.8M Dataset):")
    print(df["risk_category"].value_counts())
    return df, cohort_100


if __name__ == "__main__":
    run_generation()
