import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sensors.ad8232_ecg import AD8232Sensor
from sensors.max30102_ppg import MAX30102Sensor
from clinical.recommendations import assess_patient_conditions, get_recommended_diet, get_recommended_exercise
from database.db_manager import SmartHealthDB
from models.inference import LiveRiskPredictor


def verify_all():
    # 1. Verify AD8232 & MAX30102 Sensor DSP
    ecg = AD8232Sensor().synthesize_ecg_waveform(heart_rate_bpm=88, hrv_ms=35, qrs_ms=95, st_dev_mv=0.05)
    assert len(ecg["filtered_ecg_mv"]) == 1500, "Expected 6s @ 250Hz"
    assert ecg["measured_hr_bpm"] > 40

    ppg = MAX30102Sensor().synthesize_ppg_waveform(heart_rate_bpm=88, target_spo2=96.5, perfusion_index_pct=2.2)
    assert len(ppg["ir_ac"]) == 600, "Expected 6s @ 100Hz"
    assert 0.35 <= ppg["r_ratio"] <= 1.90
    print("[OK] AD8232 ECG & MAX30102 PPG sensor simulations passed.")

    # 2. Verify SQLite 1.8M Database & Accessor Queries
    db = SmartHealthDB()
    summary = db.get_database_summary()
    assert summary["total_patients"] == 1_800_000, f"Expected 1,800,000 patients, got {summary['total_patients']}"
    assert summary["total_model_results"] == 1_800_000, f"Expected 1,800,000 results, got {summary['total_model_results']}"
    assert summary["dashboard_cohort_count"] == 100, f"Expected 100 dashboard patients, got {summary['dashboard_cohort_count']}"

    evals = db.get_model_evaluations()
    assert len(evals) == 7, f"Expected 7 trained models, got {len(evals)}"

    cohort = db.get_dashboard_cohort()
    assert len(cohort) == 100
    assert cohort["ensemble_risk_score"].iloc[0] >= cohort["ensemble_risk_score"].iloc[-1], "Cohort must sort High -> Low"

    rec = db.get_patient_record("PAT-0000042")
    assert rec is not None and rec["patient_id"] == "PAT-0000042"
    print(f"[OK] SQLite DB verified: {summary['total_patients']:,} patients, {summary['total_model_results']:,} results, {len(evals)} models, 100 dashboard entries.")

    # 3. Verify Live 7-Model Predictor + Diet & Exercise
    predictor = LiveRiskPredictor()
    pred = predictor.predict({
        "age": 65,
        "gender": "Male",
        "spo2": 86.0,
        "heart_rate": 122,
        "bp_systolic": 182,
        "bp_diastolic": 112,
        "body_temp_c": 38.6,
        "respiratory_rate": 26,
        "symptom_chest_pain": 1,
        "symptom_shortness_breath": 1,
        "symptom_fever": 1,
    })
    assert pred["predicted_risk_category"] in ("High Risk", "Critical Risk")
    assert pred["recommended_diet"]["plan_name"]
    assert pred["recommended_exercise"]["protocol_name"]
    print(f"[OK] Live 7-Model Predictor verified: Risk={pred['ensemble_risk_score']}/100 ({pred['predicted_risk_category']}), Diet={pred['recommended_diet']['plan_name']}, Exercise={pred['recommended_exercise']['protocol_name']}")


if __name__ == "__main__":
    verify_all()
