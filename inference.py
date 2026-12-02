"""
Live 7-Model Inference Engine for Interactive Symptom & Vitals Risk Prediction
Loads the trained models (Linear Regression, Logistic Regression, Isolation Forest,
HistGradientBoosting, Random Forest, Decision Tree, MLP Neural Network) and runs
real-time prediction for any user-entered vitals, AD8232/MAX30102 readings, and symptoms.
"""

import os
import sys
import joblib
import numpy as np
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_DIR, FEATURE_COLUMNS, RISK_LABELS
from sensors.max30102_ppg import MAX30102Sensor
from clinical.recommendations import (
    compute_news2_scalar,
    assess_patient_conditions,
    get_recommended_diet,
    get_recommended_exercise,
)


class LiveRiskPredictor:
    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        self.lin_reg = joblib.load(os.path.join(models_dir, "linear_regression.pkl"))
        self.log_reg = joblib.load(os.path.join(models_dir, "logistic_regression.pkl"))
        self.iso_forest = joblib.load(os.path.join(models_dir, "isolation_forest.pkl"))
        self.hgb_clf = joblib.load(os.path.join(models_dir, "hist_gradient_boosting.pkl"))
        self.rf_clf = joblib.load(os.path.join(models_dir, "random_forest.pkl"))
        self.dt_clf = joblib.load(os.path.join(models_dir, "decision_tree.pkl"))
        self.mlp_clf = joblib.load(os.path.join(models_dir, "mlp_classifier.pkl"))

    def predict(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        spo2 = float(inputs["spo2"])
        hr = float(inputs["heart_rate"])
        sbp = float(inputs["bp_systolic"])
        dbp = float(inputs["bp_diastolic"])
        temp = float(inputs["body_temp_c"])
        rr = float(inputs["respiratory_rate"])
        age = int(inputs["age"])
        gender_code = 1 if inputs.get("gender", "Male") == "Male" else 0

        # AD8232 & MAX30102 inputs (auto-derived physiologically if omitted)
        ecg_mv = float(inputs.get("ad8232_ecg_mv", 1.12))
        hrv_ms = float(inputs.get("ad8232_hrv_ms", 40.0))
        qrs_ms = float(inputs.get("ad8232_qrs_ms", 92.0))
        st_dev_mv = float(inputs.get("ad8232_st_dev_mv", 0.0))
        r_ratio = float(inputs.get("max30102_r_ratio", MAX30102Sensor.spo2_to_r_ratio(spo2)))
        pi_pct = float(inputs.get("max30102_pi_pct", 2.4))

        pulse_pressure = max(10.0, sbp - dbp)
        map_mmhg = dbp + pulse_pressure / 3.0
        shock_index = hr / max(sbp, 1.0)
        news2 = compute_news2_scalar(spo2, hr, sbp, temp, rr)

        s_chest = int(inputs.get("symptom_chest_pain", 0))
        s_sob = int(inputs.get("symptom_shortness_breath", 0))
        s_fever = int(inputs.get("symptom_fever", 0))
        s_dizz = int(inputs.get("symptom_dizziness", 0))
        s_fatig = int(inputs.get("symptom_fatigue", 0))
        s_palp = int(inputs.get("symptom_palpitations", 0))
        s_cnt = s_chest + s_sob + s_fever + s_dizz + s_fatig + s_palp

        feature_map = {
            "age": age,
            "gender_code": gender_code,
            "spo2": spo2,
            "heart_rate": hr,
            "bp_systolic": sbp,
            "bp_diastolic": dbp,
            "body_temp_c": temp,
            "respiratory_rate": rr,
            "ad8232_ecg_mv": ecg_mv,
            "ad8232_hrv_ms": hrv_ms,
            "ad8232_qrs_ms": qrs_ms,
            "ad8232_st_dev_mv": st_dev_mv,
            "max30102_r_ratio": r_ratio,
            "max30102_pi_pct": pi_pct,
            "map_mmhg": map_mmhg,
            "pulse_pressure": pulse_pressure,
            "shock_index": shock_index,
            "news2_score": news2,
            "symptom_chest_pain": s_chest,
            "symptom_shortness_breath": s_sob,
            "symptom_fever": s_fever,
            "symptom_dizziness": s_dizz,
            "symptom_fatigue": s_fatig,
            "symptom_palpitations": s_palp,
            "symptom_count": s_cnt,
        }

        row_vec = np.array([[feature_map[c] for c in FEATURE_COLUMNS]], dtype=np.float32)
        row_sc = self.scaler.transform(row_vec).astype(np.float32)

        tier_centers = np.array([10.0, 25.0, 42.0, 62.0, 84.0], dtype=np.float32)

        lr_score = float(np.clip(self.lin_reg.predict(row_sc)[0], 0.0, 100.0))
        log_proba = self.log_reg.predict_proba(row_sc)[0]
        log_code = int(np.argmax(log_proba))
        log_high_prob = float(log_proba[3] + log_proba[4])

        iso_flag = int(self.iso_forest.predict(row_sc)[0] == -1)
        iso_score = float(-self.iso_forest.score_samples(row_sc)[0])

        hgb_proba = self.hgb_clf.predict_proba(row_vec)[0]
        hgb_code = int(np.argmax(hgb_proba))
        rf_code = int(self.rf_clf.predict(row_vec)[0])
        dt_code = int(self.dt_clf.predict(row_vec)[0])
        mlp_proba = self.mlp_clf.predict_proba(row_sc)[0]
        mlp_code = int(np.argmax(mlp_proba))

        hgb_exp = float(hgb_proba @ tier_centers)
        mlp_exp = float(mlp_proba @ tier_centers)
        ensemble_score = float(np.clip(0.35 * lr_score + 0.40 * hgb_exp + 0.25 * mlp_exp, 0.0, 100.0))

        pred_code = (
            4 if ensemble_score >= 72.0 else
            3 if ensemble_score >= 52.0 else
            2 if ensemble_score >= 33.0 else
            1 if ensemble_score >= 18.0 else 0
        )
        pred_category = RISK_LABELS[pred_code]

        enriched = {**feature_map, "gender": inputs.get("gender", "Male")}
        conditions = assess_patient_conditions(enriched)
        diet = get_recommended_diet(enriched)
        exercise = get_recommended_exercise(enriched, pred_category)

        return {
            "features": enriched,
            "lr_risk_score": round(lr_score, 2),
            "logreg_risk_code": log_code,
            "logreg_risk_label": RISK_LABELS[log_code],
            "logreg_high_risk_prob": round(log_high_prob, 4),
            "iso_anomaly_flag": iso_flag,
            "iso_anomaly_score": round(iso_score, 4),
            "hgb_risk_code": hgb_code,
            "hgb_risk_label": RISK_LABELS[hgb_code],
            "rf_risk_code": rf_code,
            "rf_risk_label": RISK_LABELS[rf_code],
            "dt_risk_code": dt_code,
            "dt_risk_label": RISK_LABELS[dt_code],
            "mlp_risk_code": mlp_code,
            "mlp_risk_label": RISK_LABELS[mlp_code],
            "ensemble_risk_score": round(ensemble_score, 2),
            "predicted_risk_code": pred_code,
            "predicted_risk_category": pred_category,
            "conditions": conditions,
            "recommended_diet": diet,
            "recommended_exercise": exercise,
        }
