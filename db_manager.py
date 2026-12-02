"""
SQLite Database Manager & 1.8M Record Persister
Manages `database/smart_healthcare.db` storing:
1. `patients`: All 1,800,000 patient records (demographics, vitals, AD8232/MAX30102 telemetry, symptoms, baseline risk)
2. `model_results`: Stored predictions for all 1,800,000 patients across all 7 ML models
3. `model_evaluations`: Performance metrics (Accuracy, F1, ROC-AUC, R2, RMSE, MAE, training times)
4. `dashboard_cohort`: 100 varying patients enriched with predictions, diet plans, and exercise plans
5. `live_predictions_log`: Interactive symptom/vitals predictions submitted via the live dashboard
"""

import os
import sys
import json
import time
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DB_PATH,
    DATASET_PARQUET_PATH,
    METRICS_JSON_PATH,
)
from clinical.recommendations import (
    assess_patient_conditions,
    get_recommended_diet,
    get_recommended_exercise,
)

PREDICTIONS_PARQUET_PATH = os.path.join(os.path.dirname(DATASET_PARQUET_PATH), "predictions_1_8m.parquet")
DASHBOARD_PREDICTIONS_CSV_PATH = os.path.join(os.path.dirname(DATASET_PARQUET_PATH), "dashboard_100_with_predictions.csv")


class SmartHealthDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    def get_connection(self, read_only: bool = False) -> sqlite3.Connection:
        if read_only and os.path.exists(self.db_path):
            uri = f"file:{self.db_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self):
        with self.get_connection() as conn:
            cur = conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;

                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    age INTEGER NOT NULL,
                    gender_code INTEGER NOT NULL,
                    gender TEXT NOT NULL,
                    spo2 REAL NOT NULL,
                    heart_rate REAL NOT NULL,
                    bp_systolic REAL NOT NULL,
                    bp_diastolic REAL NOT NULL,
                    body_temp_c REAL NOT NULL,
                    respiratory_rate REAL NOT NULL,
                    ad8232_ecg_mv REAL NOT NULL,
                    ad8232_hrv_ms REAL NOT NULL,
                    ad8232_qrs_ms REAL NOT NULL,
                    ad8232_st_dev_mv REAL NOT NULL,
                    max30102_r_ratio REAL NOT NULL,
                    max30102_pi_pct REAL NOT NULL,
                    map_mmhg REAL NOT NULL,
                    pulse_pressure REAL NOT NULL,
                    shock_index REAL NOT NULL,
                    news2_score INTEGER NOT NULL,
                    symptom_chest_pain INTEGER NOT NULL,
                    symptom_shortness_breath INTEGER NOT NULL,
                    symptom_fever INTEGER NOT NULL,
                    symptom_dizziness INTEGER NOT NULL,
                    symptom_fatigue INTEGER NOT NULL,
                    symptom_palpitations INTEGER NOT NULL,
                    symptom_count INTEGER NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_code INTEGER NOT NULL,
                    risk_category TEXT NOT NULL,
                    is_high_risk INTEGER NOT NULL,
                    clinical_profile TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_results (
                    patient_id TEXT PRIMARY KEY,
                    lr_risk_score REAL NOT NULL,
                    logreg_risk_code INTEGER NOT NULL,
                    logreg_high_risk_prob REAL NOT NULL,
                    iso_anomaly_flag INTEGER NOT NULL,
                    iso_anomaly_score REAL NOT NULL,
                    hgb_risk_code INTEGER NOT NULL,
                    rf_risk_code INTEGER NOT NULL,
                    dt_risk_code INTEGER NOT NULL,
                    mlp_risk_code INTEGER NOT NULL,
                    ensemble_risk_score REAL NOT NULL,
                    predicted_risk_code INTEGER NOT NULL,
                    predicted_risk_category TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_evaluations (
                    model_name TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    train_samples INTEGER NOT NULL,
                    test_samples INTEGER NOT NULL,
                    accuracy REAL,
                    f1_weighted REAL,
                    precision_weighted REAL,
                    recall_weighted REAL,
                    roc_auc_high_risk REAL,
                    r2_score REAL,
                    rmse REAL,
                    mae REAL,
                    train_time_sec REAL
                );

                CREATE TABLE IF NOT EXISTS dashboard_cohort (
                    patient_id TEXT PRIMARY KEY,
                    patient_name TEXT NOT NULL,
                    ward_room TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    gender TEXT NOT NULL,
                    spo2 REAL NOT NULL,
                    heart_rate REAL NOT NULL,
                    bp_systolic REAL NOT NULL,
                    bp_diastolic REAL NOT NULL,
                    body_temp_c REAL NOT NULL,
                    respiratory_rate REAL NOT NULL,
                    ad8232_ecg_mv REAL NOT NULL,
                    ad8232_hrv_ms REAL NOT NULL,
                    ad8232_qrs_ms REAL NOT NULL,
                    ad8232_st_dev_mv REAL NOT NULL,
                    max30102_r_ratio REAL NOT NULL,
                    max30102_pi_pct REAL NOT NULL,
                    map_mmhg REAL NOT NULL,
                    pulse_pressure REAL NOT NULL,
                    shock_index REAL NOT NULL,
                    news2_score INTEGER NOT NULL,
                    symptom_chest_pain INTEGER NOT NULL,
                    symptom_shortness_breath INTEGER NOT NULL,
                    symptom_fever INTEGER NOT NULL,
                    symptom_dizziness INTEGER NOT NULL,
                    symptom_fatigue INTEGER NOT NULL,
                    symptom_palpitations INTEGER NOT NULL,
                    symptom_count INTEGER NOT NULL,
                    clinical_profile TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    lr_risk_score REAL NOT NULL,
                    logreg_risk_code INTEGER NOT NULL,
                    logreg_high_risk_prob REAL NOT NULL,
                    iso_anomaly_flag INTEGER NOT NULL,
                    iso_anomaly_score REAL NOT NULL,
                    hgb_risk_code INTEGER NOT NULL,
                    rf_risk_code INTEGER NOT NULL,
                    dt_risk_code INTEGER NOT NULL,
                    mlp_risk_code INTEGER NOT NULL,
                    ensemble_risk_score REAL NOT NULL,
                    predicted_risk_code INTEGER NOT NULL,
                    predicted_risk_category TEXT NOT NULL,
                    conditions_summary TEXT NOT NULL,
                    recommended_diet_name TEXT NOT NULL,
                    recommended_exercise_name TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS live_predictions_log (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    patient_label TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    spo2 REAL NOT NULL,
                    heart_rate REAL NOT NULL,
                    bp_systolic REAL NOT NULL,
                    bp_diastolic REAL NOT NULL,
                    body_temp_c REAL NOT NULL,
                    respiratory_rate REAL NOT NULL,
                    symptoms_text TEXT NOT NULL,
                    lr_risk_score REAL NOT NULL,
                    logreg_high_risk_prob REAL NOT NULL,
                    iso_anomaly_flag INTEGER NOT NULL,
                    ensemble_risk_score REAL NOT NULL,
                    predicted_risk_category TEXT NOT NULL,
                    recommended_diet TEXT NOT NULL,
                    recommended_exercise TEXT NOT NULL
                );
                """
            )

    def load_all_from_artifacts(self, chunk_size: int = 100_000):
        t0 = time.time()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        self.init_schema()

        conn = self.get_connection()
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -131072;")  # ~128MB cache for fast bulk load

        # 1. Load 1.8M patients
        print(f"Loading 1.8M patient records from {DATASET_PARQUET_PATH} into SQLite...")
        t_pat = time.time()
        patients_df = pd.read_parquet(DATASET_PARQUET_PATH)
        p_cols = list(patients_df.columns)
        placeholders = ",".join(["?"] * len(p_cols))
        insert_pat_sql = f"INSERT INTO patients ({','.join(p_cols)}) VALUES ({placeholders})"

        total_p = len(patients_df)
        for start in range(0, total_p, chunk_size):
            end = min(start + chunk_size, total_p)
            chunk = patients_df.iloc[start:end]
            conn.executemany(insert_pat_sql, chunk.itertuples(index=False, name=None))
            conn.commit()
        del patients_df
        print(f"  Inserted {total_p:,} patient rows in {time.time() - t_pat:.2f}s")

        # 2. Load 1.8M model_results
        print(f"Loading 1.8M model prediction results from {PREDICTIONS_PARQUET_PATH} into SQLite...")
        t_res = time.time()
        pred_df = pd.read_parquet(PREDICTIONS_PARQUET_PATH)
        r_cols = list(pred_df.columns)
        r_placeholders = ",".join(["?"] * len(r_cols))
        insert_res_sql = f"INSERT INTO model_results ({','.join(r_cols)}) VALUES ({r_placeholders})"

        total_r = len(pred_df)
        for start in range(0, total_r, chunk_size):
            end = min(start + chunk_size, total_r)
            chunk = pred_df.iloc[start:end]
            conn.executemany(insert_res_sql, chunk.itertuples(index=False, name=None))
            conn.commit()
        del pred_df
        print(f"  Inserted {total_r:,} model_results rows in {time.time() - t_res:.2f}s")

        # 3. Load 7 model evaluations
        with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        for ev in metrics["evaluations"]:
            conn.execute(
                """
                INSERT INTO model_evaluations (
                    model_name, task_type, train_samples, test_samples,
                    accuracy, f1_weighted, precision_weighted, recall_weighted,
                    roc_auc_high_risk, r2_score, rmse, mae, train_time_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev["model_name"],
                    ev["task_type"],
                    ev["train_samples"],
                    ev["test_samples"],
                    ev.get("accuracy"),
                    ev.get("f1_weighted"),
                    ev.get("precision_weighted"),
                    ev.get("recall_weighted"),
                    ev.get("roc_auc_high_risk"),
                    ev.get("r2_score"),
                    ev.get("rmse"),
                    ev.get("mae"),
                    ev.get("train_time_sec"),
                ),
            )
        conn.commit()

        # 4. Load 100-patient dashboard cohort enriched with clinical recommendations
        cohort_df = pd.read_csv(DASHBOARD_PREDICTIONS_CSV_PATH)
        for row in cohort_df.to_dict(orient="records"):
            conds = assess_patient_conditions(row)
            diet = get_recommended_diet(row)
            ex = get_recommended_exercise(row, row["predicted_risk_category"])
            conn.execute(
                """
                INSERT INTO dashboard_cohort (
                    patient_id, patient_name, ward_room, age, gender,
                    spo2, heart_rate, bp_systolic, bp_diastolic, body_temp_c, respiratory_rate,
                    ad8232_ecg_mv, ad8232_hrv_ms, ad8232_qrs_ms, ad8232_st_dev_mv,
                    max30102_r_ratio, max30102_pi_pct, map_mmhg, pulse_pressure, shock_index, news2_score,
                    symptom_chest_pain, symptom_shortness_breath, symptom_fever,
                    symptom_dizziness, symptom_fatigue, symptom_palpitations, symptom_count,
                    clinical_profile, risk_score, risk_category,
                    lr_risk_score, logreg_risk_code, logreg_high_risk_prob,
                    iso_anomaly_flag, iso_anomaly_score,
                    hgb_risk_code, rf_risk_code, dt_risk_code, mlp_risk_code,
                    ensemble_risk_score, predicted_risk_code, predicted_risk_category,
                    conditions_summary, recommended_diet_name, recommended_exercise_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["patient_id"], row["patient_name"], row["ward_room"], int(row["age"]), row["gender"],
                    float(row["spo2"]), float(row["heart_rate"]), float(row["bp_systolic"]), float(row["bp_diastolic"]),
                    float(row["body_temp_c"]), float(row["respiratory_rate"]),
                    float(row["ad8232_ecg_mv"]), float(row["ad8232_hrv_ms"]), float(row["ad8232_qrs_ms"]), float(row["ad8232_st_dev_mv"]),
                    float(row["max30102_r_ratio"]), float(row["max30102_pi_pct"]), float(row["map_mmhg"]),
                    float(row["pulse_pressure"]), float(row["shock_index"]), int(row["news2_score"]),
                    int(row["symptom_chest_pain"]), int(row["symptom_shortness_breath"]), int(row["symptom_fever"]),
                    int(row["symptom_dizziness"]), int(row["symptom_fatigue"]), int(row["symptom_palpitations"]), int(row["symptom_count"]),
                    row["clinical_profile"], float(row["risk_score"]), row["risk_category"],
                    float(row["lr_risk_score"]), int(row["logreg_risk_code"]), float(row["logreg_high_risk_prob"]),
                    int(row["iso_anomaly_flag"]), float(row["iso_anomaly_score"]),
                    int(row["hgb_risk_code"]), int(row["rf_risk_code"]), int(row["dt_risk_code"]), int(row["mlp_risk_code"]),
                    float(row["ensemble_risk_score"]), int(row["predicted_risk_code"]), row["predicted_risk_category"],
                    "; ".join(conds), diet["plan_name"], ex["protocol_name"],
                ),
            )
        conn.commit()

        # 5. Create high-speed indexes
        print("Building database indexes for instant querying across 1.8M rows...")
        t_idx = time.time()
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_patients_risk ON patients(risk_score DESC);
            CREATE INDEX IF NOT EXISTS idx_patients_cat ON patients(risk_category);
            CREATE INDEX IF NOT EXISTS idx_patients_profile ON patients(clinical_profile);
            CREATE INDEX IF NOT EXISTS idx_results_ens ON model_results(ensemble_risk_score DESC);
            CREATE INDEX IF NOT EXISTS idx_results_cat ON model_results(predicted_risk_category);
            CREATE INDEX IF NOT EXISTS idx_results_anom ON model_results(iso_anomaly_flag, iso_anomaly_score DESC);
            """
        )
        conn.commit()
        conn.close()
        print(f"Database indexes built in {time.time() - t_idx:.2f}s. Total DB load time: {time.time() - t0:.2f}s")

    # ---------------- Accessor & Query Helpers ----------------

    def get_database_summary(self) -> Dict[str, Any]:
        with self.get_connection(read_only=True) as conn:
            total_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            total_results = conn.execute("SELECT COUNT(*) FROM model_results").fetchone()[0]
            anomalies = conn.execute("SELECT COUNT(*) FROM model_results WHERE iso_anomaly_flag = 1").fetchone()[0]
            dashboard_cnt = conn.execute("SELECT COUNT(*) FROM dashboard_cohort").fetchone()[0]
            cat_rows = conn.execute(
                "SELECT predicted_risk_category, COUNT(*) AS cnt FROM model_results GROUP BY predicted_risk_category"
            ).fetchall()
            avg_row = conn.execute(
                "SELECT ROUND(AVG(spo2),2), ROUND(AVG(heart_rate),1), ROUND(AVG(bp_systolic),1), ROUND(AVG(body_temp_c),2) FROM patients"
            ).fetchone()
        return {
            "total_patients": total_patients,
            "total_model_results": total_results,
            "total_anomalies": anomalies,
            "dashboard_cohort_count": dashboard_cnt,
            "category_counts": {r[0]: r[1] for r in cat_rows},
            "avg_spo2": avg_row[0],
            "avg_hr": avg_row[1],
            "avg_sbp": avg_row[2],
            "avg_temp_c": avg_row[3],
        }

    def get_model_evaluations(self) -> pd.DataFrame:
        with self.get_connection(read_only=True) as conn:
            return pd.read_sql_query("SELECT * FROM model_evaluations", conn)

    def get_dashboard_cohort(self) -> pd.DataFrame:
        with self.get_connection(read_only=True) as conn:
            return pd.read_sql_query(
                "SELECT * FROM dashboard_cohort ORDER BY ensemble_risk_score DESC, news2_score DESC",
                conn,
            )

    def get_patient_record(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self.get_connection(read_only=True) as conn:
            row = conn.execute(
                """
                SELECT p.*, m.lr_risk_score, m.logreg_risk_code, m.logreg_high_risk_prob,
                       m.iso_anomaly_flag, m.iso_anomaly_score,
                       m.hgb_risk_code, m.rf_risk_code, m.dt_risk_code, m.mlp_risk_code,
                       m.ensemble_risk_score, m.predicted_risk_code, m.predicted_risk_category
                FROM patients p
                JOIN model_results m ON p.patient_id = m.patient_id
                WHERE p.patient_id = ?
                """,
                (patient_id.strip().upper(),),
            ).fetchone()
            return dict(row) if row else None

    def query_joined_records(
        self,
        risk_category: Optional[str] = None,
        only_anomalies: bool = False,
        min_spo2: Optional[float] = None,
        max_spo2: Optional[float] = None,
        min_sbp: Optional[float] = None,
        sort_desc: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> pd.DataFrame:
        clauses = []
        params: List[Any] = []
        if risk_category and risk_category != "All":
            clauses.append("m.predicted_risk_category = ?")
            params.append(risk_category)
        if only_anomalies:
            clauses.append("m.iso_anomaly_flag = 1")
        if min_spo2 is not None:
            clauses.append("p.spo2 >= ?")
            params.append(min_spo2)
        if max_spo2 is not None:
            clauses.append("p.spo2 <= ?")
            params.append(max_spo2)
        if min_sbp is not None:
            clauses.append("p.bp_systolic >= ?")
            params.append(min_sbp)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_dir = "DESC" if sort_desc else "ASC"

        sql = f"""
            SELECT p.patient_id, p.age, p.gender, p.spo2, p.heart_rate,
                   p.bp_systolic, p.bp_diastolic, p.body_temp_c, p.respiratory_rate,
                   p.ad8232_hrv_ms, p.ad8232_st_dev_mv, p.max30102_r_ratio, p.news2_score,
                   p.symptom_count, p.clinical_profile,
                   m.lr_risk_score, m.logreg_high_risk_prob, m.iso_anomaly_flag, m.iso_anomaly_score,
                   m.hgb_risk_code, m.rf_risk_code, m.dt_risk_code, m.mlp_risk_code,
                   m.ensemble_risk_score, m.predicted_risk_category
            FROM model_results m
            JOIN patients p ON p.patient_id = m.patient_id
            {where_sql}
            ORDER BY m.ensemble_risk_score {order_dir}
            LIMIT ? OFFSET ?
        """
        params.extend([int(limit), int(offset)])
        with self.get_connection(read_only=True) as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def run_readonly_sql(self, sql_query: str, max_rows: int = 200) -> pd.DataFrame:
        cleaned = sql_query.strip().lstrip("(")
        upper = cleaned.upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH") or upper.startswith("PRAGMA")):
            raise ValueError("Only read-only SELECT / WITH / PRAGMA queries are allowed.")
        forbidden = ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE ", "ATTACH ", "DETACH "]
        if any(tok in upper for tok in forbidden):
            raise ValueError("Write or DDL statements are not permitted in the accessor.")
        with self.get_connection(read_only=True) as conn:
            df = pd.read_sql_query(sql_query, conn)
        return df.head(max_rows)

    def log_live_prediction(self, entry: Dict[str, Any]):
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO live_predictions_log (
                    created_at, patient_label, age, spo2, heart_rate,
                    bp_systolic, bp_diastolic, body_temp_c, respiratory_rate,
                    symptoms_text, lr_risk_score, logreg_high_risk_prob,
                    iso_anomaly_flag, ensemble_risk_score, predicted_risk_category,
                    recommended_diet, recommended_exercise
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    entry["patient_label"],
                    int(entry["age"]),
                    float(entry["spo2"]),
                    float(entry["heart_rate"]),
                    float(entry["bp_systolic"]),
                    float(entry["bp_diastolic"]),
                    float(entry["body_temp_c"]),
                    float(entry["respiratory_rate"]),
                    entry["symptoms_text"],
                    float(entry["lr_risk_score"]),
                    float(entry["logreg_high_risk_prob"]),
                    int(entry["iso_anomaly_flag"]),
                    float(entry["ensemble_risk_score"]),
                    entry["predicted_risk_category"],
                    entry["recommended_diet"],
                    entry["recommended_exercise"],
                ),
            )
            conn.commit()

    def get_live_predictions_log(self, limit: int = 50) -> pd.DataFrame:
        with self.get_connection(read_only=True) as conn:
            return pd.read_sql_query(
                "SELECT * FROM live_predictions_log ORDER BY log_id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )
