"""
Smart Healthcare Database Accessor (CLI + Interactive Viewer)
Gives you instant access to inspect any of the 1,800,000 patient records
and all 7 ML model results stored in `database/smart_healthcare.db`.

Usage examples:
  python db_accessor.py                        # Interactive menu mode
  python db_accessor.py --summary              # Dataset & risk breakdown across 1.8M rows
  python db_accessor.py --models               # Model evaluation metrics (all 7 models)
  python db_accessor.py --patient PAT-0000042  # Inspect a single patient + 7 model outputs
  python db_accessor.py --top-risk 25          # Top 25 highest-risk patients from 1.8M DB
  python db_accessor.py --anomalies 20         # Top 20 Isolation Forest anomalies
  python db_accessor.py --risk "Critical Risk" --limit 25 --export critical_sample.csv
  python db_accessor.py --sql "SELECT clinical_profile, COUNT(*) cnt, ROUND(AVG(spo2),2) avg_o2 FROM patients GROUP BY clinical_profile"
"""

import os
import sys
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from database.db_manager import SmartHealthDB
from config import RISK_LABELS

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)


def print_summary(db: SmartHealthDB):
    s = db.get_database_summary()
    print("\n=== SMART HEALTHCARE DATABASE SUMMARY ===")
    print(f"Database Path       : {db.db_path}")
    print(f"Total Patients      : {s['total_patients']:,}")
    print(f"Total Model Results : {s['total_model_results']:,}")
    print(f"Isolation Anomalies : {s['total_anomalies']:,}")
    print(f"Dashboard Cohort    : {s['dashboard_cohort_count']:,} varying patients")
    print(f"Cohort Averages     : SpO2={s['avg_spo2']}% | HR={s['avg_hr']} BPM | SBP={s['avg_sbp']} mmHg | Temp={s['avg_temp_c']} C")
    print("\nRisk Distribution (1.8M Stored Predictions):")
    for cat, cnt in sorted(s["category_counts"].items(), key=lambda kv: kv[1], reverse=True):
        pct = 100.0 * cnt / max(s["total_model_results"], 1)
        print(f"  - {cat:<15}: {cnt:>10,} ({pct:5.2f}%)")


def print_models(db: SmartHealthDB):
    df = db.get_model_evaluations()
    print("\n=== TRAINED ML MODEL EVALUATIONS (1,800,000 PATIENTS) ===")
    print(df.to_string(index=False))


def print_patient(db: SmartHealthDB, patient_id: str):
    rec = db.get_patient_record(patient_id)
    if not rec:
        print(f"\nPatient ID '{patient_id}' not found in 1.8M database.")
        return
    print(f"\n=== PATIENT RECORD & STORED ML RESULTS: {rec['patient_id']} ===")
    print(f"Demographics  : Age {rec['age']} | {rec['gender']} | Profile: {rec['clinical_profile']}")
    print(f"Vitals        : SpO2={rec['spo2']:.2f}% | HR={rec['heart_rate']:.1f} BPM | BP={rec['bp_systolic']:.1f}/{rec['bp_diastolic']:.1f} mmHg | Temp={rec['body_temp_c']:.2f} C | RR={rec['respiratory_rate']:.1f}/min")
    print(f"AD8232 ECG    : Peak={rec['ad8232_ecg_mv']:.3f} mV | HRV={rec['ad8232_hrv_ms']:.1f} ms | QRS={rec['ad8232_qrs_ms']:.1f} ms | ST={rec['ad8232_st_dev_mv']:.3f} mV")
    print(f"MAX30102 PPG  : R-Ratio={rec['max30102_r_ratio']:.4f} | Perfusion Index={rec['max30102_pi_pct']:.2f}%")
    print(f"Clinical      : MAP={rec['map_mmhg']:.1f} mmHg | ShockIdx={rec['shock_index']:.3f} | NEWS2={rec['news2_score']} | Symptoms={rec['symptom_count']}")
    print("--- Stored Predictions Across All 7 Models ---")
    print(f"  Linear Regression Risk Score : {rec['lr_risk_score']:.2f}/100")
    print(f"  Logistic Regression Tier     : {RISK_LABELS.get(rec['logreg_risk_code'])} (High-Risk Prob: {rec['logreg_high_risk_prob']*100:.1f}%)")
    print(f"  Isolation Forest Anomaly     : {'YES (ANOMALY)' if rec['iso_anomaly_flag'] else 'No (Normal)'} (Score: {rec['iso_anomaly_score']:.4f})")
    print(f"  HistGradientBoosting Tier    : {RISK_LABELS.get(rec['hgb_risk_code'])}")
    print(f"  Random Forest Tier           : {RISK_LABELS.get(rec['rf_risk_code'])}")
    print(f"  Decision Tree Tier           : {RISK_LABELS.get(rec['dt_risk_code'])}")
    print(f"  MLP Neural Net Tier          : {RISK_LABELS.get(rec['mlp_risk_code'])}")
    print(f"  FINAL ENSEMBLE RISK          : {rec['ensemble_risk_score']:.2f}/100 -> {rec['predicted_risk_category']}")


def interactive_loop(db: SmartHealthDB):
    print_summary(db)
    while True:
        print("\n--- Database Accessor Menu ---")
        print("1. View 1.8M Database Summary")
        print("2. View All 7 Model Evaluation Metrics")
        print("3. Lookup Patient by ID (e.g. PAT-0000001 to PAT-1800000)")
        print("4. View Top High-Risk Patients (Sorted High -> Low)")
        print("5. View Isolation Forest Anomalies")
        print("6. View 100-Patient Dashboard Cohort")
        print("7. Run Custom Read-Only SQL Query")
        print("0. Exit")
        choice = input("Select option [0-7]: ").strip()

        if choice == "0":
            break
        elif choice == "1":
            print_summary(db)
        elif choice == "2":
            print_models(db)
        elif choice == "3":
            pid = input("Enter Patient ID (e.g. PAT-0000042): ").strip()
            print_patient(db, pid)
        elif choice == "4":
            n = int(input("How many top high-risk rows? [default 15]: ").strip() or "15")
            df = db.query_joined_records(sort_desc=True, limit=n)
            print(df.to_string(index=False))
        elif choice == "5":
            n = int(input("How many anomalies? [default 15]: ").strip() or "15")
            df = db.query_joined_records(only_anomalies=True, sort_desc=True, limit=n)
            print(df.to_string(index=False))
        elif choice == "6":
            df = db.get_dashboard_cohort()
            print(df[["patient_id", "patient_name", "ward_room", "spo2", "heart_rate", "bp_systolic", "body_temp_c", "ensemble_risk_score", "predicted_risk_category", "recommended_diet_name"]].head(25).to_string(index=False))
            print(f"(Showing top 25 of {len(df)} dashboard cohort entries sorted High -> Low)")
        elif choice == "7":
            sql = input("Enter SQL (SELECT/WITH/PRAGMA): ").strip()
            try:
                res = db.run_readonly_sql(sql, max_rows=50)
                print(res.to_string(index=False))
            except Exception as exc:
                print(f"Query Error: {exc}")
        else:
            print("Invalid choice.")


def main():
    parser = argparse.ArgumentParser(description="Access 1.8M IoT Patient Records & Stored ML Results")
    parser.add_argument("--summary", action="store_true", help="Show database summary")
    parser.add_argument("--models", action="store_true", help="Show 7 trained model evaluations")
    parser.add_argument("--patient", type=str, help="Inspect specific patient_id (e.g. PAT-0000100)")
    parser.add_argument("--top-risk", type=int, help="Show top N highest-risk patients")
    parser.add_argument("--anomalies", type=int, help="Show top N Isolation Forest anomalies")
    parser.add_argument("--risk", type=str, default="All", help="Filter by predicted_risk_category")
    parser.add_argument("--limit", type=int, default=25, help="Row limit for queries")
    parser.add_argument("--offset", type=int, default=0, help="Row offset for pagination")
    parser.add_argument("--sql", type=str, help="Run read-only SQL query")
    parser.add_argument("--export", type=str, help="Optional CSV export path for query output")
    args = parser.parse_args()

    db = SmartHealthDB()
    if not os.path.exists(db.db_path):
        print(f"Database not found at {db.db_path}. Run the pipeline first.")
        sys.exit(1)

    has_flag = any([args.summary, args.models, args.patient, args.top_risk, args.anomalies, args.sql, args.risk != "All"])
    if not has_flag:
        interactive_loop(db)
        return

    out_df = None
    if args.summary:
        print_summary(db)
    if args.models:
        print_models(db)
    if args.patient:
        print_patient(db, args.patient)
    if args.top_risk:
        out_df = db.query_joined_records(risk_category=args.risk, sort_desc=True, limit=args.top_risk, offset=args.offset)
        print(f"\n=== TOP {len(out_df)} HIGH-RISK RECORDS ===")
        print(out_df.to_string(index=False))
    elif args.anomalies:
        out_df = db.query_joined_records(risk_category=args.risk, only_anomalies=True, sort_desc=True, limit=args.anomalies, offset=args.offset)
        print(f"\n=== TOP {len(out_df)} ISOLATION FOREST ANOMALIES ===")
        print(out_df.to_string(index=False))
    elif args.risk != "All":
        out_df = db.query_joined_records(risk_category=args.risk, sort_desc=True, limit=args.limit, offset=args.offset)
        print(f"\n=== FILTERED RECORDS ({args.risk}) ===")
        print(out_df.to_string(index=False))
    if args.sql:
        out_df = db.run_readonly_sql(args.sql, max_rows=args.limit)
        print("\n=== CUSTOM SQL RESULT ===")
        print(out_df.to_string(index=False))

    if args.export and out_df is not None:
        out_df.to_csv(args.export, index=False)
        print(f"\nExported {len(out_df)} rows to {args.export}")


if __name__ == "__main__":
    main()
