"""
End-to-End Orchestrator for IoT Smart Healthcare System
Runs the complete pipeline:
1. Generate 1,800,000 patient records (AD8232 + MAX30102 + Vitals + Symptoms) + 100-patient cohort
2. Train 7 ML models (Linear Regression, Logistic Regression, Isolation Forest,
   HistGradientBoosting, Random Forest, Decision Tree, MLP Neural Network) on 1.8M rows
3. Persist 1.8M patient records, 1.8M ML results, model metrics, and 100-patient cohort into SQLite
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline.generate_dataset import run_generation
from pipeline.train_models import train_all_models
from database.db_manager import SmartHealthDB


def main():
    t0 = time.time()
    print("=== STEP 1/3: Generating 1,800,000-Patient Dataset & 100-Patient Cohort ===")
    run_generation()

    print("\n=== STEP 2/3: Training 7 ML Models on 1,800,000 Patient Records ===")
    train_all_models()

    print("\n=== STEP 3/3: Loading 1.8M Records & Results into SQLite Database ===")
    db = SmartHealthDB()
    db.load_all_from_artifacts()

    summary = db.get_database_summary()
    print("\n=== PIPELINE COMPLETE ===")
    print(f"Total Time      : {time.time() - t0:.2f}s")
    print(f"Patients in DB  : {summary['total_patients']:,}")
    print(f"Results in DB   : {summary['total_model_results']:,}")
    print(f"Dashboard Cohort: {summary['dashboard_cohort_count']:,} patients")
    print(f"Database Path   : {db.db_path}")


if __name__ == "__main__":
    main()
