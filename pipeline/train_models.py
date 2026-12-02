"""
7-Model Machine Learning Training & Inference Pipeline (1.8M Patients)
Trains and evaluates 7 complementary models on the 1,800,000-patient IoT dataset:
1. Linear Regression (continuous risk_score regression)
2. Logistic Regression (multi-class + high-risk probability classification)
3. Isolation Forest (unsupervised physiological & sensor anomaly detection)
4. Histogram Gradient Boosting Classifier (large-scale boosted trees)
5. Random Forest Classifier (bagged ensemble + feature importances)
6. Decision Tree Classifier (interpretable clinical decision rules)
7. MLP Neural Network Classifier (deep multi-layer perceptron)

"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    IsolationForest,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_PARQUET_PATH,
    DASHBOARD_COHORT_CSV_PATH,
    DATA_DIR,
    MODELS_DIR,
    METRICS_JSON_PATH,
    FEATURE_COLUMNS,
    RISK_LABELS,
    RANDOM_SEED,
)


PREDICTIONS_PARQUET_PATH = os.path.join(DATA_DIR, "predictions_1_8m.parquet")
DASHBOARD_PREDICTIONS_CSV_PATH = os.path.join(DATA_DIR, "dashboard_100_with_predictions.csv")


def _classification_metrics(y_true, y_pred, y_prob_high=None, y_true_high=None) -> dict:
    res = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }
    if y_prob_high is not None and y_true_high is not None:
        res["roc_auc_high_risk"] = round(float(roc_auc_score(y_true_high, y_prob_high)), 4)
    return res


def train_all_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    t_total = time.time()

    print(f"Loading 1.8M dataset from {DATASET_PARQUET_PATH}...")
    df = pd.read_parquet(DATASET_PARQUET_PATH)
    n_total = len(df)
    print(f"Loaded {n_total:,} patient records with {len(FEATURE_COLUMNS)} model features.")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_score = df["risk_score"].to_numpy(dtype=np.float32)
    y_class = df["risk_code"].to_numpy(dtype=np.int8)
    y_high = df["is_high_risk"].to_numpy(dtype=np.int8)

    # Stratified 80/20 split -> 1,440,000 train / 360,000 test
    idx = np.arange(n_total)
    idx_train, idx_test = train_test_split(
        idx, test_size=0.20, random_state=RANDOM_SEED, stratify=y_class
    )
    X_train, X_test = X[idx_train], X[idx_test]
    y_score_train, y_score_test = y_score[idx_train], y_score[idx_test]
    y_class_train, y_class_test = y_class[idx_train], y_class[idx_test]
    y_high_train, y_high_test = y_high[idx_train], y_high[idx_test]

    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    # Fit StandardScaler on training split
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_test_sc = scaler.transform(X_test).astype(np.float32)

    evaluations = []

    # 1. Linear Regression (Continuous Risk Score 0-100)
    print("[1/7] Training Linear Regression...", flush=True)
    t0 = time.time()
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_sc, y_score_train)
    lr_pred_test = np.clip(lin_reg.predict(X_test_sc), 0.0, 100.0)
    lr_r2 = r2_score(y_score_test, lr_pred_test)
    lr_rmse = float(np.sqrt(mean_squared_error(y_score_test, lr_pred_test)))
    lr_mae = float(mean_absolute_error(y_score_test, lr_pred_test))
    lr_class_test = np.where(lr_pred_test >= 72.0, 4,
                    np.where(lr_pred_test >= 52.0, 3,
                    np.where(lr_pred_test >= 33.0, 2,
                    np.where(lr_pred_test >= 18.0, 1, 0))))
    lr_cls_acc = accuracy_score(y_class_test, lr_class_test)
    t_lr = time.time() - t0
    evaluations.append({
        "model_name": "Linear Regression",
        "task_type": "Regression (Risk Score 0-100)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(lr_cls_acc), 4),
        "f1_weighted": round(float(f1_score(y_class_test, lr_class_test, average="weighted")), 4),
        "precision_weighted": round(float(precision_score(y_class_test, lr_class_test, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_class_test, lr_class_test, average="weighted", zero_division=0)), 4),
        "roc_auc_high_risk": None,
        "r2_score": round(float(lr_r2), 4),
        "rmse": round(lr_rmse, 4),
        "mae": round(lr_mae, 4),
        "train_time_sec": round(t_lr, 2),
    })
    print(f"    R2={lr_r2:.4f}, RMSE={lr_rmse:.3f}, MAE={lr_mae:.3f}, Tier-Acc={lr_cls_acc:.4f} ({t_lr:.1f}s)")

    # 2. Logistic Regression (Multi-Class + High-Risk Probability)
    print("[2/7] Training Logistic Regression...", flush=True)
    t0 = time.time()
    log_reg = LogisticRegression(
        solver="lbfgs",
        max_iter=100,
        tol=1e-3,
        C=1.0,
        random_state=RANDOM_SEED,
    )
    log_reg.fit(X_train_sc, y_class_train)
    log_pred = log_reg.predict(X_test_sc)
    log_proba = log_reg.predict_proba(X_test_sc)
    log_high_prob = log_proba[:, 3] + log_proba[:, 4]
    log_m = _classification_metrics(y_class_test, log_pred, log_high_prob, y_high_test)
    t_log = time.time() - t0
    evaluations.append({
        "model_name": "Logistic Regression",
        "task_type": "Multi-Class Classification",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        **log_m,
        "r2_score": None,
        "rmse": None,
        "mae": None,
        "train_time_sec": round(t_log, 2),
    })
    print(f"    Acc={log_m['accuracy']:.4f}, F1={log_m['f1_weighted']:.4f}, AUC={log_m['roc_auc_high_risk']:.4f} ({t_log:.1f}s)", flush=True)

    # 3. Isolation Forest (Unsupervised Anomaly Detection)
    print("[3/7] Training Isolation Forest...", flush=True)
    t0 = time.time()
    iso_forest = IsolationForest(
        n_estimators=80,
        max_samples=16384,
        contamination=0.06,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    iso_forest.fit(X_train_sc)
    iso_raw = iso_forest.predict(X_test_sc)  # -1 = anomaly, 1 = normal
    iso_flag = (iso_raw == -1).astype(np.int8)
    iso_scores = -iso_forest.score_samples(X_test_sc)  # higher = more anomalous
    # Evaluate alignment with Critical/High Risk clinical states
    iso_precision_high = float(np.mean(y_high_test[iso_flag == 1])) if np.any(iso_flag == 1) else 0.0
    iso_recall_crit = float(np.mean(iso_flag[y_class_test == 4])) if np.any(y_class_test == 4) else 0.0
    iso_auc = float(roc_auc_score(y_high_test, iso_scores))
    iso_rate = float(np.mean(iso_flag))
    t_iso = time.time() - t0
    evaluations.append({
        "model_name": "Isolation Forest",
        "task_type": "Unsupervised Anomaly Detection",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_class_test == 4, iso_flag)), 4),
        "f1_weighted": round(float(f1_score(y_class_test == 4, iso_flag, average="weighted")), 4),
        "precision_weighted": round(iso_precision_high, 4),
        "recall_weighted": round(iso_recall_crit, 4),
        "roc_auc_high_risk": round(iso_auc, 4),
        "r2_score": None,
        "rmse": None,
        "mae": round(iso_rate, 4),  # stores anomaly rate in summary metrics json too
        "anomaly_rate": round(iso_rate, 4),
        "train_time_sec": round(t_iso, 2),
    })
    print(f"    AnomalyRate={iso_rate*100:.2f}%, HighRiskPrecision={iso_precision_high:.4f}, AUC={iso_auc:.4f} ({t_iso:.1f}s)", flush=True)

    # 4. Histogram Gradient Boosting Classifier
    print("[4/7] Training Histogram Gradient Boosting Classifier...", flush=True)
    t0 = time.time()
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=50,
        max_depth=7,
        learning_rate=0.12,
        random_state=RANDOM_SEED,
    )
    hgb_clf.fit(X_train, y_class_train)
    hgb_pred = hgb_clf.predict(X_test)
    hgb_proba = hgb_clf.predict_proba(X_test)
    hgb_m = _classification_metrics(y_class_test, hgb_pred, hgb_proba[:, 3] + hgb_proba[:, 4], y_high_test)
    t_hgb = time.time() - t0
    evaluations.append({
        "model_name": "HistGradientBoosting",
        "task_type": "Multi-Class Classification",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        **hgb_m,
        "r2_score": None,
        "rmse": None,
        "mae": None,
        "train_time_sec": round(t_hgb, 2),
    })
    print(f"    Acc={hgb_m['accuracy']:.4f}, F1={hgb_m['f1_weighted']:.4f}, AUC={hgb_m['roc_auc_high_risk']:.4f} ({t_hgb:.1f}s)", flush=True)

    # 5. Random Forest Classifier
    print("[5/7] Training Random Forest Classifier...", flush=True)
    t0 = time.time()
    rf_clf = RandomForestClassifier(
        n_estimators=35,
        max_depth=12,
        max_samples=120_000,
        n_jobs=1,
        random_state=RANDOM_SEED,
    )
    rf_clf.fit(X_train, y_class_train)
    rf_pred = rf_clf.predict(X_test)
    rf_proba = rf_clf.predict_proba(X_test)
    rf_m = _classification_metrics(y_class_test, rf_pred, rf_proba[:, 3] + rf_proba[:, 4], y_high_test)
    t_rf = time.time() - t0
    evaluations.append({
        "model_name": "Random Forest",
        "task_type": "Multi-Class Classification",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        **rf_m,
        "r2_score": None,
        "rmse": None,
        "mae": None,
        "train_time_sec": round(t_rf, 2),
    })
    print(f"    Acc={rf_m['accuracy']:.4f}, F1={rf_m['f1_weighted']:.4f}, AUC={rf_m['roc_auc_high_risk']:.4f} ({t_rf:.1f}s)", flush=True)

    # 6. Decision Tree Classifier
    print("[6/7] Training Decision Tree Classifier...", flush=True)
    t0 = time.time()
    dt_clf = DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=100,
        random_state=RANDOM_SEED,
    )
    dt_clf.fit(X_train, y_class_train)
    dt_pred = dt_clf.predict(X_test)
    dt_proba = dt_clf.predict_proba(X_test)
    dt_m = _classification_metrics(y_class_test, dt_pred, dt_proba[:, 3] + dt_proba[:, 4], y_high_test)
    t_dt = time.time() - t0
    evaluations.append({
        "model_name": "Decision Tree",
        "task_type": "Multi-Class Classification",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        **dt_m,
        "r2_score": None,
        "rmse": None,
        "mae": None,
        "train_time_sec": round(t_dt, 2),
    })
    print(f"    Acc={dt_m['accuracy']:.4f}, F1={dt_m['f1_weighted']:.4f}, AUC={dt_m['roc_auc_high_risk']:.4f} ({t_dt:.1f}s)", flush=True)

    # 7. MLP Neural Network Classifier
    print("[7/7] Training MLP Neural Network Classifier...", flush=True)
    t0 = time.time()
    mlp_clf = MLPClassifier(
        hidden_layer_sizes=(48, 24),
        activation="relu",
        batch_size=8192,
        max_iter=10,
        tol=1e-3,
        early_stopping=True,
        n_iter_no_change=2,
        random_state=RANDOM_SEED,
    )
    mlp_clf.fit(X_train_sc, y_class_train)
    mlp_pred = mlp_clf.predict(X_test_sc)
    mlp_proba = mlp_clf.predict_proba(X_test_sc)
    mlp_m = _classification_metrics(y_class_test, mlp_pred, mlp_proba[:, 3] + mlp_proba[:, 4], y_high_test)
    t_mlp = time.time() - t0
    evaluations.append({
        "model_name": "MLP Neural Network",
        "task_type": "Multi-Class Deep Neural Net",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        **mlp_m,
        "r2_score": None,
        "rmse": None,
        "mae": None,
        "train_time_sec": round(t_mlp, 2),
    })
    print(f"    Acc={mlp_m['accuracy']:.4f}, F1={mlp_m['f1_weighted']:.4f}, AUC={mlp_m['roc_auc_high_risk']:.4f} ({t_mlp:.1f}s)", flush=True)

    # Feature Importances & Confusion Matrix (from HistGradientBoosting / Random Forest)
    feature_importances = dict(
        sorted(
            zip(FEATURE_COLUMNS, [round(float(v), 5) for v in rf_clf.feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    conf_matrix_hgb = confusion_matrix(y_class_test, hgb_pred).tolist()
    conf_matrix_logreg = confusion_matrix(y_class_test, log_pred).tolist()

    # Save serialized model artifacts
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(lin_reg, os.path.join(MODELS_DIR, "linear_regression.pkl"))
    joblib.dump(log_reg, os.path.join(MODELS_DIR, "logistic_regression.pkl"))
    joblib.dump(iso_forest, os.path.join(MODELS_DIR, "isolation_forest.pkl"))
    joblib.dump(hgb_clf, os.path.join(MODELS_DIR, "hist_gradient_boosting.pkl"))
    joblib.dump(rf_clf, os.path.join(MODELS_DIR, "random_forest.pkl"))
    joblib.dump(dt_clf, os.path.join(MODELS_DIR, "decision_tree.pkl"))
    joblib.dump(mlp_clf, os.path.join(MODELS_DIR, "mlp_classifier.pkl"))

    metrics_payload = {
        "dataset_size": int(n_total),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
        "risk_labels": RISK_LABELS,
        "evaluations": evaluations,
        "feature_importances": feature_importances,
        "confusion_matrix_hgb": conf_matrix_hgb,
        "confusion_matrix_logreg": conf_matrix_logreg,
        "total_training_time_sec": round(time.time() - t_total, 2),
    }
    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Batch inference across ALL 1,800,000 patients in memory-safe chunks
    print(f"\nGenerating stored ML results for all {n_total:,} patients in chunked batches...")
    t_inf = time.time()
    chunk_size = 300_000
    lr_all = np.empty(n_total, dtype=np.float32)
    log_all = np.empty(n_total, dtype=np.int8)
    log_prob_all = np.empty(n_total, dtype=np.float32)
    iso_flag_all = np.empty(n_total, dtype=np.int8)
    iso_score_all = np.empty(n_total, dtype=np.float32)
    hgb_all = np.empty(n_total, dtype=np.int8)
    rf_all = np.empty(n_total, dtype=np.int8)
    dt_all = np.empty(n_total, dtype=np.int8)
    mlp_all = np.empty(n_total, dtype=np.int8)
    ens_score_all = np.empty(n_total, dtype=np.float32)

    tier_centers = np.array([10.0, 25.0, 42.0, 62.0, 84.0], dtype=np.float32)

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        Xc = X[start:end]
        Xc_sc = scaler.transform(Xc).astype(np.float32)

        lr_c = np.clip(lin_reg.predict(Xc_sc), 0.0, 100.0).astype(np.float32)
        log_p = log_reg.predict_proba(Xc_sc)
        log_c = np.argmax(log_p, axis=1).astype(np.int8)
        log_hp = (log_p[:, 3] + log_p[:, 4]).astype(np.float32)

        iso_f = (iso_forest.predict(Xc_sc) == -1).astype(np.int8)
        iso_s = (-iso_forest.score_samples(Xc_sc)).astype(np.float32)

        hgb_p = hgb_clf.predict_proba(Xc)
        hgb_c = np.argmax(hgb_p, axis=1).astype(np.int8)
        rf_c = rf_clf.predict(Xc).astype(np.int8)
        dt_c = dt_clf.predict(Xc).astype(np.int8)
        mlp_p = mlp_clf.predict_proba(Xc_sc)
        mlp_c = np.argmax(mlp_p, axis=1).astype(np.int8)

        # Ensemble continuous risk score (combining Linear Regression + HGB/MLP probability expectation)
        hgb_exp = (hgb_p @ tier_centers).astype(np.float32)
        mlp_exp = (mlp_p @ tier_centers).astype(np.float32)
        ens_c = np.clip(0.35 * lr_c + 0.40 * hgb_exp + 0.25 * mlp_exp, 0.0, 100.0).astype(np.float32)

        lr_all[start:end] = lr_c
        log_all[start:end] = log_c
        log_prob_all[start:end] = log_hp
        iso_flag_all[start:end] = iso_f
        iso_score_all[start:end] = iso_s
        hgb_all[start:end] = hgb_c
        rf_all[start:end] = rf_c
        dt_all[start:end] = dt_c
        mlp_all[start:end] = mlp_c
        ens_score_all[start:end] = ens_c

    pred_code_all = np.where(ens_score_all >= 72.0, 4,
                    np.where(ens_score_all >= 52.0, 3,
                    np.where(ens_score_all >= 33.0, 2,
                    np.where(ens_score_all >= 18.0, 1, 0)))).astype(np.int8)
    label_arr = np.array([RISK_LABELS[i] for i in range(5)], dtype=object)

    pred_df = pd.DataFrame({
        "patient_id": df["patient_id"],
        "lr_risk_score": np.round(lr_all, 2),
        "logreg_risk_code": log_all,
        "logreg_high_risk_prob": np.round(log_prob_all, 4),
        "iso_anomaly_flag": iso_flag_all,
        "iso_anomaly_score": np.round(iso_score_all, 4),
        "hgb_risk_code": hgb_all,
        "rf_risk_code": rf_all,
        "dt_risk_code": dt_all,
        "mlp_risk_code": mlp_all,
        "ensemble_risk_score": np.round(ens_score_all, 2),
        "predicted_risk_code": pred_code_all,
        "predicted_risk_category": label_arr[pred_code_all],
    })
    pred_df.to_parquet(PREDICTIONS_PARQUET_PATH, index=False)
    print(f"Saved 1.8M ML prediction results to {PREDICTIONS_PARQUET_PATH} in {time.time() - t_inf:.2f}s")

    # Also enrich the 100-patient dashboard cohort with all 7 model predictions
    cohort_100 = pd.read_csv(DASHBOARD_COHORT_CSV_PATH)
    cohort_merged = cohort_100.merge(pred_df, on="patient_id", how="left")
    cohort_merged = cohort_merged.sort_values(by=["ensemble_risk_score", "news2_score"], ascending=[False, False]).reset_index(drop=True)
    cohort_merged.to_csv(DASHBOARD_PREDICTIONS_CSV_PATH, index=False)
    print(f"Saved 100-patient dashboard cohort with 7-model results to {DASHBOARD_PREDICTIONS_CSV_PATH}")
    print(f"Total ML pipeline finished in {time.time() - t_total:.2f}s")
    return metrics_payload


if __name__ == "__main__":
    train_all_models()
