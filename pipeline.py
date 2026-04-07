"""
Patient Readmission Risk Prediction - Full ML Pipeline
Dataset: Diabetes 130-US Hospitals (UCI Repository)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, precision_recall_curve, average_precision_score
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from imblearn.over_sampling import SMOTENC

import xgboost as xgb
import lightgbm as lgb
import shap
import mlflow
import mlflow.sklearn
import joblib
import os

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load the Diabetes 130-US Hospitals dataset.
    If no filepath given, downloads from UCI repo.
    """
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath)
    else:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"
        print("Downloading dataset from UCI repository...")
        df = pd.read_csv(url, compression="zip")

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────

def run_eda(df: pd.DataFrame, output_dir: str = "reports/eda"):
    os.makedirs(output_dir, exist_ok=True)
    print("\n===== EDA =====")

    # Basic info
    print(df.dtypes)
    print(df.describe())
    print("\nMissing values:\n", df.isin(["?"]).sum()[df.isin(["?"]).sum() > 0])

    # Target distribution
    target_counts = df["readmitted"].value_counts()
    plt.figure(figsize=(6, 4))
    target_counts.plot(kind="bar", color=["steelblue", "coral", "green"])
    plt.title("Readmission Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/target_distribution.png")
    plt.close()

    # Age distribution
    plt.figure(figsize=(8, 4))
    df["age"].value_counts().sort_index().plot(kind="bar", color="steelblue")
    plt.title("Age Group Distribution")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/age_distribution.png")
    plt.close()

    # Correlation heatmap (numeric only)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) > 1:
        plt.figure(figsize=(12, 10))
        sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/correlation_heatmap.png")
        plt.close()

    print(f"EDA plots saved to '{output_dir}/'")
    return df


# ─────────────────────────────────────────────
# 3. PREPROCESSING & FEATURE ENGINEERING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    print("\n===== PREPROCESSING =====")
    df = df.copy()

    # Replace '?' with NaN
    df.replace("?", np.nan, inplace=True)

    # Drop high-cardinality / leak columns
    drop_cols = ["encounter_id", "patient_nbr", "payer_code", "medical_specialty",
                 "examide", "citoglipton"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # ── Target encoding ──
    # <30 days = 1 (readmitted early), else = 0
    df["readmitted"] = df["readmitted"].apply(lambda x: 1 if x == "<30" else 0)

    # ── Diagnosis codes: group ICD-9 into categories ──
    def icd9_group(code):
        if pd.isna(code):
            return "Unknown"
        code = str(code)
        if code.startswith("V") or code.startswith("E"):
            return "External"
        try:
            c = float(code)
            if c < 140: return "Infectious"
            elif c < 240: return "Neoplasms"
            elif c < 280: return "Endocrine"
            elif c < 290: return "Blood"
            elif c < 320: return "Mental"
            elif c < 390: return "Nervous"
            elif c < 460: return "Circulatory"
            elif c < 520: return "Respiratory"
            elif c < 580: return "Digestive"
            elif c < 630: return "Genitourinary"
            elif c < 680: return "Skin"
            elif c < 740: return "Musculoskeletal"
            elif c < 760: return "Congenital"
            elif c < 780: return "Perinatal"
            elif c < 800: return "Symptoms"
            elif c < 1000: return "Injury"
            else: return "Other"
        except:
            return "Other"

    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[col] = df[col].apply(icd9_group)

    # ── Medication change flag ──
    med_cols = ["metformin", "repaglinide", "nateglinide", "chlorpropamide",
                "glimepiride", "acetohexamide", "glipizide", "glyburide",
                "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
                "miglitol", "troglitazone", "tolazamide", "insulin",
                "glyburide-metformin", "glipizide-metformin"]
    existing_meds = [c for c in med_cols if c in df.columns]
    df["num_medications_changed"] = df[existing_meds].apply(
        lambda row: sum(row == "Up") + sum(row == "Down"), axis=1
    )
    df["on_insulin"] = (df["insulin"].isin(["Up", "Down", "Steady"])).astype(int) if "insulin" in df.columns else 0

    # ── Comorbidity proxy ──
    df["num_diagnoses"] = df[["diag_1", "diag_2", "diag_3"]].notna().sum(axis=1)

    # ── Polypharmacy flag ──
    if "num_medications" in df.columns:
        df["polypharmacy"] = (df["num_medications"] > 10).astype(int)

    # ── Age → ordinal ──
    age_map = {"[0-10)": 0, "[10-20)": 1, "[20-30)": 2, "[30-40)": 3,
               "[40-50)": 4, "[50-60)": 5, "[60-70)": 6, "[70-80)": 7,
               "[80-90)": 8, "[90-100)": 9}
    if "age" in df.columns:
        df["age"] = df["age"].map(age_map)

    # ── Encode remaining categoricals ──
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])

    # ── Impute ──
    imputer = SimpleImputer(strategy="median")
    df[df.columns] = imputer.fit_transform(df)

    print(f"Processed shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────

def train_models(X_train, y_train, X_test, y_test, output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    print("\n===== MODEL TRAINING =====")

    # ── Handle class imbalance with SMOTE-NC ──
    cat_indices = list(range(X_train.shape[1]))  # treat all as potential categoricals
    sm = SMOTENC(categorical_features=[], random_state=42)
    try:
        X_res, y_res = sm.fit_resample(X_train, y_train)
        print(f"After SMOTE: {X_res.shape}, class dist: {np.bincount(y_res)}")
    except Exception:
        X_res, y_res = X_train, y_train
        print("SMOTE skipped, using original data.")

    # ── Define models ──
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                                      scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
                                      use_label_encoder=False, eval_metric="logloss",
                                      random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                        class_weight="balanced", random_state=42, n_jobs=-1),
    }

    results = {}
    trained = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_res, y_res)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        results[name] = {"AUC-ROC": auc, "Avg Precision": ap}
        trained[name] = model

        print(f"  AUC-ROC: {auc:.4f} | Avg Precision: {ap:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Not Readmitted", "Readmitted <30d"]))

    # ── Stacking Ensemble ──
    print("\nTraining Stacking Ensemble...")
    estimators = [
        ("xgb", trained["XGBoost"]),
        ("lgb", trained["LightGBM"]),
        ("rf", trained["Random Forest"]),
    ]
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=500),
        cv=5, n_jobs=-1
    )
    stack.fit(X_res, y_res)
    y_pred_s = stack.predict(X_test)
    y_proba_s = stack.predict_proba(X_test)[:, 1]

    auc_s = roc_auc_score(y_test, y_proba_s)
    ap_s = average_precision_score(y_test, y_proba_s)
    results["Stacking Ensemble"] = {"AUC-ROC": auc_s, "Avg Precision": ap_s}
    trained["Stacking Ensemble"] = stack
    print(f"  AUC-ROC: {auc_s:.4f} | Avg Precision: {ap_s:.4f}")

    return trained, results, y_proba_s


# ─────────────────────────────────────────────
# 5. EVALUATION & PLOTS
# ─────────────────────────────────────────────

def evaluate_and_plot(trained, results, X_test, y_test, best_model_name="Stacking Ensemble", output_dir="reports"):
    os.makedirs(output_dir, exist_ok=True)
    print("\n===== EVALUATION =====")

    best_model = trained[best_model_name]
    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = best_model.predict(X_test)

    # ── ROC Curves (all models) ──
    plt.figure(figsize=(8, 6))
    for name, model in trained.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = results[name]["AUC-ROC"]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - All Models")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/roc_curves.png")
    plt.close()

    # ── Precision-Recall Curve ──
    plt.figure(figsize=(7, 5))
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    plt.plot(recall, precision, color="darkorange")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve ({best_model_name})")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/precision_recall.png")
    plt.close()

    # ── Confusion Matrix ──
    plt.figure(figsize=(5, 4))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Readmit", "Readmit <30d"],
                yticklabels=["No Readmit", "Readmit <30d"])
    plt.title(f"Confusion Matrix ({best_model_name})")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix.png")
    plt.close()

    # ── Calibration Curve ──
    plt.figure(figsize=(7, 5))
    fraction_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=10)
    plt.plot(mean_pred, fraction_pos, "s-", label=best_model_name)
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/calibration_curve.png")
    plt.close()

    print(f"All evaluation plots saved to '{output_dir}/'")
    return best_model


# ─────────────────────────────────────────────
# 6. SHAP EXPLAINABILITY
# ─────────────────────────────────────────────

def explain_with_shap(model, X_train, X_test, feature_names, output_dir="reports/shap"):
    os.makedirs(output_dir, exist_ok=True)
    print("\n===== SHAP EXPLAINABILITY =====")

    # Use XGBoost for SHAP (best native support)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:500])  # sample for speed

    # Summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_test[:500], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_summary.png", bbox_inches="tight")
    plt.close()

    # Bar plot
    plt.figure()
    shap.summary_plot(shap_values, X_test[:500], feature_names=feature_names,
                      plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_feature_importance.png", bbox_inches="tight")
    plt.close()

    print(f"SHAP plots saved to '{output_dir}/'")


# ─────────────────────────────────────────────
# 7. MLFLOW LOGGING
# ─────────────────────────────────────────────

def log_to_mlflow(model, results, model_name="Stacking Ensemble"):
    print("\n===== MLFLOW LOGGING =====")
    mlflow.set_experiment("Patient_Readmission_Risk")
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params({
            "model": model_name,
            "target": "readmitted_<30d",
            "dataset": "diabetes_130_hospitals"
        })
        mlflow.log_metrics({
            "auc_roc": results[model_name]["AUC-ROC"],
            "avg_precision": results[model_name]["Avg Precision"]
        })
        mlflow.sklearn.log_model(model, artifact_path="model")
        print(f"Run logged to MLflow for model: {model_name}")


# ─────────────────────────────────────────────
# 8. SAVE MODEL
# ─────────────────────────────────────────────

def save_model(model, path="models/readmission_model.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"\nModel saved to '{path}'")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # 1. Load
    df = load_data()  # pass filepath="your_file.csv" if downloaded manually

    # 2. EDA
    run_eda(df)

    # 3. Preprocess
    df_clean = preprocess(df)

    # 4. Split
    X = df_clean.drop("readmitted", axis=1)
    y = df_clean["readmitted"].astype(int)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"\nTrain: {X_train.shape} | Test: {X_test.shape}")
    print(f"Positive rate — Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")

    # 5. Train
    trained, results, best_proba = train_models(X_train, y_train, X_test, y_test)

    # 6. Evaluate
    best_model = evaluate_and_plot(trained, results, X_test, y_test)

    # 7. SHAP (using XGBoost for native support)
    try:
        explain_with_shap(trained["XGBoost"], X_train.values, X_test.values, feature_names)
    except Exception as e:
        print(f"SHAP skipped: {e}")

    # 8. MLflow
    try:
        log_to_mlflow(trained["Stacking Ensemble"], results)
    except Exception as e:
        print(f"MLflow skipped: {e}")

    # 9. Save
    save_model(trained["Stacking Ensemble"])

    print("\n✅ Pipeline complete!")
    print("\nModel Performance Summary:")
    for name, metrics in results.items():
        print(f"  {name:25s} | AUC-ROC: {metrics['AUC-ROC']:.4f} | Avg Precision: {metrics['Avg Precision']:.4f}")


if __name__ == "__main__":
    main()
