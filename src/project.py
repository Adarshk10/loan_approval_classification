"""Synthetic-data loan approval classification project.

The default experiment intentionally uses reproducible synthetic data (seed=42).
It is an educational demonstration, not a real banking dataset or lending model.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
N_RECORDS = 614
DATASET_MODE = "synthetic"  # Explicitly selected for this submitted project.
MODEL_DIR = "saved_models"
PLOT_DIR = "report_plots"
MODEL_PATH = os.path.join(MODEL_DIR, "best_loan_model.joblib")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def generate_synthetic_data(n: int = N_RECORDS, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate reproducible illustrative records; not collected bank data."""
    rng = np.random.default_rng(random_state)
    credit_hist = rng.choice([1.0, 0.0], size=n, p=[0.84, 0.16])
    app_income = np.round(rng.lognormal(mean=8.3, sigma=0.6, size=n), 0)
    coapp_income = np.where(
        rng.random(n) > 0.45,
        np.round(rng.lognormal(mean=7.6, sigma=0.5, size=n), 0),
        0.0,
    )
    loan_amt = np.round((app_income + coapp_income) * rng.uniform(0.015, 0.035, size=n), 0)
    loan_term = rng.choice([360.0, 180.0, 480.0, 300.0], size=n, p=[0.85, 0.08, 0.04, 0.03])
    prop_area = rng.choice(["Urban", "Semiurban", "Rural"], size=n, p=[0.33, 0.38, 0.29])
    education = rng.choice(["Graduate", "Not Graduate"], size=n, p=[0.78, 0.22])
    married = rng.choice(["Yes", "No"], size=n, p=[0.65, 0.35])
    dependents = rng.choice(["0", "1", "2", "3+"], size=n, p=[0.57, 0.17, 0.16, 0.10])
    self_emp = rng.choice(["No", "Yes"], size=n, p=[0.86, 0.14])
    gender = rng.choice(["Male", "Female"], size=n, p=[0.81, 0.19])

    # Synthetic target-generation rule: intentionally constructed, not learned from real outcomes.
    logit = (
        -2.2 + 3.6 * credit_hist
        + 0.4 * (prop_area == "Semiurban").astype(int)
        + 0.25 * (education == "Graduate").astype(int)
        + 0.00015 * (app_income + coapp_income)
        - 0.004 * loan_amt
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    status = np.where(rng.random(n) < probability, "Y", "N")

    df = pd.DataFrame({
        "Loan_ID": [f"SYN{1000 + i}" for i in range(n)],
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_emp,
        "ApplicantIncome": app_income,
        "CoapplicantIncome": coapp_income,
        "LoanAmount": loan_amt,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_hist,
        "Property_Area": prop_area,
        "Loan_Status": status,
    })

    # Reproducible missingness, applied to 4% of rows in each listed column.
    missing_columns = [
        "Gender", "Married", "Dependents", "Self_Employed",
        "LoanAmount", "Loan_Amount_Term", "Credit_History",
    ]
    missing_indices = df.sample(frac=0.04, random_state=random_state).index
    for column in missing_columns:
        df.loc[missing_indices, column] = np.nan
    return df


def load_data() -> pd.DataFrame:
    """Load the explicitly configured synthetic dataset."""
    if DATASET_MODE != "synthetic":
        raise ValueError("This corrected submission is configured for synthetic data only.")
    print("Generating 614 reproducible synthetic records (seed=42).")
    return generate_synthetic_data()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic transformations only; no statistics are learned from all rows."""
    data = df.copy().drop(columns=["Loan_ID", "Loan_Status"], errors="ignore")
    if "Dependents" in data.columns:
        data["Dependents"] = data["Dependents"].replace("3+", "3")

    applicant_income = pd.to_numeric(data["ApplicantIncome"], errors="coerce")
    coapplicant_income = pd.to_numeric(data["CoapplicantIncome"], errors="coerce")
    loan_amount = pd.to_numeric(data["LoanAmount"], errors="coerce")
    loan_term = pd.to_numeric(data["Loan_Amount_Term"], errors="coerce")

    total_income = applicant_income + coapplicant_income
    valid_term = loan_term.where(loan_term > 0)
    # Principal-only monthly amount; not an interest-bearing EMI calculation.
    monthly_principal = (loan_amount * 1000.0) / valid_term
    balance_after_principal = total_income - monthly_principal

    data["Total_Income"] = total_income
    data["Monthly_Principal_Repayment"] = monthly_principal
    data["Balance_After_Principal"] = balance_after_principal
    data["Log_Total_Income"] = np.log1p(total_income.clip(lower=0))
    data["Log_LoanAmount"] = np.log1p(loan_amount.clip(lower=0))

    return data.drop(
        columns=["ApplicantIncome", "CoapplicantIncome", "LoanAmount"],
        errors="ignore",
    )


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    transformers = []
    if numeric_columns:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_columns))
    if categorical_columns:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_columns))
    if not transformers:
        raise ValueError("No usable feature columns were found.")
    return ColumnTransformer(transformers=transformers)


def run_eda(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.countplot(data=df, x="Loan_Status", color="steelblue", ax=axes[0, 0])
    axes[0, 0].set_title("Synthetic Target Distribution")
    pd.crosstab(df["Credit_History"], df["Loan_Status"], normalize="index").mul(100).plot(
        kind="bar", stacked=True, ax=axes[0, 1]
    )
    axes[0, 1].set_title("Generated Approval Rate by Credit History")
    sns.histplot(df["ApplicantIncome"].dropna(), kde=True, bins=30, color="steelblue", ax=axes[1, 0])
    axes[1, 0].set_title("Generated Applicant Income Distribution")
    sns.boxplot(data=df, x="Loan_Status", y="LoanAmount", color="steelblue", ax=axes[1, 1])
    axes[1, 1].set_title("Generated Loan Amount by Target")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "01_eda_summary.png"), dpi=200)
    plt.close(fig)

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_df["Target_Encoded"] = df["Loan_Status"].map({"Y": 1, "N": 0})
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap (Synthetic Data)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "02_correlation_heatmap.png"), dpi=200)
    plt.close(fig)


def train_models() -> Tuple[pd.DataFrame, str]:
    raw_df = load_data()
    if "Loan_Status" not in raw_df.columns:
        raise ValueError("Dataset must contain Loan_Status.")
    raw_df = raw_df.dropna(subset=["Loan_Status"]).copy()
    raw_df["Loan_Status"] = raw_df["Loan_Status"].astype(str).str.strip()
    if set(raw_df["Loan_Status"].unique()) != {"Y", "N"}:
        raise ValueError("Loan_Status must contain both Y and N labels only.")

    run_eda(raw_df)
    X = engineer_features(raw_df)
    y = raw_df["Loan_Status"].map({"Y": 1, "N": 0})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    preprocessor = build_preprocessor(X_train)

    models: Dict[str, Tuple[object, dict]] = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {"clf__C": [0.1, 1.0, 10.0]}),
        "Random Forest": (RandomForestClassifier(random_state=RANDOM_STATE), {
            "clf__n_estimators": [100], "clf__max_depth": [4, 6]
        }),
        "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1), {
            "clf__n_estimators": [100], "clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]
        }),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = {}
    rows = []
    fitted = {}

    for name, (classifier, parameter_grid) in models.items():
        pipeline = Pipeline([("prep", preprocessor), ("clf", classifier)])
        search = GridSearchCV(
            pipeline, parameter_grid, cv=cv, scoring="roc_auc", n_jobs=-1,
            refit=True, error_score="raise", return_train_score=False,
        )
        search.fit(X_train, y_train)
        searches[name] = search
        fitted[name] = search.best_estimator_
        pred = search.best_estimator_.predict(X_test)
        prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "CV_Mean_ROC_AUC": round(float(search.best_score_), 4),
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, pred, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, prob), 4),
        })
        print(f"\n{name}: best CV ROC-AUC={search.best_score_:.4f}")
        print("Best parameters:", search.best_params_)
        print(classification_report(y_test, pred, labels=[0, 1], target_names=["Rejected", "Approved"], zero_division=0))

    results_df = pd.DataFrame(rows).sort_values("CV_Mean_ROC_AUC", ascending=False).reset_index(drop=True)
    winner = str(results_df.iloc[0]["Model"])
    best_model = fitted[winner]
    joblib.dump(best_model, MODEL_PATH)

    # Save reproducibility/evaluation artefacts.
    results_df.to_csv(os.path.join(PLOT_DIR, "model_comparison.csv"), index=False)
    with open(os.path.join(PLOT_DIR, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "dataset": "synthetic generated data",
            "records": int(len(raw_df)),
            "random_seed": RANDOM_STATE,
            "test_records": int(len(y_test)),
            "test_class_counts": {"rejected": int((y_test == 0).sum()), "approved": int((y_test == 1).sum())},
            "selection_metric": "mean 5-fold cross-validation ROC-AUC on training split",
            "selected_model": winner,
            "selected_model_test_metrics": results_df.iloc[0].to_dict(),
        }, f, indent=2)

    # Metric comparison chart.
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = results_df.melt(id_vars="Model", value_vars=metric_columns, var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0, 1.1)
    ax.set_title("Hold-out Test Metrics (Models Selected by CV ROC-AUC)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "03_model_metrics_comparison.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curves on Hold-out Test Set")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "04_roc_auc_comparison.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(fitted), figsize=(15, 4))
    for axis, (name, model) in zip(axes, fitted.items()):
        sns.heatmap(confusion_matrix(y_test, model.predict(X_test), labels=[0, 1]), annot=True,
                    fmt="d", cmap="Blues", cbar=False, ax=axis,
                    xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"])
        axis.set_title(name)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "05_confusion_matrices.png"), dpi=200)
    plt.close(fig)

    tree_name = "XGBoost" if "XGBoost" in fitted else "Random Forest"
    tree_pipeline = fitted[tree_name]
    feature_names = tree_pipeline.named_steps["prep"].get_feature_names_out()
    feature_names = [name.split("__", 1)[-1] for name in feature_names]
    importances = tree_pipeline.named_steps["clf"].feature_importances_
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).nlargest(10, "Importance")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=importance_df, x="Importance", y="Feature", color="steelblue", ax=ax)
    ax.set_title(f"Top 10 Feature Importances ({tree_name})")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "06_feature_importance.png"), dpi=200)
    plt.close(fig)

    print("\nFINAL TEST COMPARISON")
    print(results_df.to_string(index=False))
    print(f"\nSelected using cross-validation: {winner}")
    print(f"Saved model: {MODEL_PATH}")
    return results_df, winner


if __name__ == "__main__":
    train_models()
