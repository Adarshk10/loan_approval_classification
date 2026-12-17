# Banking Loan Approval Classification Using Machine Learning

<div align="center">

### Dr. B. C. Roy Engineering College (BCREC), Durgapur  
**Department of Information Technology**  
**Course:** Machine Learning Lab (`IT-593`) | **Semester:** 5 (2026–27)

| Detail | Information |
| :--- | :--- |
| **Student Name** | Adarsh Kumar |
| **University Roll No.** | `120002244004` |
| **Registration No.** | `241200110548` |
| **Course Instructor** | Dr. Dinesh K. Pradhan |
| **Submission Date** | 21 December 2026 |

</div>

---

## Project Overview

An end-to-end supervised binary classification pipeline that predicts retail banking loan approval (`Y` = Approved vs. `N` = Rejected) from applicant credit history, demographic attributes, and engineered financial capacity ratios (`Total_Income`, `EMI`, `Balance_Income`, `Log_Total_Income`, and `Log_LoanAmount`).

The workflow compares **Logistic Regression**, **Random Forest**, and **XGBoost** using a leakage-free `ColumnTransformer` preprocessing pipeline and 5-fold `StratifiedKFold` `GridSearchCV`. **Random Forest** achieved the best overall performance on the held-out test set and is exported as `saved_models/best_loan_model.joblib`.

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Best)** | **0.8618** | **0.8835** | **0.9479** | **0.9146** | **0.7060** |

*(Full side-by-side metrics for Logistic Regression, Random Forest, and XGBoost are saved in `report_plots/model_comparison.csv`.)*

---

## Project Structure

```text
ML project/
├── assets/
│   └── college_logo.png                        # College logo used in the LaTeX cover page
├── report/
│   ├── main.tex                                # Final LaTeX project report source
│   └── main.pdf                                # Compiled spiral-bound submission PDF
├── report_plots/
│   ├── 01_eda_summary.png                      # Target balance, credit history, income & loan EDA
│   ├── 02_correlation_heatmap.png              # Numeric feature correlation matrix
│   ├── 03_model_metrics_comparison.png         # Accuracy, Precision, Recall, F1 & ROC-AUC bar chart
│   ├── 04_roc_auc_comparison.png               # ROC curves across all three classifiers
│   ├── 05_confusion_matrices.png               # Confusion matrices on the test set
│   ├── 06_feature_importance.png               # Top 10 predictive features
│   └── model_comparison.csv                    # Saved evaluation metrics table
├── saved_models/
│   └── best_loan_model.joblib                  # Trained best pipeline (Random Forest)
├── src/                                        # Modular Python source scripts
├── IT593_Loan_Approval_Classification.ipynb    # Step-by-step Google Colab notebook
├── requirements.txt                            # Python dependencies
├── .gitignore                                  # Excludes .venv/, build/, and temp files
└── README.md
