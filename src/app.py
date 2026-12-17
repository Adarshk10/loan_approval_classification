import os
import joblib
import pandas as pd
import streamlit as st

from project import engineer_features


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Loan Approval ML",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Automated Banking Loan Approval System")
st.write(
    "An educational Machine Learning demonstration for loan-application classification."
)
st.warning(
    "This project uses generated synthetic data and simulated labels. "
    "Predictions are for academic demonstration only, not real lending decisions."
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

MODEL_PATH = os.path.join(
    "saved_models",
    "best_loan_model.joblib",
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "Trained model not found. Run "
        "'python project.py' first to train and save the model."
    )
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# CREATE APPLICATION TABS
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🔍 Live Predictor",
    "📊 Report Graphs",
    "📂 Batch CSV Evaluation",
])


# ==================================================
# TAB 1: LIVE PREDICTOR
# ==================================================

with tab1:
    st.subheader("Loan Application Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox(
            "Dependents",
            ["0", "1", "2", "3+"],
        )
        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"],
        )

    with col2:
        self_emp = st.selectbox(
            "Self Employed",
            ["No", "Yes"],
        )
        prop_area = st.selectbox(
            "Property Area",
            ["Semiurban", "Urban", "Rural"],
        )
        credit_hist = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda value: (
                "1.0 (Good)" if value == 1.0 else "0.0 (Poor)"
            ),
        )
        loan_term = st.selectbox(
            "Loan Term (Months)",
            [360.0, 180.0, 240.0, 300.0, 480.0],
        )

    with col3:
        app_inc = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000,
            step=500,
        )
        coapp_inc = st.number_input(
            "Co-applicant Income",
            min_value=0,
            value=1500,
            step=500,
        )
        loan_amt = st.number_input(
            "Loan Amount (in Thousands)",
            min_value=1,
            value=140,
            step=10,
        )

    if st.button(
        "Evaluate Loan Application",
        type="primary",
    ):
        input_df = pd.DataFrame([{
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_emp,
            "ApplicantIncome": float(app_inc),
            "CoapplicantIncome": float(coapp_inc),
            "LoanAmount": float(loan_amt),
            "Loan_Amount_Term": float(loan_term),
            "Credit_History": float(credit_hist),
            "Property_Area": prop_area,
        }])

        try:
            engineered_data = engineer_features(input_df)

            prediction = model.predict(engineered_data)[0]
            probabilities = model.predict_proba(engineered_data)[0]

            total_income = app_inc + coapp_inc
            estimated_monthly_principal = (loan_amt * 1000) / loan_term
            remaining_income = total_income - estimated_monthly_principal

            st.divider()

            if prediction == 1:
                st.success(
                    "🧪 SIMULATED: LOAN APPROVED "
                    f"(Model confidence: {probabilities[1] * 100:.1f}%)"
                )
            else:
                st.error(
                    "🧪 SIMULATED: LOAN REJECTED "
                    f"(Model rejection probability: {probabilities[0] * 100:.1f}%)"
                )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Total Household Income",
                f"{total_income:,.0f}",
            )
            metric2.metric(
                "Monthly Principal Repayment (No Interest)",
                f"{estimated_monthly_principal:,.2f}",
            )
            metric3.metric(
                "Income After Principal Estimate",
                f"{remaining_income:,.2f}",
            )

            st.caption(
                "These are model predictions for educational "
                "demonstration only, not an actual bank lending decision."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ==================================================
# TAB 2: REPORT GRAPHS
# ==================================================

with tab2:
    st.subheader("Machine Learning Report Graphs")

    plots = [
        "01_eda_summary.png",
        "02_correlation_heatmap.png",
        "03_model_metrics_comparison.png",
        "04_roc_auc_comparison.png",
        "05_confusion_matrices.png",
        "06_feature_importance.png",
    ]

    for start in range(0, len(plots), 2):
        columns = st.columns(2)

        for offset, column in enumerate(columns):
            index = start + offset

            if index >= len(plots):
                continue

            plot_name = plots[index]
            plot_path = os.path.join("report_plots", plot_name)

            with column:
                if os.path.exists(plot_path):
                    st.image(
                        plot_path,
                        caption=plot_name,
                        use_container_width=True,
                    )
                else:
                    st.warning(f"Graph not found: {plot_name}")


# ==================================================
# TAB 3: BATCH CSV EVALUATION
# ==================================================

with tab3:
    st.subheader("Bulk Loan Application Screening")

    st.write(
        "Upload a CSV containing applicant details. "
        "The CSV should use the same input column names "
        "as the training dataset."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)

            if batch_df.empty:
                st.warning("The uploaded CSV file is empty.")
            else:
                st.write("### Uploaded Data Preview")
                st.dataframe(
                    batch_df.head(),
                    use_container_width=True,
                )

                if st.button(
                    "Run Batch Prediction",
                    type="primary",
                ):
                    # Remove the actual target if it is present.
                    features_df = batch_df.drop(
                        columns=["Loan_Status"],
                        errors="ignore",
                    )

                    engineered_batch = engineer_features(features_df)

                    predictions = model.predict(engineered_batch)
                    probabilities = model.predict_proba(
                        engineered_batch
                    )[:, 1]

                    output_df = batch_df.copy()
                    output_df["Predicted_Status"] = [
                        "Approved" if value == 1 else "Rejected"
                        for value in predictions
                    ]
                    output_df["Approval_Probability_%"] = (
                        probabilities * 100
                    ).round(2)

                    st.success(
                        f"Successfully evaluated {len(output_df)} applications."
                    )

                    st.write("### Prediction Results")
                    st.dataframe(
                        output_df,
                        use_container_width=True,
                    )

                    csv_data = output_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Predictions CSV",
                        data=csv_data,
                        file_name="loan_predictions_output.csv",
                        mime="text/csv",
                    )

        except Exception as error:
            st.error(f"CSV processing failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "Banking Loan Approval System | "
    "Machine Learning Project"
)
