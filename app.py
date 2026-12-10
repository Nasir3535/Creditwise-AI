"""CreditWise AI dashboard."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from feature_engineering import financial_indicators, prepare_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "credit_model.pkl"

st.set_page_config(page_title="CreditWise AI", page_icon="💳", layout="wide")
st.title("💳 CreditWise AI")
st.write("Estimate serious delinquency risk over the next two years from the financial features in the supplied training dataset.")

if not MODEL_PATH.exists():
    st.error("The model has not been trained yet.")
    st.code("python train_model.py", language="powershell")
    st.stop()

try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
except Exception as exc:
    st.error("The saved model could not be loaded. Retrain it with this project's Python environment:")
    st.code("python train_model.py", language="powershell")
    st.exception(exc)
    st.stop()

labels = {
    "RevolvingUtilizationOfUnsecuredLines": "Revolving utilization",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30–59 days past due",
    "DebtRatio": "Debt ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines and loans",
    "NumberOfTimes90DaysLate": "Times 90+ days past due",
    "NumberRealEstateLoansOrLines": "Real estate loans or lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60–89 days past due",
    "NumberOfDependents": "Dependents",
}
integer_fields = {"age", "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate", "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents"}
defaults = {"age": 35, "MonthlyIncome": 5000, "NumberOfOpenCreditLinesAndLoans": 5}

st.subheader("Applicant details")
with st.form("applicant_form"):
    columns = st.columns(2)
    values = {}
    for index, feature in enumerate(feature_columns):
        label = labels.get(feature, feature)
        step = 1.0 if feature in integer_fields else 0.01
        values[feature] = columns[index % 2].number_input(
            label, min_value=0.0, value=float(defaults.get(feature, 0)), step=step, format="%.2f"
        )
    submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([values], columns=feature_columns)
    row = prepare_features(row).reindex(columns=feature_columns)
    probability = float(model.predict_proba(row)[0][list(model.classes_).index(1)])
    risk = "Low" if probability < 0.10 else "Medium" if probability < 0.25 else "High"
    st.divider()
    result, info = st.columns([1, 1])
    result.metric("Serious delinquency probability (2 years)", f"{probability:.1%}")
    result.subheader(f"Risk category: {risk}")
    result.caption("Bands: Low < 10%; Medium 10–25%; High ≥ 25%. This is an estimate, not a lending decision.")
    info.subheader("Financial indicators")
    for label, value in financial_indicators(values).items():
        info.write(f"**{label}:** {value:,.2f}")

