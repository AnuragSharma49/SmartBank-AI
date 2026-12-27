from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SmartBank AI", page_icon="🏦", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "models" / "logistic_regression.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("SmartBank AI — Loan Default Risk")

st.subheader("Enter Customer & Loan Details")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    annual_income = st.number_input(
        "Annual Income (₹)", min_value=1000, max_value=100000000, value=600000, step=25000
    )
    credit_score = st.slider("Credit Score", min_value=300, max_value=900, value=720)
    employment_years = st.number_input("Employment Years", min_value=0, max_value=50, value=3)

with col2:
    loan_amount = st.number_input(
        "Loan Amount (₹)", min_value=1000, max_value=100000000, value=300000, step=25000
    )
    loan_term_months = st.number_input(
        "Loan Term (Months)", min_value=6, max_value=360, value=36, step=6
    )
    interest_rate = st.number_input(
        "Interest Rate (%)", min_value=1.0, max_value=40.0, value=11.0, step=0.5
    )

loan_to_income_ratio = loan_amount / annual_income
st.caption(f"Calculated Loan-to-Income Ratio: **{loan_to_income_ratio:.2f}**")

if st.button("Predict Loan Risk", type="primary"):
    customer = pd.DataFrame([{
        "age": age,
        "annual_income": annual_income,
        "credit_score": credit_score,
        "employment_years": employment_years,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term_months,
        "interest_rate": interest_rate,
        "loan_to_income_ratio": loan_to_income_ratio,
    }])

    prediction = int(model.predict(customer)[0])
    default_prob = float(model.predict_proba(customer)[0][1])
    default_prob_pct = default_prob * 100

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Predicted Status", "Default (1)" if prediction == 1 else "Non-Default (0)")
    m2.metric("Default Probability", f"{default_prob_pct:.2f}%")

    st.progress(max(0.0, min(1.0, default_prob)))

    if default_prob_pct < 30:
        st.success("Risk Category: Low Risk")
    elif default_prob_pct <= 60:
        st.warning("Risk Category: Medium Risk")
    else:
        st.error("Risk Category: High Risk")

    with st.expander("See exact data sent to the model"):
        st.dataframe(customer)