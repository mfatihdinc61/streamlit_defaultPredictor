import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/credit_model.pkl")

st.set_page_config(page_title="Credit Predictor")

st.title("Credit Application Predictor")

st.write("Educational ML demo for loan approval prediction.")

# INPUTS

age = st.slider(
    "Age",
    18,
    80,
    30,
    help="Applicant age. Credit behavior and financial stability may vary across age groups."
)

income = st.number_input(
    "Annual Income ($)",
    min_value=0,
    value=50000,
    help="Total yearly income of the applicant before taxes."
)

emp_length = st.slider(
    "Employment Length (Years)",
    0,
    40,
    5,
    help="Number of years the applicant has been employed. Longer employment history may indicate financial stability."
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=1000,
    value=10000,
    help="Amount of money requested in the loan application."
)

interest_rate = st.slider(
    "Interest Rate",
    1.0,
    40.0,
    10.0,
    help="The percentage charged on the loan. Higher rates may indicate higher lending risk."
)

loan_percent_income = st.slider(
    "Loan Percent Income",
    0.0,
    1.0,
    0.2,
    help="Loan amount divided by annual income. Higher values may indicate repayment difficulty."
)

cred_hist = st.slider(
    "Credit History Length",
    1,
    30,
    5,
    help="Number of years the applicant has had credit history."
)

home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT", "OWN", "MORTGAGE", "OTHER"],
    help="Current housing status of the applicant."
)

loan_intent = st.selectbox(
    "Loan Intent",
    [
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION"
    ],
    help="Purpose of the loan application."
)

loan_grade = st.selectbox(
    "Loan Grade",
    ["A", "B", "C", "D", "E", "F", "G"],
    help="Risk category assigned to the loan. A is lower risk, G is higher risk."
)

default_on_file = st.selectbox(
    "Previous Default",
    ["Y", "N"],
    help="Indicates whether the applicant has defaulted on previous credit obligations."
)

# PREDICTION

if st.button("Predict"):

    input_df = pd.DataFrame([{
        "person_age": age,
        "person_income": income,
        "person_emp_length": emp_length,
        "loan_amnt": loan_amount,
        "loan_int_rate": interest_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cred_hist,
        "person_home_ownership": home_ownership,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "cb_person_default_on_file": default_on_file
    }])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.success("Application Approved")
    else:
        st.error("Application Rejected")

    st.metric(
        "Approval Probability",
        f"{probability:.2%}"
    )