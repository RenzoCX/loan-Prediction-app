import streamlit as st
import pandas as pd
import joblib

# ---- Load the saved pipeline (must sit in the same folder as this file) ----
best_model = joblib.load('best_model.joblib')
scaler = joblib.load('scaler.joblib')
selected_features = joblib.load('selected_features.joblib')
all_encoded_columns = joblib.load('all_encoded_columns.joblib')
binary_map_cols = joblib.load('binary_map_cols.joblib')

st.set_page_config(page_title="Loan Eligibility Predictor", page_icon="💰")

st.title("💰 Loan Eligibility Predictor")
st.write("Enter applicant details below to estimate the probability of loan approval.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Applicant details")
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

with col2:
    st.subheader("Financial details")
    applicant_income = st.number_input("Applicant Income ($/month)", min_value=0, max_value=100000, value=5000, step=100)
    coapplicant_income = st.number_input("Coapplicant Income ($/month)", min_value=0, max_value=50000, value=0, step=100)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, max_value=1000, value=150, step=5)
    loan_amount_term = st.selectbox("Loan Amount Term (months)", [360, 180, 480, 300, 240, 120, 84, 60, 36, 12])
    credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"])

st.divider()

if st.button("Predict Loan Eligibility", type="primary"):
    # ---- Build the raw row exactly matching the training columns before selection ----
    row = {col: 0 for col in all_encoded_columns}

    row['Gender'] = binary_map_cols['Gender'][gender]
    row['Married'] = binary_map_cols['Married'][married]
    row['Dependents'] = 3 if dependents == "3+" else int(dependents)
    row['Education'] = binary_map_cols['Education'][education]
    row['Self_Employed'] = binary_map_cols['Self_Employed'][self_employed]
    row['ApplicantIncome'] = applicant_income
    row['CoapplicantIncome'] = coapplicant_income
    row['LoanAmount'] = loan_amount
    row['Loan_Amount_Term'] = loan_amount_term
    row['Credit_History'] = 1 if credit_history.startswith("Good") else 0

    # Property_Area was one-hot encoded with drop_first=True (Rural has no column - stays all 0)
    prop_col = f"Property_Area_{property_area}"
    if prop_col in row:
        row[prop_col] = 1

    input_df = pd.DataFrame([row])[all_encoded_columns]  # enforce exact training column order

    # scale using the SAME scaler fitted on x_train during training
    input_scaled = pd.DataFrame(scaler.transform(input_df), columns=input_df.columns)

    # subset to the features the notebook actually selected
    input_sel = input_scaled[selected_features]

    proba = best_model.predict_proba(input_sel)[0][1]

    st.subheader("Result")
    st.metric("Approval Probability", f"{proba * 100:.2f}%")
    st.write(f"The model predicts a **{proba * 100:.2f}% probability** of loan approval.")

    if proba >= 0.5:
        st.success(f"✅ Likely **Approved** ({proba * 100:.2f}% probability).")
    else:
        st.warning(f"❌ Likely **Rejected** ({(1 - proba) * 100:.2f}% probability of rejection).")

st.divider()
st.caption(
    "Model trained on the Analytics Vidhya Loan Prediction dataset. "
    "Predictions are estimates based on historical patterns, not a lending decision."
)