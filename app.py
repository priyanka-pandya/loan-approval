import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import streamlit as st
import pandas as pd
import numpy as np

from predict import predict_loan   # single entry point — no direct model calls

# ─── TITLE ────────────────────────────────────────────────────────────────────
st.title("🏦 Loan Approval Prediction System")
st.markdown("Fill in the applicant details below to predict loan approval status.")
st.divider()

# ─── INPUT FORM ───────────────────────────────────────────────────────────────
with st.form("loan_form"):

    st.subheader("👤 Personal Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
    with col2:
        person_income = st.number_input("Annual Income (₹)", min_value=1000.0,
                                         max_value=10000000.0, value=50000.0, step=1000.0)
    with col3:
        person_emp_exp = st.number_input("Employment Experience (years)",
                                          min_value=0, max_value=60, value=2, step=1)

    col4, col5 = st.columns(2)
    with col4:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with col5:
        education = st.selectbox("Education Level",
                                  ["Bachelor", "Doctorate", "High School", "Master"])

    home = st.selectbox("Home Ownership", ["RENT", "OWN", "OTHER"])

    st.divider()
    st.subheader("💰 Loan Details")

    col6, col7, col8 = st.columns(3)
    with col6:
        loan_amnt = st.number_input("Loan Amount (₹)", min_value=500.0,
                                     max_value=10000000.0, value=10000.0, step=500.0)
    with col7:
        loan_int_rate = st.number_input("Interest Rate (%)", min_value=1.0,
                                         max_value=50.0, value=12.0, step=0.1)
    with col8:
        intent = st.selectbox("Loan Purpose",
                               ["EDUCATION", "HOMEIMPROVEMENT", "MEDICAL",
                                "PERSONAL", "VENTURE"])

    st.divider()
    st.subheader("📊 Credit Information")

    col9, col10, col11 = st.columns(3)
    with col9:
        credit_score = st.number_input("Credit Score (CIBIL)", min_value=300,
                                        max_value=900, value=650, step=1)
    with col10:
        cred_hist = st.number_input("Credit History Length (years)",
                                     min_value=0, max_value=50, value=3, step=1)
    with col11:
        default = st.selectbox("Previous Loan Default on File", ["No", "Yes"])

    submitted = st.form_submit_button("🔍 Predict Loan Status", use_container_width=True)

# ─── PREDICTION ───────────────────────────────────────────────────────────────
if submitted:

    # --- Input validation ---
    if person_income <= 0:
        st.error("Annual income must be greater than 0.")
        st.stop()

    loan_percent_income = round(loan_amnt / person_income, 4)
    loan_income_ratio   = round(loan_amnt / person_income, 4)

    if loan_percent_income > 1.0:
        st.warning("⚠️ Loan amount exceeds annual income. High risk application.")

    # --- Build feature dict matching EXACT CSV column names ---
    # NOTE: CSV uses 'age' not 'person_age'
    input_dict = {
        "person_age":                             float(age),
        "person_income":                          float(person_income),
        "person_emp_exp":                         float(person_emp_exp),
        "loan_amnt":                              float(loan_amnt),
        "loan_int_rate":                          float(loan_int_rate),
        "loan_percent_income":                    float(loan_percent_income),
        "cb_person_cred_hist_length":             float(cred_hist),
        "credit_score":                           float(credit_score),

        # Gender (binary)
        "person_gender_male":                     1 if gender == "Male" else 0,

        # Education (one-hot — matches CSV column names exactly)
        "person_education_Bachelor":              1 if education == "Bachelor"    else 0,
        "person_education_Doctorate":             1 if education == "Doctorate"   else 0,
        "person_education_High_School":           1 if education == "High School" else 0,
        "person_education_Master":                1 if education == "Master"      else 0,

        # Home ownership (one-hot)
        "person_home_ownership_OTHER":            1 if home == "OTHER" else 0,
        "person_home_ownership_OWN":              1 if home == "OWN"   else 0,
        "person_home_ownership_RENT":             1 if home == "RENT"  else 0,

        # Loan intent (one-hot)
        "loan_intent_EDUCATION":                  1 if intent == "EDUCATION"      else 0,
        "loan_intent_HOMEIMPROVEMENT":            1 if intent == "HOMEIMPROVEMENT"else 0,
        "loan_intent_MEDICAL":                    1 if intent == "MEDICAL"        else 0,
        "loan_intent_PERSONAL":                   1 if intent == "PERSONAL"       else 0,
        "loan_intent_VENTURE":                    1 if intent == "VENTURE"        else 0,

        # Previous default
        "previous_loan_defaults_on_file_Yes":     1 if default == "Yes" else 0,
    }

    # --- Predict via predict.py (single source of truth) ---
    try:
        result       = predict_loan(input_dict)
        prediction   = result["prediction"]
        approve_prob = round(result["approve_prob"] * 100, 1)
        reject_prob  = round(result["reject_prob"]  * 100, 1)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    # ─── RESULT DISPLAY ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("📋 Prediction Result")

    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        if prediction == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")

        st.metric("Approval Probability",  f"{approve_prob}%")
        st.metric("Rejection Probability", f"{reject_prob}%")

    with res_col2:
        st.markdown("**Confidence Breakdown**")
        st.progress(approve_prob / 100, text=f"Approval: {approve_prob}%")
        st.progress(reject_prob  / 100, text=f"Rejection: {reject_prob}%")

    # ─── RISK SUMMARY ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Risk Factor Summary")

    risk_flags  = []
    green_flags = []

    if credit_score < 580:
        risk_flags.append("🔴 Very low credit score (below 580)")
    elif credit_score < 670:
        risk_flags.append("🟡 Fair credit score (580–669)")
    else:
        green_flags.append("🟢 Good credit score")

    if default == "Yes":
        risk_flags.append("🔴 Previous loan default on record")
    else:
        green_flags.append("🟢 No previous loan defaults")

    if loan_percent_income > 0.5:
        risk_flags.append(f"🔴 Loan is {loan_percent_income*100:.0f}% of income (above 50%)")
    elif loan_percent_income > 0.3:
        risk_flags.append(f"🟡 Loan is {loan_percent_income*100:.0f}% of income (moderate)")
    else:
        green_flags.append(f"🟢 Loan-to-income ratio is healthy ({loan_percent_income*100:.0f}%)")

    if person_emp_exp == 0:
        risk_flags.append("🟡 No employment experience")
    else:
        green_flags.append(f"🟢 {person_emp_exp} year(s) of employment experience")

    flag_col1, flag_col2 = st.columns(2)
    with flag_col1:
        st.markdown("**Risk Factors**")
        if risk_flags:
            for f in risk_flags:
                st.markdown(f"- {f}")
        else:
            st.markdown("- No major risk factors found")

    with flag_col2:
        st.markdown("**Positive Factors**")
        if green_flags:
            for f in green_flags:
                st.markdown(f"- {f}")
        else:
            st.markdown("- No strong positive factors found")

    # ─── INPUT SUMMARY TABLE ──────────────────────────────────────────────────
    with st.expander("📄 View Full Input Summary"):
        summary = {
            "Age": age,
            "Annual Income": f"₹{person_income:,.0f}",
            "Employment Experience": f"{person_emp_exp} yrs",
            "Loan Amount": f"₹{loan_amnt:,.0f}",
            "Interest Rate": f"{loan_int_rate}%",
            "Loan % of Income": f"{loan_percent_income*100:.1f}%",
            "Credit Score": credit_score,
            "Credit History Length": f"{cred_hist} yrs",
            "Gender": gender,
            "Education": education,
            "Home Ownership": home,
            "Loan Purpose": intent,
            "Previous Default": default,
        }
        st.table(pd.DataFrame(summary.items(), columns=["Field", "Value"]))