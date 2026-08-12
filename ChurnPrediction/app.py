"""
app.py
------
A simple Streamlit web app that lets a user enter a customer's details
and see whether the trained model predicts the customer will churn.

Before running this app, make sure you have already run train.py once,
so that the "models/" folder contains:
    - churn_model.pkl
    - scaler.pkl
    - encoders.pkl
    - feature_columns.pkl

To run the app:
    streamlit run app.py
"""

import os
import joblib
import pandas as pd
import streamlit as st

# Folder where this script lives — we always load the "models" folder from
# right next to app.py, no matter where you run `streamlit run` from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

st.title("📉 Customer Churn Prediction")
st.write(
    "Fill in the customer's details below and click **Predict** to see whether "
    "this customer is likely to churn (leave)."
)


# ---------------------------------------------------------
# Load the trained model, scaler, encoders (cached so it only loads once)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "churn_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    feature_columns = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
    return model, scaler, encoders, feature_columns


try:
    model, scaler, encoders, feature_columns = load_artifacts()
except FileNotFoundError:
    st.error(
        f"Model files not found in: {MODELS_DIR}\n\n"
        "Please run `python train.py` first (in this same folder) to train "
        "and save the model before launching this app."
    )
    st.stop()


# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
with st.form("customer_form"):
    st.subheader("Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=10, max_value=100, value=30)
        gender = st.selectbox("Gender", options=list(encoders["Gender"].classes_))
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
        usage_frequency = st.number_input("Usage Frequency", min_value=0, max_value=100, value=20)
        support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=3)

    with col2:
        payment_delay = st.number_input("Payment Delay (days)", min_value=0, max_value=60, value=5)
        subscription_type = st.selectbox(
            "Subscription Type", options=list(encoders["Subscription Type"].classes_)
        )
        contract_length = st.selectbox(
            "Contract Length", options=list(encoders["Contract Length"].classes_)
        )
        total_spend = st.number_input("Total Spend", min_value=0, max_value=100000, value=500)
        last_interaction = st.number_input("Last Interaction (days ago)", min_value=0, max_value=365, value=10)

    submitted = st.form_submit_button("Predict")


# ---------------------------------------------------------
# Make prediction
# ---------------------------------------------------------
if submitted:
    # Build a one-row dataframe from the form inputs
    new_customer_raw = {
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "Usage Frequency": usage_frequency,
        "Support Calls": support_calls,
        "Payment Delay": payment_delay,
        "Subscription Type": subscription_type,
        "Contract Length": contract_length,
        "Total Spend": total_spend,
        "Last Interaction": last_interaction,
    }

    new_customer = pd.DataFrame([new_customer_raw])

    # Encode categorical fields using the SAME encoders fit during training
    categorical_cols = ["Gender", "Subscription Type", "Contract Length"]
    for col in categorical_cols:
        new_customer[col] = encoders[col].transform(new_customer[col])

    # Make sure column order exactly matches what the model was trained on
    new_customer = new_customer[feature_columns]

    # Scale and predict
    new_customer_scaled = scaler.transform(new_customer)
    prediction = model.predict(new_customer_scaled)[0]
    probability = model.predict_proba(new_customer_scaled)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error(f"⚠️ This customer is likely to **churn**.")
    else:
        st.success(f"✅ This customer is likely to **stay**.")

    st.metric("Churn Probability", f"{round(probability * 100, 2)}%")
    st.progress(min(max(probability, 0.0), 1.0))
