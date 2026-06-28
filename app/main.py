import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import json
import os

st.set_page_config(layout="wide", page_title="AI Financial Risk Prediction System")
st.title("AI Financial Risk Prediction System")

# --- API Configuration ---
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page_selection = st.sidebar.radio("Go to", ["Dashboard Overview", "Predict Risk", "Upload Data & Train Models"])

# --- Dashboard Overview ---
if page_selection == "Dashboard Overview":
    st.header("Financial Risk Dashboard")
    st.write("This dashboard provides an overview of financial risk predictions and model insights.")

    # Dummy data for demonstration
    risk_data = {
        "Risk Score": [25, 30, 70, 45, 15, 80, 10, 30, 65, 20],
        "Loan Approval": ["Approved", "Approved", "Rejected", "Approved", "Approved", "Rejected", "Approved", "Approved", "Rejected", "Approved"],
        "Default Probability": [0.1, 0.15, 0.7, 0.25, 0.05, 0.8, 0.03, 0.12, 0.6, 0.08]
    }
    df_risk = pd.DataFrame(risk_data)

    st.subheader("Risk Score Distribution")
    fig_risk_dist = px.histogram(df_risk, x="Risk Score", nbins=10, title="Distribution of Financial Risk Scores")
    st.plotly_chart(fig_risk_dist, use_container_width=True)

    st.subheader("Loan Approval Prediction")
    fig_loan_approval = px.pie(df_risk, names="Loan Approval", title="Loan Approval Status Distribution")
    st.plotly_chart(fig_loan_approval, use_container_width=True)

    st.subheader("Customer Default Probability")
    fig_default_prob = px.histogram(df_risk, x="Default Probability", nbins=10, title="Distribution of Customer Default Probabilities")
    st.plotly_chart(fig_default_prob, use_container_width=True)

    st.subheader("Feature Importance (Dummy)")
    feature_importance_data = {
        "Feature": ["Credit Score", "Income", "Loan Amount", "Age", "Employment Duration"],
        "Importance": [0.4, 0.3, 0.2, 0.1, 0.05]
    }
    df_feature_importance = pd.DataFrame(feature_importance_data)
    fig_feature_importance = px.bar(df_feature_importance, x="Feature", y="Importance", title="Dummy Feature Importance")
    st.plotly_chart(fig_feature_importance, use_container_width=True)

# --- Predict Risk Page ---
elif page_selection == "Predict Risk":
    st.header("Predict Financial Risk for a Customer")

    with st.form("risk_prediction_form"):
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        income = st.number_input("Annual Income", min_value=0, value=50000)
        loan_amount = st.number_input("Loan Amount", min_value=0, value=10000)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700)
        employment_duration = st.number_input("Employment Duration (years)", min_value=0, value=5)
        loan_intent = st.selectbox("Loan Intent", ["personal", "education", "home", "business", "debt_consolidation", "medical"])
        loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])

        submitted = st.form_submit_button("Get Risk Prediction")

        if submitted:
            payload = {
                "age": age,
                "income": income,
                "loan_amount": loan_amount,
                "credit_score": credit_score,
                "employment_duration": employment_duration,
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
            }
            try:
                response = requests.post(f"{API_BASE_URL}/predict/risk", json=payload)
                response.raise_for_status() # Raise an exception for HTTP errors
                prediction_result = response.json()

                st.success("Prediction Successful!")
                st.write(f"**Loan Approval Probability:** {prediction_result["loan_approval_probability"]:.2f}")
                st.write(f"**Customer Credit Risk:** {prediction_result["customer_credit_risk"]}")
                st.write(f"**Default Likelihood:** {prediction_result["default_likelihood"]:.2f}")
                st.write(f"**Risk Score:** {prediction_result["risk_score"]:.2f}")

                st.subheader("SHAP Explainability")
                explanation_df = pd.DataFrame(prediction_result["explanation"].items(), columns=["Feature", "SHAP Value"])
                fig_shap = px.bar(explanation_df, x="SHAP Value", y="Feature", orientation=\'h\', title="Feature Contributions to Risk")
                st.plotly_chart(fig_shap, use_container_width=True)

            except requests.exceptions.RequestException as e:
                st.error(f"Error communicating with API: {e}. Please ensure the API is running and accessible.")
            except json.JSONDecodeError:
                st.error("Failed to decode JSON response from API.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

# --- Upload Data & Train Models Page ---
elif page_selection == "Upload Data & Train Models":
    st.header("Upload Financial Data and Train Models")
    st.write("Upload a CSV file with financial data to train new risk prediction models.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        try:
            file_content = uploaded_file.getvalue()
            files = {"file": ("financial_data.csv", file_content, "text/csv")}
            response = requests.post(f"{API_BASE_URL}/upload-and-train", files=files)
            response.raise_for_status()
            st.success(response.json()["message"])
        except requests.exceptions.RequestException as e:
            st.error(f"Error communicating with API: {e}. Please ensure the API is running and accessible.")
        except Exception as e:
            st.error(f"Error processing file or training models: {e}")
