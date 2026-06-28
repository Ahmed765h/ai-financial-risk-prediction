from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import sys
from typing import List, Dict, Any

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "models"))
from data_preprocessing import preprocess_data, load_data
from model_training import load_model

app = FastAPI(title="AI Financial Risk Prediction API", description="API for predicting financial risk.")

# Load pre-trained model and preprocessor (these would be trained and saved previously)
# For demonstration, we'll assume dummy files are available
# In a real scenario, these would be loaded from the models/ directory
# and the preprocessor from app/ or models/

# Placeholder for loading the actual model and preprocessor
# try:
#     model = load_model("models/best_model.pkl")
#     preprocessor = load_model("models/preprocessor.pkl")
#     feature_names = joblib.load("models/feature_names.pkl")
# except FileNotFoundError:
#     print("Warning: Model or preprocessor files not found. Using dummy for API.")
#     model = None
#     preprocessor = None
#     feature_names = []

class PredictionRequest(BaseModel):
    age: int
    income: int
    loan_amount: int
    credit_score: int
    employment_duration: int
    loan_intent: str
    loan_grade: str

class PredictionResponse(BaseModel):
    loan_approval_probability: float
    customer_credit_risk: str # e.g., Low, Medium, High
    default_likelihood: float
    risk_score: float
    explanation: Dict[str, float] = {}

@app.get("/", summary="Root")
async def read_root():
    return {"message": "Welcome to the AI Financial Risk Prediction API!"}

@app.post("/predict/risk", response_model=PredictionResponse, summary="Predict financial risk for a given customer")
async def predict_risk(request: PredictionRequest):
    # Dummy prediction for demonstration purposes
    # In a real application, you would use the loaded model and preprocessor
    # to make actual predictions.

    # Convert request to DataFrame for preprocessing (dummy)
    input_df = pd.DataFrame([request.dict()])

    # Simulate preprocessing and prediction
    # This part would use the actual preprocessor and model
    # For now, we'll use some simple logic
    loan_approval_probability = 0.75 if request.credit_score > 700 else 0.30
    default_likelihood = 1 - loan_approval_probability
    risk_score = (1 - loan_approval_probability) * 100

    if risk_score < 30:
        customer_credit_risk = "Low"
    elif risk_score < 60:
        customer_credit_risk = "Medium"
    else:
        customer_credit_risk = "High"

    # Dummy SHAP explanation
    explanation = {
        "credit_score": 0.4,
        "income": 0.3,
        "loan_amount": -0.2,
        "age": 0.1,
        "employment_duration": 0.1
    }

    return PredictionResponse(
        loan_approval_probability=loan_approval_probability,
        customer_credit_risk=customer_credit_risk,
        default_likelihood=default_likelihood,
        risk_score=risk_score,
        explanation=explanation
    )

@app.post("/upload-and-train", summary="Upload data, preprocess, and train models")
async def upload_and_train(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))

        # This would trigger the full ML pipeline: preprocess, train, log with MLflow
        # For now, just simulate success
        return {"message": "Data uploaded and training process initiated (simulated).", "rows_received": len(df)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {e}")

import io
