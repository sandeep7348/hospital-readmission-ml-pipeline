"""
FastAPI Deployment — Patient Readmission Risk Prediction
Run: uvicorn api:app --reload
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

app = FastAPI(title="Patient Readmission Risk API", version="1.0")

# Load model at startup
try:
    model = joblib.load("models/readmission_model.pkl")
except FileNotFoundError:
    model = None
    print("WARNING: Model not found. Train the pipeline first.")


class PatientData(BaseModel):
    race: str = "Caucasian"
    gender: str = "Female"
    age: int = 5            # ordinal 0-9 (mapped from age groups)
    time_in_hospital: int = 3
    num_lab_procedures: int = 40
    num_procedures: int = 1
    num_medications: int = 10
    number_outpatient: int = 0
    number_emergency: int = 0
    number_inpatient: int = 0
    number_diagnoses: int = 9
    num_medications_changed: int = 2
    on_insulin: int = 1
    polypharmacy: int = 0
    diag_1: str = "Circulatory"
    diag_2: str = "Endocrine"
    diag_3: str = "Respiratory"
    A1Cresult: str = "None"
    change: str = "No"
    diabetesMed: str = "Yes"


@app.get("/")
def root():
    return {"message": "Patient Readmission Risk Prediction API", "status": "running"}


@app.post("/predict")
def predict(data: PatientData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train pipeline first.")

    # Build input dataframe matching training features
    input_dict = data.dict()
    input_df = pd.DataFrame([input_dict])

    try:
        proba = model.predict_proba(input_df)[:, 1][0]
        prediction = int(proba >= 0.5)
        risk_level = "High" if proba >= 0.6 else "Medium" if proba >= 0.35 else "Low"

        return {
            "readmission_probability": round(float(proba), 4),
            "prediction": "Readmitted <30 days" if prediction == 1 else "Not Readmitted <30 days",
            "risk_level": risk_level,
            "recommendation": (
                "Immediate follow-up care recommended." if risk_level == "High"
                else "Schedule follow-up within 2 weeks." if risk_level == "Medium"
                else "Standard discharge protocol."
            )
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"model_loaded": model is not None, "status": "healthy"}
