"""
FastAPI service for the loan default risk model.

Run locally:
    uvicorn main:app --reload

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI —
that's your demo interface, no separate frontend needed.
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Loan Default Risk API",
    description="Predicts probability of loan default using a trained XGBoost model.",
    version="1.0.0",
)

model = joblib.load("model.pkl")
feature_columns = joblib.load("feature_columns.pkl")


class LoanApplication(BaseModel):
    person_age: int = Field(..., example=28)
    person_income: float = Field(..., example=55000)
    person_home_ownership: str = Field(..., example="RENT")
    person_emp_length: float = Field(..., example=4.0)
    loan_intent: str = Field(..., example="EDUCATION")
    loan_grade: str = Field(..., example="B")
    loan_amnt: float = Field(..., example=10000)
    loan_int_rate: float = Field(..., example=11.5)
    loan_percent_income: float = Field(..., example=0.18)
    cb_person_default_on_file: str = Field(..., example="N")
    cb_person_cred_hist_length: int = Field(..., example=5)


class PredictionResponse(BaseModel):
    default_probability: float
    predicted_class: int
    risk_label: str


def encode_input(payload: LoanApplication) -> pd.DataFrame:
    raw = pd.DataFrame([payload.dict()])
    encoded = pd.get_dummies(raw)
    # Align to the exact columns the model was trained on; anything
    # missing (e.g. a category not present in this single row) becomes 0
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    return encoded


@app.get("/")
def health_check():
    return {"status": "ok", "message": "Loan Default Risk API is running"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: LoanApplication):
    X = encode_input(payload)

    proba = float(model.predict_proba(X)[0][1])
    predicted_class = int(model.predict(X)[0])
    risk_label = "High Risk" if predicted_class == 1 else "Low Risk"

    return PredictionResponse(
        default_probability=round(proba, 4),
        predicted_class=predicted_class,
        risk_label=risk_label,
    )
