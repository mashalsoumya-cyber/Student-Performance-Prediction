from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Student Performance Prediction API")

model = joblib.load("models/student_performance_model.pkl")

class StudentData(BaseModel):
    gender: str
    school_type: str
    parent_edu: str
    prior_gpa: float
    attendance_pct: float
    quiz_avg: float
    assign_avg: float
    midterm: float
    study_hours_wk: float
    on_time_submit_pct: float
    lms_logins_wk: int
    forum_posts: int
    commute_min: int

@app.get("/")
def home():
    return {"message": "Student Performance Prediction API is running"}

@app.post("/predict")
def predict(data: StudentData):
    input_df = pd.DataFrame([data.dict()])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if probability >= 0.75:
        risk_level = "Low Risk"
        suggestion = "Student is performing well. Continue current learning plan."
    elif probability >= 0.50:
        risk_level = "Medium Risk"
        suggestion = "Student needs improvement in consistency and practice."
    else:
        risk_level = "High Risk"
        suggestion = "Student needs mentoring, attendance improvement, and extra support."

    return {
        "prediction": "Pass" if prediction == 1 else "Fail",
        "pass_probability": round(probability * 100, 2),
        "risk_level": risk_level,
        "suggestion": suggestion
    }