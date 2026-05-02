import joblib
import pandas as pd

def predict_student():
    model = joblib.load("models/student_performance_model.pkl")

    student = {
        "gender": "Female",
        "school_type": "Government",
        "parent_edu": "UG",
        "prior_gpa": 7.5,
        "attendance_pct": 82,
        "quiz_avg": 70,
        "assign_avg": 75,
        "midterm": 68,
        "study_hours_wk": 12,
        "on_time_submit_pct": 85,
        "lms_logins_wk": 8,
        "forum_posts": 3,
        "commute_min": 30
    }

    df = pd.DataFrame([student])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    print("Prediction:", "Pass" if prediction == 1 else "Fail")
    print("Pass Probability:", round(probability * 100, 2), "%")

if __name__ == "__main__":
    predict_student()