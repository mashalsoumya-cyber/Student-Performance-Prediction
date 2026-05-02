import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_student_data(n=1000):
    data = {
        "student_id": range(1, n + 1),
        "gender": np.random.choice(["Male", "Female"], n),
        "school_type": np.random.choice(["Government", "Private"], n),
        "parent_edu": np.random.choice(["School", "UG", "PG"], n),
        "prior_gpa": np.round(np.random.uniform(4, 10, n), 2),
        "attendance_pct": np.round(np.random.uniform(40, 100, n), 2),
        "quiz_avg": np.round(np.random.uniform(20, 100, n), 2),
        "assign_avg": np.round(np.random.uniform(30, 100, n), 2),
        "midterm": np.round(np.random.uniform(20, 100, n), 2),
        "study_hours_wk": np.round(np.random.uniform(1, 25, n), 2),
        "on_time_submit_pct": np.round(np.random.uniform(30, 100, n), 2),
        "lms_logins_wk": np.random.randint(0, 20, n),
        "forum_posts": np.random.randint(0, 10, n),
        "commute_min": np.random.randint(5, 90, n)
    }

    df = pd.DataFrame(data)

    df["final_score"] = (
        df["prior_gpa"] * 5
        + df["attendance_pct"] * 0.18
        + df["quiz_avg"] * 0.20
        + df["assign_avg"] * 0.20
        + df["midterm"] * 0.25
        + df["study_hours_wk"] * 0.8
        + df["on_time_submit_pct"] * 0.10
        + df["lms_logins_wk"] * 0.5
        + df["forum_posts"] * 0.4
        - df["commute_min"] * 0.05
    ) / 2.2

    df["final_score"] = np.clip(df["final_score"], 0, 100).round(2)
    df["passed"] = np.where(df["final_score"] >= 50, 1, 0)

    def grade(score):
        if score >= 85:
            return "A"
        elif score >= 70:
            return "B"
        elif score >= 55:
            return "C"
        elif score >= 40:
            return "D"
        else:
            return "F"

    df["final_grade_band"] = df["final_score"].apply(grade)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/students.csv", index=False)

    print("Dataset generated successfully!")
    print(df.head())

if __name__ == "__main__":
    generate_student_data()