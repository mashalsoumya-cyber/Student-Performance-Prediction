# Student Performance Prediction System

## Project Overview

This project predicts whether a student is likely to pass or fail based on academic and behavioral features such as attendance, quiz marks, assignment score, study hours, LMS logins, and previous GPA.

## Objective

To build an industry-oriented machine learning system that helps identify at-risk students early and supports academic intervention.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- FastAPI
- Uvicorn
- Joblib

## Features Used

- Gender
- School type
- Parent education
- Previous GPA
- Attendance percentage
- Quiz average
- Assignment average
- Midterm score
- Study hours per week
- On-time submission percentage
- LMS logins per week
- Forum posts
- Commute time

## Project Structure

```bash
Student-Performance-Prediction/
│
├── data/
├── notebooks/
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── models/
├── outputs/
├── images/
├── serving/
│   └── app.py
├── README.md
├── requirements.txt
└── main.py