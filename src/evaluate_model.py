import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def evaluate_model():
    df = pd.read_csv("data/students.csv")
    model = joblib.load("models/student_performance_model.pkl")

    X = df.drop(columns=[
        "student_id",
        "final_score",
        "final_grade_band",
        "passed"
    ])

    y = df["passed"]
    y_pred = model.predict(X)

    print("Accuracy:", accuracy_score(y, y_pred))
    print(classification_report(y, y_pred))

    cm = confusion_matrix(y, y_pred)

    os.makedirs("images", exist_ok=True)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("images/confusion_matrix.png")
    plt.show()

    feature_importance = model.named_steps["classifier"].feature_importances_
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": feature_importance
    }).sort_values(by="Importance", ascending=False).head(10)

    plt.figure(figsize=(10, 5))
    sns.barplot(data=importance_df, x="Importance", y="Feature")
    plt.title("Top 10 Important Features")
    plt.tight_layout()
    plt.savefig("images/feature_importance.png")
    plt.show()

if __name__ == "__main__":
    evaluate_model()