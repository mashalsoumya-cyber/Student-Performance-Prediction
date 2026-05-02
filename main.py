import os

print("Student Performance Prediction System")
print("------------------------------------")
print("1. Generate synthetic dataset")
print("2. Train ML model")
print("3. Evaluate model")
print("4. Predict sample student")

choice = input("Enter your choice: ")

if choice == "1":
    os.system("python src/generate_data.py")
elif choice == "2":
    os.system("python src/train_model.py")
elif choice == "3":
    os.system("python src/evaluate_model.py")
elif choice == "4":
    os.system("python src/predict.py")
else:
    print("Invalid choice")