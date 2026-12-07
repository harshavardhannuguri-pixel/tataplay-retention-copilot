 
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load dataset
df = pd.read_csv("data/clean/subscribers.csv")

# Separate features and target
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "next_cycle_recharge_inr",
    "closure_request_logged"
])

y = df["churned"]

# Use the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load saved model
model = joblib.load("models/churn_model.pkl")

# Generate predictions
predictions = model.predict(X_test)

# Calculate metrics
results = {
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Score": [
        accuracy_score(y_test, predictions),
        precision_score(y_test, predictions),
        recall_score(y_test, predictions),
        f1_score(y_test, predictions)
    ]
}

# Save report
report = pd.DataFrame(results)

import os
os.makedirs("reports", exist_ok=True)

report.to_csv("reports/churn_evaluation.csv", index=False)

print("\nCHURN MODEL EVALUATION REPORT")
print(report.to_string(index=False))

print("\nReport saved to reports/churn_evaluation.csv")
