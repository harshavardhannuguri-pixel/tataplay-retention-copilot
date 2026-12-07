
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load the subscriber dataset
df = pd.read_csv("data/clean/subscribers.csv")

# 2. Separate target variable
y = df["churned"]

# 3. Split the data
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "next_cycle_recharge_inr",
    "closure_request_logged"
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Create a simple baseline model
baseline = DummyClassifier(strategy="most_frequent")

# 5. Train the baseline
baseline.fit(X_train, y_train)

# 6. Make predictions
predictions = baseline.predict(X_test)

# 7. Evaluate the baseline
print("\n========== BASELINE MODEL RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))

print("\nBaseline prediction completed!")
    