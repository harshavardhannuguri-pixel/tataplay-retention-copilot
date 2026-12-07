
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# 1. Load dataset
df = pd.read_csv("data/clean/subscribers.csv")

# 2. Separate features and target
X = df.drop(columns=[
    "subscriber_id",
    "churned",
    "next_cycle_recharge_inr",
    "closure_request_logged"
])

y = df["churned"]

# 3. Keep the test set separate
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Identify feature types
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# 5. Create preprocessing pipelines
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 6. Create model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# 7. Set up 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 8. Evaluate using training data only
scores = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    n_jobs=-1
)

# 9. Display results
print("\n========== 5-FOLD CROSS-VALIDATION ==========")

for metric in ["accuracy", "precision", "recall", "f1"]:
    values = scores["test_" + metric]
    print(
        metric.upper(),
        "Mean:", round(values.mean(), 4),
        "Std:", round(values.std(), 4)
    )

# 10. Save results
results = pd.DataFrame({
    "Fold": range(1, 6),
    "Accuracy": scores["test_accuracy"],
    "Precision": scores["test_precision"],
    "Recall": scores["test_recall"],
    "F1 Score": scores["test_f1"]
})

import os
os.makedirs("reports", exist_ok=True)

results.to_csv(
    "reports/churn_cross_validation.csv",
    index=False
)

print("\nCross-validation report saved successfully!")
