
import pandas as pd

results = {
    "Model": [
        "Baseline",
        "Logistic Regression"
    ],
    "Accuracy": [
        0.7854,
        0.74375
    ],
    "Precision": [
        0.0,
        0.445652
    ],
    "Recall": [
        0.0,
        0.796117
    ],
    "F1 Score": [
        0.0,
        0.571429
    ]
}

df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(df.to_string(index=False))

df.to_csv("reports/model_comparison.csv", index=False)

print("\nComparison saved to reports/model_comparison.csv")
