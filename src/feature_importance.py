
import pandas as pd
import joblib

# 1. Load the trained model
model = joblib.load("models/churn_model.pkl")

# 2. Get the preprocessing and classifier steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# 3. Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# 4. Get Logistic Regression coefficients
coefficients = classifier.coef_[0]

# 5. Create a feature importance table
importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# 6. Sort by coefficient
importance["Absolute_Importance"] = importance["Coefficient"].abs()

importance = importance.sort_values(
    by="Absolute_Importance",
    ascending=False
)

# 7. Display the top 15 features
print("\n========== TOP 15 CHURN FEATURES ==========")
print(importance.head(15).to_string(index=False))

# 8. Save results
importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")
