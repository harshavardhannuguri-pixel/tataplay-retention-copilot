import joblib
import os
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pandas as pd

# Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select the five required features
features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# Calculate correlation matrix
correlation_matrix = df[features].corr()

print("\nCorrelation Matrix")
print(correlation_matrix.round(3).to_string())

# Find every pair with absolute correlation above 0.9
print("\nFeature Pairs with Absolute Correlation Above 0.9")

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                f"{features[i]} - {features[j]}: "
                f"{correlation:.3f}"
            )

# ==========================================
# TASK 3(b): SPEND PREDICTION MODELS
# ==========================================

# Use only subscribers who have not churned
active_df = df[df["churned"] == 0].copy()

# Seven required input features
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = active_df[spend_features]
y = active_df[target]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nSpend Model Dataset")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Define alpha values
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Store results
model_results = []

# ------------------------------------------
# 1. Linear Regression
# ------------------------------------------

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_pipeline.fit(X_train, y_train)
linear_predictions = linear_pipeline.predict(X_test)

model_results.append({
    "Model": "Linear Regression",
    "Best Alpha": "N/A",
    "CV R2": linear_cv_scores.mean(),
    "Test R2": r2_score(y_test, linear_predictions),
    "MAE": mean_absolute_error(y_test, linear_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test, linear_predictions))
})

# ------------------------------------------
# 2. Ridge Regression with GridSearchCV
# ------------------------------------------

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_
os.makedirs("models", exist_ok=True)
joblib.dump(best_ridge, "models/best_ridge_model.pkl")
print("Saved: models/best_ridge_model.pkl")
ridge_predictions = best_ridge.predict(X_test)

model_results.append({
    "Model": "Ridge Regression",
    "Best Alpha": ridge_grid.best_params_["model__alpha"],
    "CV R2": ridge_grid.best_score_,
    "Test R2": r2_score(y_test, ridge_predictions),
    "MAE": mean_absolute_error(y_test, ridge_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test, ridge_predictions))
})

# ------------------------------------------
# 3. Lasso Regression with GridSearchCV
# ------------------------------------------

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_
lasso_predictions = best_lasso.predict(X_test)

model_results.append({
    "Model": "Lasso Regression",
    "Best Alpha": lasso_grid.best_params_["model__alpha"],
    "CV R2": lasso_grid.best_score_,
    "Test R2": r2_score(y_test, lasso_predictions),
    "MAE": mean_absolute_error(y_test, lasso_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test, lasso_predictions))
})

# ------------------------------------------
# Display and save results
# ------------------------------------------

results_df = pd.DataFrame(model_results)

print("\nSpend Model Comparison")
print(results_df.round(4).to_string(index=False))

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/spend_model_results.csv",
    index=False
)

print("\nSaved: reports/spend_model_results.csv")

# ------------------------------------------
# Lasso coefficient analysis
# ------------------------------------------

lasso_coefficients = pd.DataFrame({
    "Feature": spend_features,
    "Coefficient": best_lasso.named_steps["model"].coef_
})

print("\nLasso Coefficients")
print(lasso_coefficients.to_string(index=False))

zero_features = lasso_coefficients.loc[
    lasso_coefficients["Coefficient"] == 0,
    "Feature"
].tolist()

print("\nFeatures removed by Lasso:")
print(zero_features)

lasso_coefficients.to_csv(
    "reports/lasso_coefficients.csv",
    index=False
)

print("Saved: reports/lasso_coefficients.csv")


# ==========================================
# TASK 3(d): COEFFICIENT STABILITY
# ==========================================

linear_coefficients = []
ridge_coefficients = []

for k in range(5):

    # Take a random 80% sample of training rows
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    # Linear Regression pipeline
    stability_linear = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    stability_linear.fit(X_sub, y_sub)

    linear_coef = stability_linear.named_steps["model"].coef_

    hours_index = spend_features.index("hours_watched_per_week")

    linear_coefficients.append(linear_coef[hours_index])

    # Ridge Regression pipeline with alpha=30
    stability_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    stability_ridge.fit(X_sub, y_sub)

    ridge_coef = stability_ridge.named_steps["model"].coef_

    ridge_coefficients.append(ridge_coef[hours_index])


# Calculate population standard deviation (ddof=0)
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nCoefficient Stability Experiment")
print("Linear Regression coefficients:", linear_coefficients)
print("Ridge Regression coefficients:", ridge_coefficients)

print("\nPopulation Standard Deviation (ddof=0)")
print(f"Linear Regression: {linear_std:.4f}")
print(f"Ridge Regression: {ridge_std:.4f}")

print("\nIs Ridge more stable?", ridge_std < linear_std)

# Save stability results
stability_results = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge Regression"],
    "Coefficient Std Dev": [linear_std, ridge_std],
    "Method": ["Population std (ddof=0)", "Population std (ddof=0)"]
})

stability_results.to_csv(
    "reports/coefficient_stability.csv",
    index=False
)

print("Saved: reports/coefficient_stability.csv")
