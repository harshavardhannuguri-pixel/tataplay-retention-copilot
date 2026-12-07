
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

# ==========================================
# 1. LOAD DATA AND SAVED MODELS
# ==========================================

df = pd.read_csv("data/clean/subscribers.csv")
segments = pd.read_csv("outputs/segments.csv")

churn_model = joblib.load("models/churn_model.pkl")
ridge_model = joblib.load("models/best_ridge_model.pkl")

os.makedirs("outputs", exist_ok=True)

# ==========================================
# 2. RECREATE THE PART B TEST SET
# ==========================================

churn_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

X = df[churn_features]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predict churn probabilities for the 480 test subscribers
churn_probabilities = churn_model.predict_proba(X_test)[:, 1]

test_scores = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": churn_probabilities,
    "churned": y_test.values
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

print("Part B test subscribers:", len(test_scores))
print("Saved: outputs/test_scores.csv")

# ==========================================
# 3. PREDICT NEXT-CYCLE RECHARGE
# ==========================================

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Retrieve all 480 test subscribers, including churned subscribers
test_subscribers = df.loc[X_test.index].copy()

predicted_recharge = ridge_model.predict(
    test_subscribers[spend_features]
)

revenue_data = pd.DataFrame({
    "subscriber_id": test_subscribers["subscriber_id"].values,
    "predicted_next_recharge_inr": predicted_recharge
})

# ==========================================
# 4. CALCULATE REVENUE AT RISK
# ==========================================

priority = test_scores.merge(
    revenue_data,
    on="subscriber_id"
)

priority = priority.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

priority["revenue_at_risk_inr"] = (
    priority["churn_probability"] *
    priority["predicted_next_recharge_inr"]
)

# Select the 15 highest-risk subscribers
priority = priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Required output columns and order
priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# ==========================================
# 5. SAVE AND DISPLAY RESULTS
# ==========================================

priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

total_revenue_at_risk = priority[
    "revenue_at_risk_inr"
].sum()

actual_churners = int(priority["churned"].sum())

print("\nTop 15 Retention Priority Subscribers")
print(priority.round(2).to_string(index=False))

print("\nRevenue at Risk Summary")
print("Number of priority subscribers:", len(priority))
print(f"Total revenue at risk: INR {total_revenue_at_risk:.2f}")
print("Actually churned subscribers:", actual_churners)

print("\nSaved: outputs/retention_priority.csv")

if actual_churners >= 9:
    print("SUCCESS: At least 9 of the 15 subscribers actually churned.")
else:
    print("WARNING: Fewer than 9 of the 15 subscribers actually churned.")
