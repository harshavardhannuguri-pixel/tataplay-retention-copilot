import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load clean subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Fit scaler and K-means with K=4
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment_id"] = kmeans.fit_predict(X_scaled)

# Profile each segment
profile = df.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] *= 100

print("\nK=4 Segment Profiles")
print(profile.round(2).to_string(index=False))

# Assign the new subscriber by hand
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber)

# Calculate Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nNew Subscriber: Manual Distance Calculation")

for segment_id, distance in enumerate(distances):
    print(f"Segment {segment_id}: distance = {distance:.4f}")

nearest_segment = int(np.argmin(distances))
predicted_segment = int(kmeans.predict(new_scaled)[0])

print("\nNearest segment by hand:", nearest_segment)
print("KMeans predict result:", predicted_segment)
print("Do they agree?", nearest_segment == predicted_segment)

# Display nearest and second-nearest distances
sorted_distances = np.sort(distances)

print("Nearest distance:", round(sorted_distances[0], 4))
print("Second-nearest distance:", round(sorted_distances[1], 4))


# 8. Assign business names to the four segments
segment_names = {
    0: "Budget Casual Viewers",
    1: "Loyal Regular Viewers",
    2: "Premium - High-Value Viewers",
    3: "At-Risk - Newer Subscribers"
}

df["segment_name"] = df["segment_id"].map(segment_names)

# 9. Save the segment assignment file
os.makedirs("outputs", exist_ok=True)

segments_output = df[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments_output.to_csv(
    "outputs/segments.csv",
    index=False
)

print("\nSegment file saved successfully!")
print("Total subscribers:", len(segments_output))
print(segments_output.head(10).to_string(index=False))
print("\nFile: outputs/segments.csv")
