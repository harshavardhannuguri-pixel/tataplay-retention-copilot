
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load the cleaned subscriber dataset
df = pd.read_csv("data/clean/subscribers.csv")

# 2. Select only the three required clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Check for missing values
if X.isnull().sum().any():
    raise ValueError("Missing values found in clustering features.")

# 3. Standardise the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Fit K-means for K = 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

# 5. Display the results
results_df = pd.DataFrame(results)

print("\nK-means Clustering Results")
print(results_df.round(4).to_string(index=False))

# 6. Save the results
os.makedirs("reports", exist_ok=True)
results_df.to_csv("reports/kmeans_metrics.csv", index=False)

# 7. Plot the elbow curve
plt.figure(figsize=(8, 5))
plt.plot(
    results_df["K"],
    results_df["Inertia"],
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("K-means Elbow Method")
plt.xticks(range(2, 9))
plt.grid(True)
plt.tight_layout()

plt.savefig("reports/kmeans_elbow.png")
plt.show()

print("\nSaved:")
print("reports/kmeans_metrics.csv")
print("reports/kmeans_elbow.png")
