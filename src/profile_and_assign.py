from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. Fit K=4 K-Means on the three standardized features
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")
assert len(subscribers) == 2400, f"Expected 2,400 rows, got {len(subscribers)}"

cluster_cols = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(subscribers[cluster_cols])

chosen_k = 4
kmeans = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

# ==========================================
# 2. Profile each segment (churned is used ONLY for description)
# ==========================================

profile = (
    subscribers.groupby("segment_id")
    .agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)

# Identify Premium (highest mean monthly recharge) and At-Risk (highest churn rate)
premium_id = int(profile.loc[profile["mean_recharge"].idxmax(), "segment_id"])
at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])

# Assign descriptive business names dynamically based on cluster characteristics
segment_names = {}
recommended_actions = {}

for _, row in profile.iterrows():
    cid = int(row["segment_id"])
    if cid == premium_id:
        segment_names[cid] = "Premium"
        recommended_actions[cid] = (
            "Offer VIP loyalty perks, priority support, and annual lock-in upgrades "
            "to protect high ARPU without unnecessary discounting."
        )
    elif cid == at_risk_id:
        segment_names[cid] = "At-Risk"
        recommended_actions[cid] = (
            "Trigger early onboarding check-ins, auto-pay setup nudges, and targeted "
            "first-6-month retention offers before renewal lapses."
        )
    elif row["mean_hours"] < subscribers["hours_watched_per_week"].mean():
        segment_names[cid] = "Low-Usage Budget"
        recommended_actions[cid] = (
            "Send personalized content recommendations and low-cost regional/genre "
            "add-on trials to rebuild weekly viewing habit."
        )
    else:
        segment_names[cid] = "Steady Core"
        recommended_actions[cid] = (
            "Maintain standard engagement communications and cross-sell HD/sports "
            "packs during major live events."
        )

profile["segment_name"] = profile["segment_id"].map(segment_names)
profile["recommended_action"] = profile["segment_id"].map(recommended_actions)

print("\n--- K=4 Segment Profiles (Cluster IDs are arbitrary labels with no order) ---")
print(
    profile[
        [
            "segment_id",
            "segment_name",
            "size",
            "mean_tenure",
            "mean_hours",
            "mean_recharge",
            "churn_rate",
        ]
    ].to_string(
        index=False,
        formatters={
            "mean_tenure": "{:.2f}".format,
            "mean_hours": "{:.2f}".format,
            "mean_recharge": "{:.2f}".format,
            "churn_rate": "{:.2%}".format,
        },
    )
)

# ==========================================
# 3. Hand Assignment of New Subscriber vs kmeans.predict
# ==========================================

new_sub_raw = pd.DataFrame(
    [
        {
            "tenure_months": 4.0,
            "hours_watched_per_week": 15.0,
            "monthly_recharge_inr": 520.0,
        }
    ]
)

# Step A: Scale using fitted StandardScaler: z = (x - mean) / scale
means = scaler.mean_
scales = scaler.scale_
new_sub_scaled_manual = (new_sub_raw.values[0] - means) / scales
new_sub_scaled_sklearn = scaler.transform(new_sub_raw)[0]
assert np.allclose(new_sub_scaled_manual, new_sub_scaled_sklearn)

# Step B: Compute Euclidean distance ||z - centroid_k||_2 to every centroid
centroids = kmeans.cluster_centers_
distances = np.linalg.norm(centroids - new_sub_scaled_manual, axis=1)

dist_rows = []
for cid in range(chosen_k):
    dist_rows.append(
        {
            "segment_id": cid,
            "segment_name": segment_names[cid],
            "centroid_tenure_z": centroids[cid, 0],
            "centroid_hours_z": centroids[cid, 1],
            "centroid_recharge_z": centroids[cid, 2],
            "euclidean_distance": distances[cid],
        }
    )

dist_df = pd.DataFrame(dist_rows).sort_values("euclidean_distance").reset_index(drop=True)

hand_assigned_id = int(dist_df.loc[0, "segment_id"])
hand_assigned_name = dist_df.loc[0, "segment_name"]
predict_assigned_id = int(kmeans.predict(new_sub_scaled_sklearn.reshape(1, -1))[0])

assert hand_assigned_id == predict_assigned_id, (
    f"Mismatch! Hand={hand_assigned_id}, kmeans.predict={predict_assigned_id}"
)

print("\n--- Hand Assignment for New Subscriber (tenure=4, hours=15, recharge=520) ---")
print(
    f"Scaler means:  tenure={means[0]:.4f}, hours={means[1]:.4f}, recharge={means[2]:.4f}"
)
print(
    f"Scaler scales: tenure={scales[0]:.4f}, hours={scales[1]:.4f}, recharge={scales[2]:.4f}"
)
print(
    f"Scaled point z: [{new_sub_scaled_manual[0]:.4f}, "
    f"{new_sub_scaled_manual[1]:.4f}, {new_sub_scaled_manual[2]:.4f}]"
)
print("\nEuclidean distance to each centroid (sorted nearest first):")
print(
    dist_df.to_string(
        index=False,
        formatters={
            "centroid_tenure_z": "{:.4f}".format,
            "centroid_hours_z": "{:.4f}".format,
            "centroid_recharge_z": "{:.4f}".format,
            "euclidean_distance": "{:.4f}".format,
        },
    )
)
print(
    f"\nNearest centroid by hand: segment_id={hand_assigned_id} ({hand_assigned_name}) "
    f"at distance {dist_df.loc[0, 'euclidean_distance']:.4f}"
)
print(
    f"kmeans.predict output:    segment_id={predict_assigned_id} "
    f"({segment_names[predict_assigned_id]}) -> Exact Match: True"
)

# ==========================================
# 4. Save outputs/segments.csv (2,400 rows)
# ==========================================

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)
segments_out = subscribers[["subscriber_id", "segment_id", "segment_name"]].copy()

assert len(segments_out) == 2400
assert list(segments_out.columns) == ["subscriber_id", "segment_id", "segment_name"]

segments_path = output_dir / "segments.csv"
segments_out.to_csv(segments_path, index=False)

print(f"\nSaved {len(segments_out)} rows to {segments_path}:")
print(segments_out.head().to_string(index=False))