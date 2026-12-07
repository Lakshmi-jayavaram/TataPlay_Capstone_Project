from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. Load clean data & Part B/C artifacts
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

assert len(test_scores) == 480, f"Expected 480 test rows, got {len(test_scores)}"
assert len(segments) == 2400, f"Expected 2,400 segment rows, got {len(segments)}"

# ==========================================
# 2. Refit best Ridge spend pipeline on churned = 0 train rows
# ==========================================

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
target_col = "next_cycle_recharge_inr"

retained = subscribers[subscribers["churned"] == 0].dropna(
    subset=spend_features + [target_col]
).copy()

X_ret = retained[spend_features]
y_ret = retained[target_col].astype(float)

X_train_ret, _, y_train_ret, _ = train_test_split(
    X_ret, y_ret, test_size=0.20, random_state=42
)

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
ridge_grid = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(random_state=42)),
        ]
    ),
    param_grid={"model__alpha": alphas},
    cv=5,
    scoring="r2",
)
ridge_grid.fit(X_train_ret, y_train_ret)
best_ridge = ridge_grid.best_estimator_

print(
    f"Best Ridge alpha for spend prediction: "
    f"{ridge_grid.best_params_['model__alpha']}"
)

# ==========================================
# 3. Predict next-cycle recharge & Revenue at Risk for all 480 test subscribers
# ==========================================

# Join test_scores (480 test subscribers) with subscriber features and segment names
test_df = (
    test_scores[["subscriber_id", "churn_probability", "churned"]]
    .merge(
        subscribers[["subscriber_id"] + spend_features],
        on="subscriber_id",
        how="left",
    )
    .merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
    )
)

assert len(test_df) == 480, f"Merge altered row count: {len(test_df)}"
assert test_df["segment_name"].notna().all(), "Missing segment_name after merge!"

test_df["predicted_next_recharge_inr"] = np.round(
    best_ridge.predict(test_df[spend_features]), 2
)
test_df["revenue_at_risk_inr"] = np.round(
    test_df["churn_probability"] * test_df["predicted_next_recharge_inr"], 2
)

# ==========================================
# 4. Select Top 15 by revenue_at_risk_inr & Export
# ==========================================

priority_cols = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]

top15 = (
    test_df.sort_values("revenue_at_risk_inr", ascending=False)
    .head(15)[priority_cols]
    .reset_index(drop=True)
)

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)
priority_path = output_dir / "retention_priority.csv"
top15.to_csv(priority_path, index=False)

total_rar_top15 = float(top15["revenue_at_risk_inr"].sum())
actual_churners_top15 = int(top15["churned"].sum())

assert actual_churners_top15 >= 9, (
    f"Expected at least 9 actual churners in top 15, got {actual_churners_top15}"
)

print(f"\n--- Top 15 Test Subscribers by Revenue at Risk ---")
print(top15.to_string(index=False))
print(f"\nSaved {len(top15)} rows to: {priority_path}")
print(f"Sum of Revenue at Risk (Top 15): INR {total_rar_top15:,.2f}")
print(
    f"Actual churners among Top 15: {actual_churners_top15} of 15 "
    f"({actual_churners_top15 / 15:.1%}, vs. 21.4% overall base rate)"
)