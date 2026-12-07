import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==========================================
# Build modelling table & three-way split
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
as_of_date = pd.Timestamp("2026-03-31")

r_valid = recharges[
    recharges["recharge_date"].notna() & (recharges["recharge_date"] <= as_of_date)
].copy()

success_df = r_valid[r_valid["status"] == "success"]
failed_df = r_valid[r_valid["status"] == "failed"]

n_success_map = success_df.groupby("subscriber_id").size()
n_failed_map = failed_df.groupby("subscriber_id").size()
last_success_map = success_df.groupby("subscriber_id")["recharge_date"].max()

df = subscribers.copy()
df["n_success_6m"] = df["subscriber_id"].map(n_success_map).fillna(0).astype(int)
df["n_failed_6m"] = df["subscriber_id"].map(n_failed_map).fillna(0).astype(int)
df["recency_days"] = (
    as_of_date - df["subscriber_id"].map(last_success_map)
).dt.days.astype("float64")

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

y = df["churned"].astype(int)
X = df[numeric_features + categorical_features].copy()

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
)

# ==========================================
# Leak-free ColumnTransformer (fit on train only)
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    remainder="drop",
)

# Fit strictly on training rows
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Inspect learned imputer & scaler values
num_pipe_fitted = preprocessor.named_transformers_["num"]
imputer_fitted = num_pipe_fitted.named_steps["imputer"]
scaler_fitted = num_pipe_fitted.named_steps["scaler"]

age_idx = numeric_features.index("age")
tenure_idx = numeric_features.index("tenure_months")

learned_median_age = float(imputer_fitted.statistics_[age_idx])
scaler_mean_tenure = float(scaler_fitted.mean_[tenure_idx])
full_data_mean_tenure = float(df["tenure_months"].mean())
n_output_cols = int(X_train_processed.shape[1])

# Confirm zero missing values remain after transformation
train_nan_count = int(np.isnan(X_train_processed).sum())
val_nan_count = int(np.isnan(X_val_processed).sum())
test_nan_count = int(np.isnan(X_test_processed).sum())

assert train_nan_count == 0, f"Found {train_nan_count} NaNs in X_train_processed"
assert val_nan_count == 0, f"Found {val_nan_count} NaNs in X_val_processed"
assert test_nan_count == 0, f"Found {test_nan_count} NaNs in X_test_processed"

print("\n--- Preprocessing Summary (Fit on Train Only) ---")
print(f"Output columns: {n_output_cols}")
print(f"Learned median age (imputer): {learned_median_age:.1f}")
print(f"Scaler mean tenure_months (train): {scaler_mean_tenure:.2f}")
print(f"Full-data mean tenure_months: {full_data_mean_tenure:.2f}")
print(
    "Why they differ: The scaler computes its mean only on the 1,440 training rows "
    "to prevent data leakage, whereas the full-data mean averages across all 2,400 "
    "subscribers including validation and test rows."
)
print(
    f"Missing values remaining after transform -> "
    f"Train: {train_nan_count}, Val: {val_nan_count}, Test: {test_nan_count}"
)