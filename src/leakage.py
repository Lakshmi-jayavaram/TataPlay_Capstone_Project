import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==========================================
# (a) Build modelling table as of 2026-03-31
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# Also load raw subscribers only if needed for exact raw values;
# subscribers.csv has 2,400 deduplicated rows and churned target.
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
as_of_date = pd.Timestamp("2026-03-31")

# Filter recharges up to as_of_date (and last 6 months if applicable;
# using recharges on or before as_of_date for counts and recency)
r_valid = recharges[recharges["recharge_date"].notna() & (recharges["recharge_date"] <= as_of_date)].copy()

success_df = r_valid[r_valid["status"] == "success"]
failed_df = r_valid[r_valid["status"] == "failed"]

n_success_map = success_df.groupby("subscriber_id").size()
n_failed_map = failed_df.groupby("subscriber_id").size()
last_success_map = success_df.groupby("subscriber_id")["recharge_date"].max()

df = subscribers.copy()
df["n_success_6m"] = df["subscriber_id"].map(n_success_map).fillna(0).astype(int)
df["n_failed_6m"] = df["subscriber_id"].map(n_failed_map).fillna(0).astype(int)

last_success_dt = df["subscriber_id"].map(last_success_map)
df["recency_days"] = (as_of_date - last_success_dt).dt.days.astype("float64")

print("Missing recency_days count:", int(df["recency_days"].isna().sum()))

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

leaky_numeric = ["next_cycle_recharge_inr"]
leaky_categorical = ["closure_request_logged"]

target_col = "churned"
y = df[target_col].astype(int)

# ==========================================
# (b) Three-way stratified split (1440 / 480 / 480)
# ==========================================

X_all = df[numeric_features + categorical_features + leaky_numeric + leaky_categorical].copy()

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_all,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,  # 0.25 * 0.80 = 0.20 of total
    stratify=y_train_val,
    random_state=42,
)

print(
    f"Split sizes -> Train: {len(X_train)} (churners={int(y_train.sum())}), "
    f"Val: {len(X_val)} (churners={int(y_val.sum())}), "
    f"Test: {len(X_test)} (churners={int(y_test.sum())})"
)
print("\n--- Three-Way Split Purpose & Test Set Rule ---")
print("Train set: Used to fit preprocessing steps and train candidate models.")
print("Validation set: Used to tune hyperparameters, select models/thresholds, and check feature behavior without touching the test set.")
print("Test set: Used strictly for final, one-time unbiased evaluation after all modeling decisions are locked.")
# ==========================================
# (c) Leakage experiment (with vs without leaky columns)
# ==========================================

def evaluate_model(num_cols, cat_cols, label):
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )
    clf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    clf.fit(X_train[num_cols + cat_cols], y_train)
    val_preds = clf.predict(X_val[num_cols + cat_cols])
    acc = accuracy_score(y_val, val_preds)
    f1 = f1_score(y_val, val_preds, pos_label=1)
    print(f"[{label}] Validation Accuracy: {acc:.4f} | Churn F1: {f1:.4f}")
    return acc, f1

leaky_acc, leaky_f1 = evaluate_model(
    numeric_features + leaky_numeric,
    categorical_features + leaky_categorical,
    "WITH LEAKAGE",
)

clean_acc, clean_f1 = evaluate_model(
    numeric_features,
    categorical_features,
    "WITHOUT LEAKAGE (CLEAN)",
)

# Save clean modelling table to SQLite if desired
with sqlite3.connect("data/tataplay.db") as conn:
    model_table = df[["subscriber_id", target_col] + numeric_features + categorical_features]
    model_table.to_sql("modelling_table", conn, if_exists="replace", index=False)
print("\n--- Why the Leaky Model Cannot Be Shipped ---")
print("At prediction time in production, these post-outcome or future billing signals are either unavailable or missing in a way that reflects churn already occurring rather than predicting it ahead of time.")
print("Shipping a model that relies on these leaky columns would cause sharp performance degradation on live subscribers and result in wasted retention spend.")    