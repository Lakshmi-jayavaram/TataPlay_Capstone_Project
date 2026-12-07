import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
# Shared leak-free preprocessor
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
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


def make_pipeline(estimator):
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", estimator),
        ]
    )


# ==========================================
# 1. Majority-class baseline (always "stays" = 0)
# ==========================================

dummy_pipe = make_pipeline(DummyClassifier(strategy="most_frequent"))
dummy_pipe.fit(X_train, y_train)
dummy_val_pred = dummy_pipe.predict(X_val)

print("\n--- Majority-Class Baseline (Validation) ---")
print(f"Accuracy: {accuracy_score(y_val, dummy_val_pred):.3f}")
print(f"Churn F1: {f1_score(y_val, dummy_val_pred, pos_label=1, zero_division=0):.3f}")

# ==========================================
# 2. Logistic Regression pipeline
# ==========================================

lr_pipe = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
lr_pipe.fit(X_train, y_train)
lr_val_pred = lr_pipe.predict(X_val)

print("\n--- LogisticRegression(max_iter=1000) (Validation) ---")
print(f"Accuracy:  {accuracy_score(y_val, lr_val_pred):.3f}")
print(f"Precision: {precision_score(y_val, lr_val_pred, pos_label=1, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_val, lr_val_pred, pos_label=1, zero_division=0):.3f}")
print(f"Churn F1:  {f1_score(y_val, lr_val_pred, pos_label=1, zero_division=0):.3f}")

# ==========================================
# 3. Unrestricted Decision Tree vs Default Random Forest
# ==========================================

dt_pipe = make_pipeline(DecisionTreeClassifier(random_state=42))
dt_pipe.fit(X_train, y_train)
dt_train_acc = accuracy_score(y_train, dt_pipe.predict(X_train))
dt_val_f1 = f1_score(y_val, dt_pipe.predict(X_val), pos_label=1, zero_division=0)

rf_pipe = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42))
rf_pipe.fit(X_train, y_train)
rf_train_acc = accuracy_score(y_train, rf_pipe.predict(X_train))
rf_val_f1 = f1_score(y_val, rf_pipe.predict(X_val), pos_label=1, zero_division=0)

print("\n--- Unrestricted Decision Tree vs Default Random Forest ---")
print(f"DecisionTreeClassifier (unrestricted) -> Train Acc: {dt_train_acc:.3f} | Val Churn F1: {dt_val_f1:.3f}")
print(f"RandomForestClassifier (n_estimators=100) -> Train Acc: {rf_train_acc:.3f} | Val Churn F1: {rf_val_f1:.3f}")

# ==========================================
# 4. Decision Tree max_depth sweep (1 to 10)
# ==========================================

print("\n--- DecisionTreeClassifier max_depth Sweep (1 to 10) ---")
print(f"{'max_depth':>9} | {'Train Acc':>9} | {'Val Churn F1':>12}")
print("-" * 38)

best_depth = None
best_val_f1 = -1.0

for depth in range(1, 11):
    sweep_pipe = make_pipeline(
        DecisionTreeClassifier(max_depth=depth, random_state=42)
    )
    sweep_pipe.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, sweep_pipe.predict(X_train))
    va_f1 = f1_score(y_val, sweep_pipe.predict(X_val), pos_label=1, zero_division=0)
    print(f"{depth:>9} | {tr_acc:>9.3f} | {va_f1:>12.3f}")
    if va_f1 > best_val_f1:
        best_val_f1 = va_f1
        best_depth = depth

print(f"\nBest validation churn F1 at max_depth={best_depth}: {best_val_f1:.3f}")

print("\n--- Overfitting Explanation ---")
print(
    "The widening gap between rising training accuracy and falling validation F1 at higher depths "
    "shows the model is memorizing training examples and noise rather than learning generalizable churn patterns."
)
print(
    "A greedy decision tree makes locally optimal splits at each node without looking ahead, so deeper splits "
    "isolate small or noisy subscriber subsets in the training data and hurt out-of-sample generalization."
)