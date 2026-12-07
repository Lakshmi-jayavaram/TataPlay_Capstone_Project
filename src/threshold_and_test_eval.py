import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==========================================
# 1. Build modelling table & three-way split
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
# 2. Leak-free ColumnTransformer & CV Tuning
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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_grid = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    ),
    param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
lr_grid.fit(X_train, y_train)
best_lr = lr_grid.best_estimator_

rf_grid = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", RandomForestClassifier(random_state=42)),
        ]
    ),
    param_grid={
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)
best_rf = rf_grid.best_estimator_

# ==========================================
# 3. Validation Cost Threshold Sweep (0.10 to 0.90)
# ==========================================

FN_COST = 1200  # missed churner
FP_COST = 300   # needless retention offer

thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)


def find_best_threshold(model, X_v, y_v, model_name):
    probs = model.predict_proba(X_v)[:, 1]
    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_v, preds).ravel()
        cost = int(FN_COST * fn + FP_COST * fp)
        rows.append(
            {
                "threshold": float(t),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "cost": cost,
            }
        )
    curve_df = pd.DataFrame(rows)
    # Pick cheapest threshold on validation curve (tie-break by lower threshold / higher recall)
    best_row = curve_df.sort_values(by=["cost", "threshold"], ascending=[True, True]).iloc[0]

    print(f"\n--- {model_name}: Validation Threshold Cost Sweep ---")
    print(curve_df.to_string(index=False))
    print(
        f"Best validation threshold for {model_name}: {best_row['threshold']:.2f} "
        f"(Validation Cost: INR {int(best_row['cost']):,})"
    )
    return float(best_row["threshold"]), int(best_row["cost"]), curve_df


rf_best_t, rf_val_cost, rf_curve = find_best_threshold(
    best_rf, X_val, y_val, "Tuned Random Forest"
)
lr_best_t, lr_val_cost, lr_curve = find_best_threshold(
    best_lr, X_val, y_val, "Tuned Logistic Regression"
)

# ==========================================
# 4. Select Model by Validation Cost Only
# ==========================================

if rf_val_cost <= lr_val_cost:
    selected_name = "Tuned Random Forest"
    selected_model = best_rf
    selected_t = rf_best_t
    selected_val_cost = rf_val_cost
else:
    selected_name = "Tuned Logistic Regression"
    selected_model = best_lr
    selected_t = lr_best_t
    selected_val_cost = lr_val_cost

print(
    f"\nSelected model (chosen strictly by lowest validation cost): "
    f"{selected_name} at threshold {selected_t:.2f} (Val Cost = INR {selected_val_cost:,})"
)

# ==========================================
# 5. One-Time Evaluation on Held-Out Test Set
# ==========================================

def evaluate_on_test(model, threshold, X_te, y_te, label):
    probs = model.predict_proba(X_te)[:, 1]
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()
    prec = precision_score(y_te, preds, pos_label=1, zero_division=0)
    rec = recall_score(y_te, preds, pos_label=1, zero_division=0)
    f1 = f1_score(y_te, preds, pos_label=1, zero_division=0)
    cost = int(FN_COST * fn + FP_COST * fp)
    return {
        "model": label,
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "cost": cost,
    }


rf_test_res = evaluate_on_test(best_rf, rf_best_t, X_test, y_test, "Tuned Random Forest")
lr_test_res = evaluate_on_test(best_lr, lr_best_t, X_test, y_test, "Tuned Logistic Regression")

n_test = len(y_test)
test_churners = int(y_test.sum())
test_non_churners = n_test - test_churners

no_action_cost = FN_COST * test_churners            # 1200 * 103 = 123,600
offer_all_cost = FP_COST * test_non_churners        # 300 * 377  = 113,100

print("\n--- Held-Out Test Set Evaluation (One-Time Evaluation) ---")
for res in [rf_test_res, lr_test_res]:
    pct_no_action = 100.0 * res["cost"] / no_action_cost
    print(
        f"{res['model']} (t={res['threshold']:.2f}) -> "
        f"TN={res['tn']}, FP={res['fp']}, FN={res['fn']}, TP={res['tp']} | "
        f"Precision={res['precision']:.3f}, Recall={res['recall']:.3f}, F1={res['f1']:.3f} | "
        f"Cost=INR {res['cost']:,} ({pct_no_action:.1f}% of No-Action cost)"
    )

print(f"Reference Policy - No Action (alert nobody):      Cost = INR {no_action_cost:,}")
print(f"Reference Policy - Offer Everybody (alert all):   Cost = INR {offer_all_cost:,}")

# Verify acceptance criteria on selected model
sel_res = rf_test_res if selected_name == "Tuned Random Forest" else lr_test_res
assert sel_res["cost"] <= 0.60 * no_action_cost, "Selected model test cost exceeds 60% of no-action cost!"
assert sel_res["recall"] >= 0.55, "Selected model test recall below 0.55!"
assert sel_res["f1"] >= 0.50, "Selected model test F1 below 0.50!"
print("\nAll test-set acceptance checks passed for the selected model.")