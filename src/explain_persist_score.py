from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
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

feature_cols = numeric_features + categorical_features
y = df["churned"].astype(int)

# Preserve subscriber_id alongside features so test_scores.csv maps cleanly
df_train_val, df_test, y_train_val, y_test = train_test_split(
    df[["subscriber_id"] + feature_cols],
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)
df_train, df_val, y_train, y_val = train_test_split(
    df_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42,
)

X_train = df_train[feature_cols].copy()
X_val = df_val[feature_cols].copy()
X_test = df_test[feature_cols].copy()

# ==========================================
# 2. Leak-free Preprocessor & CV Tuning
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

# Pick cheapest validation threshold per model
FN_COST, FP_COST = 1200, 300
thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)


def get_best_val_threshold(model):
    probs = model.predict_proba(X_val)[:, 1]
    best_t, best_cost = None, float("inf")
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        cost = int(FN_COST * fn + FP_COST * fp)
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, best_cost


rf_t, rf_val_cost = get_best_val_threshold(best_rf)
lr_t, lr_val_cost = get_best_val_threshold(best_lr)

if rf_val_cost <= lr_val_cost:
    selected_pipeline = best_rf
    selected_threshold = rf_t
    selected_name = "Tuned Random Forest"
else:
    selected_pipeline = best_lr
    selected_threshold = lr_t
    selected_name = "Tuned Logistic Regression"

# ==========================================
# (a) Explainability: RF Feature Importances & LR Coefficients
# ==========================================

rf_feature_names = best_rf.named_steps["prep"].get_feature_names_out()
rf_importances = best_rf.named_steps["model"].feature_importances_

rf_imp_df = (
    pd.DataFrame({"feature": rf_feature_names, "importance": rf_importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

print("\n--- (a) Top 5 Random Forest Features (get_feature_names_out()) ---")
print(rf_imp_df.head(5).to_string(index=False))

lr_feature_names = best_lr.named_steps["prep"].get_feature_names_out()
lr_coefs = best_lr.named_steps["model"].coef_[0]

lr_coef_df = pd.DataFrame({"feature": lr_feature_names, "coefficient": lr_coefs})
key_lr_features = [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m",
    "num__recency_days",
    "cat__auto_renew_Yes",
]
lr_selected_coefs = lr_coef_df[lr_coef_df["feature"].isin(key_lr_features)].copy()
lr_selected_coefs["sign"] = np.where(lr_selected_coefs["coefficient"] >= 0, "positive (+)", "negative (-)")

print("\n--- Selected Logistic Regression Coefficients & Signs ---")
print(lr_selected_coefs.to_string(index=False))

# ==========================================
# (b) Persist Model with joblib & Verify Exact Reproduction
# ==========================================

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

model_path = output_dir / "churn_model.joblib"
joblib.dump(selected_pipeline, model_path)

reloaded_pipeline = joblib.load(model_path)

orig_test_probs = selected_pipeline.predict_proba(X_test)[:, 1]
orig_test_preds = (orig_test_probs >= selected_threshold).astype(int)

reloaded_test_probs = reloaded_pipeline.predict_proba(X_test)[:, 1]
reloaded_test_preds = (reloaded_test_probs >= selected_threshold).astype(int)

assert np.array_equal(orig_test_probs, reloaded_test_probs), "Reloaded probabilities differ!"
assert np.array_equal(orig_test_preds, reloaded_test_preds), "Reloaded binary predictions differ!"

print(f"\n--- (b) Model Persistence Verification ---")
print(f"Saved selected pipeline ({selected_name}) to: {model_path}")
print("Reloaded pipeline reproduces original test probabilities and binary predictions identically: True")

# ==========================================
# (c) Write outputs/test_scores.csv (480 rows)
# ==========================================

scores_path = output_dir / "test_scores.csv"
test_scores_df = pd.DataFrame(
    {
        "subscriber_id": df_test["subscriber_id"].values,
        "churn_probability": np.round(orig_test_probs, 6),
        "churned": y_test.values,
    }
)

assert len(test_scores_df) == 480, f"Expected 480 rows, got {len(test_scores_df)}"
assert list(test_scores_df.columns) == ["subscriber_id", "churn_probability", "churned"]

test_scores_df.to_csv(scores_path, index=False)

print(f"\n--- (c) Test Scores Export ---")
print(f"Saved {len(test_scores_df)} test rows to: {scores_path}")
print(test_scores_df.head().to_string(index=False))