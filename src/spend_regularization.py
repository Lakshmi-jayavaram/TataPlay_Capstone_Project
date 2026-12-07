import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. Load data & check collinearity (all clean subscribers)
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")

collinear_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

corr_matrix = subscribers[collinear_cols].corr()

print("\n--- (a) Correlation Matrix of Viewing Features ---")
print(corr_matrix.round(3).to_string())

print("\nPairs with |r| > 0.90:")
high_corr_pairs = []
for i in range(len(collinear_cols)):
    for j in range(i + 1, len(collinear_cols)):
        c1, c2 = collinear_cols[i], collinear_cols[j]
        r_val = float(corr_matrix.loc[c1, c2])
        if abs(r_val) > 0.90:
            high_corr_pairs.append((c1, c2, r_val))
            print(f"  {c1} <-> {c2}: r = {r_val:.3f}")
        else:
            print(f"  [Below 0.90] {c1} <-> {c2}: r = {r_val:.3f}")

# ==========================================
# 2. Spend model on churned = 0 (Linear, Ridge, Lasso)
# ==========================================

retained = subscribers[subscribers["churned"] == 0].copy()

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

# Drop any rows where target is missing just in case
retained = retained.dropna(subset=spend_features + [target_col]).copy()

X = retained[spend_features]
y = retained[target_col].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(
    f"\n--- (b) Retained Subscribers (churned=0) Split ---\n"
    f"Train rows: {len(X_train)} | Test rows: {len(X_test)}"
)

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# 1) Ordinary Linear Regression
ols_pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]
)
ols_cv_r2 = float(cross_val_score(ols_pipe, X_train, y_train, cv=5, scoring="r2").mean())
ols_pipe.fit(X_train, y_train)
ols_pred = ols_pipe.predict(X_test)

# 2) Ridge Regression with GridSearchCV(cv=5, scoring="r2")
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
ridge_grid.fit(X_train, y_train)
best_ridge = ridge_grid.best_estimator_
ridge_pred = best_ridge.predict(X_test)

# 3) Lasso Regression with GridSearchCV(cv=5, scoring="r2")
lasso_grid = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Lasso(max_iter=10000, random_state=42)),
        ]
    ),
    param_grid={"model__alpha": alphas},
    cv=5,
    scoring="r2",
)
lasso_grid.fit(X_train, y_train)
best_lasso = lasso_grid.best_estimator_
lasso_pred = best_lasso.predict(X_test)


def summarize_regression(name, best_alpha, cv_r2, y_true, y_hat):
    return {
        "Model": name,
        "Best Alpha": best_alpha,
        "CV R2": round(float(cv_r2), 4),
        "Test R2": round(float(r2_score(y_true, y_hat)), 4),
        "Test MAE": round(float(mean_absolute_error(y_true, y_hat)), 2),
        "Test RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_hat))), 2),
    }


summary_df = pd.DataFrame(
    [
        summarize_regression("LinearRegression", "—", ols_cv_r2, y_test, ols_pred),
        summarize_regression(
            "Ridge",
            ridge_grid.best_params_["model__alpha"],
            ridge_grid.best_score_,
            y_test,
            ridge_pred,
        ),
        summarize_regression(
            "Lasso",
            lasso_grid.best_params_["model__alpha"],
            lasso_grid.best_score_,
            y_test,
            lasso_pred,
        ),
    ]
)

print("\n--- Spend Model Comparison (Predicting next_cycle_recharge_inr) ---")
print(summary_df.to_string(index=False))

# ==========================================
# 3. Inspect Lasso Zeroed Coefficients
# ==========================================

lasso_coefs = best_lasso.named_steps["model"].coef_
coef_table = pd.DataFrame(
    {
        "feature": spend_features,
        "ols_coef": ols_pipe.named_steps["model"].coef_,
        "ridge_coef": best_ridge.named_steps["model"].coef_,
        "lasso_coef": lasso_coefs,
    }
)
zero_features = coef_table.loc[coef_table["lasso_coef"] == 0.0, "feature"].tolist()

print("\n--- (c) Standardized Coefficients & Lasso Feature Selection ---")
print(coef_table.round(4).to_string(index=False))
print(f"Features with exact 0.0 coefficient in Lasso: {zero_features}")

# ==========================================
# 4. Coefficient Stability Experiment across 5 Subsamples (k = 0..4)
# ==========================================

hours_idx = spend_features.index("hours_watched_per_week")
ols_hours_coefs = []
ridge30_hours_coefs = []

for k in range(5):
    X_sub = X_train.sample(frac=0.80, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    p_ols = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    p_ols.fit(X_sub, y_sub)
    ols_hours_coefs.append(float(p_ols.named_steps["model"].coef_[hours_idx]))

    p_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30, random_state=42))])
    p_ridge.fit(X_sub, y_sub)
    ridge30_hours_coefs.append(float(p_ridge.named_steps["model"].coef_[hours_idx]))

ols_std_pop = float(np.std(ols_hours_coefs, ddof=0))
ridge_std_pop = float(np.std(ridge30_hours_coefs, ddof=0))
ols_std_samp = float(np.std(ols_hours_coefs, ddof=1))
ridge_std_samp = float(np.std(ridge30_hours_coefs, ddof=1))

print("\n--- (d) Stability Experiment: Coef of hours_watched_per_week (5 x 80% Subsamples) ---")
for k in range(5):
    print(
        f"Subsample k={k} -> LinearRegression coef: {ols_hours_coefs[k]:+.4f} | "
        f"Ridge(alpha=30) coef: {ridge30_hours_coefs[k]:+.4f}"
    )

print(
    f"\nPopulation std (ddof=0) -> LinearRegression: {ols_std_pop:.3f} | "
    f"Ridge(alpha=30): {ridge_std_pop:.3f}"
)
print(
    f"Sample std     (ddof=1) -> LinearRegression: {ols_std_samp:.3f} | "
    f"Ridge(alpha=30): {ridge_std_samp:.3f}"
)