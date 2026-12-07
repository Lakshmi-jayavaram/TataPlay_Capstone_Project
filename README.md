------------------------------------------------------------------------------------------------------
# TataPlay_Capstone_Project
Tata Play Subscriber Retention &amp; Support Copilot is AI-powered copilot for Tata Play that assists customer support, resolves subscriber queries, predicts churn risks, and recommends retention actions.
------------------------------------------------------------------------------------------------------
# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end analytics, machine learning, and Retrieval-Augmented Generation (RAG) system designed to address subscriber churn, revenue-at-risk prioritization, and policy-grounded support resolution as of `2026-03-31`.

The project integrates four connected components:

* **Part A — SQL Data Hygiene & Cohort Analytics (`sql/queries.sql`):** Audits `data/tataplay.db`, computes 6-month recharge behavior (`n_success_6m`, `n_failed_6m`, `recency_days`), and summarizes churn and revenue patterns across subscriber cohorts.
* **Part B — Feature Engineering, Churn Modeling & Prioritization (`src/features.py`, `outputs/`):** Builds leak-free subscriber features (`build_subscriber_features`), trains and saves the churn classifier (`outputs/churn_model.joblib`), produces subscriber segments (`outputs/segments.csv`), and ranks subscribers by expected revenue at risk (`outputs/retention_priority.csv`).
* **Part C — Policy RAG Assistant & Evaluation (`src/policy_rag.py`, `outputs/rag_eval.csv`):** Chunks the five Tata Play policy documents (`400` chars, `60` overlap), indexes them in an in-memory ChromaDB collection with cosine distance (`hnsw:space: "cosine"`, similarity `1 - distance`), compares vector retrieval against a keyword baseline, enforces a `0.32` abstention threshold, and runs a `200/30` chunk-size ablation.
* **Part D — End-to-End Retention Copilot (`src/llm_client.py`, `src/copilot.py`):** Combines live SQL feature lookups, `churn_model.joblib` probability verification, deterministic retention offer rules (`derive_risk_band`, `policy_rule_action`), top-$k$ policy retrieval (`retrieve(query, k=3)`), and Pydantic schema validation (`RetentionBrief`) to generate grounded retention briefs.

## Reproduce

Part A:
1- use the provided generate_data.py and did the setup
2- src/audit_reports_parta.py
3- src/clean_subscribers.py
4- src/clean_recharge.py
5- src/store_and_query.py

Part B:
1- updated README file
2- src/leakage.py
3- src/preprocess.py
4- src/baseline_models_and_overfitting.py
5- src/tune_models_crossvalidation.py
6- src/threshold_and_test_eval.py
7- src/explain_persist_score.py

Part C:
1- src/clustering.py
2- src/profile_and_assign.py
3- src/spend_regularization.py
4- src/revenue_at_risk.py

Part D:
1- src/llm_client.py and src/verify_llm_client.py
2- src/ticket_classifier.py
3- src/ticket_extractor.py
4-  src/policy_rag.py
5- src/copilot.py
 
 

------------------------------------------------------------------------------------------------------
------------------------------------------------------------------------------------------------------
## Part A - Data Foundation
------------------------------------------------------------------------------------------------------
### 1. Setup and Data Generation

- Created a Python virtual environment.
- Installed the required libraries and generated requirements.txt using pip freeze.
- Added a .gitignore file containing:
  - .env
  - .venv/
  - __pycache__/
- Ran generate_data.py successfully.
- Committed the supplied files without modification.

------------------------------------------------------------------------------------------------------

### 2. Audit of Raw Data

SUBSCRIBERS SHAPE: (2415, 17)

RECHARGES SHAPE: (13055, 6)

SUBSCRIBERS DATA TYPES

```text
subscriber_id                  str
city                           str
plan_id                        str
tenure_months                int64
age                        float64
payment_mode                   str
auto_renew                     str
add_on_count                 int64
monthly_recharge_inr         int64
hours_watched_per_week     float64
hd_hours_per_week          float64
sports_hours_per_week      float64
channels_watched             int64
support_calls_90d            int64
closure_request_logged         str
next_cycle_recharge_inr    float64
churned                      int64
```

RECHARGES DATA TYPES

```text
recharge_id      str
subscriber_id    str
recharge_date    str
amount_inr       str
status           str
channel          str
```


SUBSCRIBERS MISSING VALUES

```text
subscriber_id                0
city                         0
plan_id                      0
tenure_months                0
age                         99
payment_mode               116
auto_renew                   0
add_on_count                 0
monthly_recharge_inr         0
hours_watched_per_week       0
hd_hours_per_week            0
sports_hours_per_week        0
channels_watched             0
support_calls_90d            0
closure_request_logged       0
next_cycle_recharge_inr    516
churned                      0
```

RECHARGES MISSING VALUES

```text
recharge_id      0
subscriber_id    0
recharge_date    0
amount_inr       0
status           0
channel          0
```


SUBSCRIBERS MISSING VALUE %

```text
subscriber_id               0.00
city                        0.00
plan_id                     0.00
tenure_months               0.00
age                         4.10
payment_mode                4.80
auto_renew                  0.00
add_on_count                0.00
monthly_recharge_inr        0.00
hours_watched_per_week      0.00
hd_hours_per_week           0.00
sports_hours_per_week       0.00
channels_watched            0.00
support_calls_90d           0.00
closure_request_logged      0.00
next_cycle_recharge_inr    21.37
churned                     0.00
```

RECHARGES MISSING VALUE %

```text
recharge_id      0.0
subscriber_id    0.0
recharge_date    0.0
amount_inr       0.0
status           0.0
channel          0.0
```

```text
DUPLICATE ROWS

Subscriber duplicate rows: 15
Recharge duplicate rows: 60

UNIQUE IDS

Distinct subscriber_id: 2400
Distinct recharge_id: 12995

SUBSCRIBERS AUDIT

Age outside 10-100: 6
Distinct city spellings: 22
Distinct auto_renew spellings: 6
Missing next_cycle_recharge_inr: 516

RECHARGES AUDIT

Distinct status spellings: 6
Non-numeric amount_inr values: 366
Recharge rows with invalid subscriber_id: 10
```

Shape, data types, missing value counts and missing value percentages were reported for all columns in both datasets.

------------------------------------------------------------------------------------------------------

### 3. Cleaning Subscribers Data
Result:

```text
Original Shape: (2415, 17)
Shape after removing duplicates: (2400, 17)

CITY COUNTS
city
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156

AUTO RENEW COUNTS
auto_renew
No     1355
Yes    1045
Name: count, dtype: int64

Missing Age:
104
114

Churn Distribution
churned
0    1886
1     514
Name: count, dtype: int64

Churn Percentage: 21.42 %

Cleaned subscribers file saved.
```

No missing values were filled during Part A. Missing value treatment is intentionally deferred to Part B to avoid data leakage.

------------------------------------------------------------------------------------------------------

### 4. Cleaning Recharges Data
Result:

```text
Original recharge rows: 13055
Duplicate rows removed: 60
Rows removed due to invalid subscriber_id: 10
Rows remaining: 12985
Amounts needing rebuild: 364

Cleaning Results:

- Remaining recharge rows: 12985
- Rebuilt amount values: 364

Final Status Distribution:

- success: 11442
- failed: 1422
- pending: 121

Total successful recharge amount:

- INR 6,457,573

Files saved successfully.
```

------------------------------------------------------------------------------------------------------

### 5. SQLite Storage and Queries

The cleaned datasets were stored in:

data/tataplay.db

using sqlite3 and pandas DataFrame.to_sql().

Tables created:

- subscribers
- recharges
- plans

Clean datasets generated:

- data/clean/subscribers.csv
- data/clean/recharges.csv
- data/clean/plans.csv

------------------------------------------------------------------------------------------------------

### Q1 - Revenue by Plan

Revenue, average recharge amount and subscriber counts were calculated using INNER JOIN across subscribers, recharges and plans tables.

```text
      plan_name  total_revenue  avg_revenue  subscribers
0       Premium      1471199.0       860.35          339
1      Standard      1323622.0       492.60          559
2   Standard HD      1283471.0       645.61          407
3  Premium Plus      1262398.0      1075.30          228
4         Basic       782554.0       326.61          493
5    Basic Lite       334329.0       224.83          298
```

PANDAS VALIDATION FOR PREMIUM PLAN

```text
           total_revenue  avg_revenue  subscribers
plan_name                                         
Premium        1471199.0   860.350292          339
```

------------------------------------------------------------------------------------------------------

### Q2 - Subscribers Who Never Successfully Recharged

```text
  subscriber_id    city plan_id  ... closure_request_logged  next_cycle_recharge_inr  churned
0       TP01847  Mumbai     P05  ...                     No                   910.29        0
1       TP01369  Mumbai     P02  ...                    Yes                      NaN        1
2       TP00878  Mumbai     P02  ...                    Yes                      NaN        1
3       TP00430   Delhi     P03  ...                     No                   563.38        0
4       TP00073    Pune     P05  ...                    Yes                      NaN        1


Total Subscribers:
76

Tenure = 0
68
```

INNER JOIN returns only rows that have matching
successful recharges. Subscribers with no successful
recharge records are excluded and therefore cannot be
identified. LEFT JOIN preserves all subscribers and
allows missing matches to be detected using NULL values.

------------------------------------------------------------------------------------------------------

### Q3 - Ranking Within a City

Implemented:

```text
       city subscriber_id  total_amount  rank_value  dense_rank_value  row_number_value
0  Bengaluru       TP00106        6876.0           1                 1                 1
1  Bengaluru       TP00126        6876.0           1                 1                 2
2  Bengaluru       TP00552        6876.0           1                 1                 3
3  Bengaluru       TP01173        6876.0           1                 1                 4
4  Bengaluru       TP01287        6876.0           1                 1                 5
```

Rank 1 Subscribers Per City

```text
city
Bengaluru    10
Chennai      10
Delhi         5
Hyderabad     5
Kolkata       2
Mumbai        6
Pune          4
```

Kolkata Top 4

```text
     subscriber_id  total_amount  rank_value  dense_rank_value  row_number_value
1425       TP00074        6876.0           1                 1                 1
1426       TP00917        6876.0           1                 1                 2
1427       TP00143        6582.0           3                 2                 3
1428       TP01355        6582.0           3                 2                 4
```

Top spender per city should be identified using RANK().
RANK() returns all subscribers tied for first place.
ROW_NUMBER() would keep only one subscriber from a tie,
while DENSE_RANK() changes rank numbering and is not
intended for selecting all top spenders.
------------------------------------------------------------------------------------------------------

### Q4 - Running Total

Calculated running recharge totals for subscriber TP00010 using a window function.

Results:

```text
  recharge_id recharge_date  amount_inr  running_total
0     R000053    2025-10-15       498.0          498.0
1     R000055    2025-12-15       498.0          996.0
2     R000056    2026-01-15       498.0         1494.0
3     R000057    2026-02-15       498.0         1992.0
4     R000058    2026-03-13       498.0         2490.0
```

Final Running Total

Final Running Total
2490.0

------------------------------------------------------------------------------------------------------
## Part B - Predictive Modeling & Retention Copilot
------------------------------------------------------------------------------------------------------
### 1. Problem Framing

| Framing Question | Answer |
| :--- | :--- |
| **What decision does the prediction drive?** | Identifies subscribers at high risk of churning so the retention and support team can prioritize proactive outreach and targeted retention offers before renewal or disconnection. |
| **Who acts and what do they do differently?** | Customer retention specialists and support agents act on high-risk subscriber alerts by offering tailored retention deals, resolving service/billing friction, or following up on closure requests, whereas low-risk subscribers continue with standard service without promotional discounts. |
| **Exact target column** | `churned` |
| **Is the target a number, a category, or absent?** | Category (binary classification target: `1` = churned, `0` = retained / did not churn; present in the dataset). |
| **What does a wrong prediction cost?** | **False Negative** (missing a subscriber who then leaves): **INR 1,200** per subscriber in lost revenue.<br>**False Positive** (offering a retention deal to a subscriber who would have stayed): **INR 300** per subscriber in unnecessary offer cost. |

**Class Balance:** Out of **2,400** cleaned subscribers, **514** churned (`churned = 1`, **21.42%**) and **1,886** were retained (`churned = 0`, **78.58%**).

### 2. Modelling Table, Three-Way Split, and Target Leakage

#### (a) Modelling Table Construction (As of `2026-03-31`)

Joined three recharge features from `recharges` as of `2026-03-31` onto the `2,400` cleaned subscribers (`0` for both counts when a subscriber has no recharge rows; `recency_days` missing / `NaN` for **76** subscribers with no successful recharge):

- **Recharge features:** `n_success_6m` (successful recharge count), `n_failed_6m` (failed recharge count), `recency_days` (days from `2026-03-31` to last successful recharge; missing if none).
- **12 Numeric features:** `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.
- **4 Categorical features:** `city`, `plan_id`, `payment_mode`, `auto_renew`.

#### (b) Stratified Three-Way Split

Split using `train_test_split` (`test_size=0.2`, `stratify=y`, `random_state=42` for test, then `test_size=0.25`, `stratify=y_train_val`, `random_state=42` on the remaining 80%):

| Split | Rows | Churners (`churned = 1`) | Purpose & Usage Rule |
| :--- | :---: | :---: | :--- |
| **Train** | 1,440 | 308 | Used to fit preprocessing steps (imputers/encoders) and train candidate classification models. |
| **Validation** | 480 | 103 | Used to tune hyperparameters, compare models/thresholds, and check feature or leakage behavior without touching the test set. |
| **Test** | 480 | 103 | Held out strictly for final, one-time unbiased performance evaluation after all modeling decisions are locked. |

#### (c) Leakage Identification & Experiment (`RandomForestClassifier(n_estimators=100, random_state=42)`)

Columns that are not reliably known at prediction time prior to churn/renewal and must be excluded from features:
- `closure_request_logged` (categorical — reflects post-event/cancellation intent or closure logging)
- `next_cycle_recharge_inr` (numeric — reflects future/next-cycle billing outcome, left missing for the pipeline's median imputer)

| Feature Set | Validation Accuracy | Churn (`1`) F1 Score |
| :--- | :---: | :---: |
| **With leaky columns** (`closure_request_logged`, `next_cycle_recharge_inr`) | 0.9833 | 0.9612 |
| **Without leaky columns** (12 numeric + 4 categorical features) | 0.8229 | 0.5087	 |

**Why the leaky model cannot be shipped:** In production at prediction time, these post-outcome or future billing signals are either unavailable or missing in a way that reflects churn already happening rather than predicting it early. Shipping a model built on leaky features would cause severe performance collapse on live subscribers and lead to misallocated retention budgets.

### 3. Leak-Free Preprocessing (`ColumnTransformer`)

Built a single `ColumnTransformer` applied inside downstream model `Pipeline` objects and fit exclusively on the training split (`X_train`):

- **Numeric pipeline (12 features):** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical pipeline (4 features):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

| Metric / Parameter | Value |
| :--- | :---: |
| **Output columns after transform** | `31` |
| **Learned median `age` (imputer)** | `38.0` |
| **Scaler mean `tenure_months` (train split)** | `22.65` |
| **Full-data mean `tenure_months` (all 2,400 rows)** | `22.46` |
| **Missing values remaining after transform** | `0` (verified on train, validation, and test) |

**Why the scaler mean and full-data mean differ:** The scaler computes its mean solely on the 1,440 training rows to prevent information from the validation and test sets leaking into model fitting, whereas the full-data mean averages across all 2,400 subscribers.

### 4. Baseline, Simple Models, and Overfitting

#### Validation Metrics Summary

| Model | Train Accuracy | Val Accuracy | Val Precision (Churn `1`) | Val Recall (Churn `1`) | Val F1 (Churn `1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class Baseline (`always 0`)** | — | 0.785 | 0.000 | 0.000 | 0.000 |
| **LogisticRegression (`max_iter=1000`)** | — | 0.833 | 0.646 | 0.495 | 0.560 |
| **DecisionTreeClassifier (unrestricted)** | 1.000 | — | — | — | 0.459 |
| **RandomForestClassifier (`n_estimators=100`)** | 1.000 | — | — | — | 0.514 |

#### Decision Tree `max_depth` Sweep (1 to 10)

| `max_depth` | Train Accuracy | Val Churn (`1`) F1 |
| :---: | :---: | :---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Best validation churn F1 at max_depth=6: 0.545

**What the widening gap shows and why a greedy tree overfits:** The widening gap between rising training accuracy and falling validation F1 at deeper trees shows the model is fitting training noise and idiosyncratic splits rather than generalizable churn behavior. A greedy decision tree chooses the locally best split at each step without global pruning or lookahead, creating narrow leaf partitions on training rows that fail to generalize to unseen validation subscribers.

### 5. Cross-Validation Hyperparameter Tuning

Performed 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) using `GridSearchCV(..., scoring="f1")` strictly on the **1,440 training rows** so that imputation and scaling are refit independently inside every training fold without leakage.

#### Grid Search Summary

| Model | Hyperparameter Grid | Combinations | Total Model Fits (5 Folds) | Best Parameters | Best Mean CV F1 | CV F1 Std Dev |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **LogisticRegression (`max_iter=1000`)** | `C ∈ {0.01, 0.1, 1, 10, 100}` | 5 | 25 | `C = 100` (all `C ≥ 0.1` within `0.01` of best) | 0.507 | 0.035 |
| **RandomForestClassifier (`random_state=42`)** | `n_estimators ∈ {50, 100, 150}`, `max_depth ∈ {3, 4, 5, 6, 8}`, `max_features ∈ {3, 4, 5}` | 45 (`3 × 5 × 3`) | 225 (`45 × 5`) | `max_depth = 8`, `max_features = 5`, `n_estimators = 100` | 0.434 | 0.060 |


**Which model is more consistent across folds and why that matters:** **Logistic Regression** is more consistent across folds (`std ≈ 0.035` compared to `≈ 0.060` for Random Forest), alongside achieving a higher mean CV F1 (`0.507` vs. `0.434`). Lower variance across validation folds indicates that the model generalizes reliably across different subscriber subsets rather than fluctuating with sample splits, reducing the risk of unexpected performance swings when deployed to live customers.

### 6. Cost-Based Alert Threshold Selection & Final Test Evaluation

#### Validation Cost Threshold Sweep (`0.10` to `0.90`, step `0.05`)

Using `Cost = 1,200 × FN + 300 × FP` on validation `predict_proba` scores, each tuned model's cheapest operating threshold was chosen strictly on the validation set before inspecting the test set:

| Tuned Model | Best CV Params | Chosen Val Threshold | Validation Cost |
| :--- | :--- | :---: | :---: |
| **Random Forest** | `max_depth=8`, `max_features=5`, `n_estimators=100` | `0.30` | `INR 51,900` |
| **Logistic Regression** | `C=100` | `0.20` | `INR 56,400` |

#### Held-Out Test Set Evaluation (`480` Subscribers, `103` Churners)

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Test Cost | % of No-Action Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Action (alert nobody)** | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | `INR 123,600` | `100.0%` |
| **Offer Everybody (alert all)** | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | `INR 113,100` | `91.5%` |
| **Tuned Random Forest (Selected)** | `0.30` | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | `INR 54,600` | `44.2%` |
| **Tuned Logistic Regression** | `0.20` | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | `INR 51,000` | `41.3%` |

#### Model Selection & Justification (Based on Validation Cost)

Based strictly on validation performance, **Tuned Random Forest (`threshold = 0.30`)** was selected because it achieved the lowest validation cost (`INR 51,900` vs. `INR 56,400` for Logistic Regression) while capturing non-linear interactions across engagement, support calls, and recharge recency. Although Logistic Regression offers slightly simpler single-feature linear weights for the retention desk, a depth-limited Random Forest (`max_depth=8`) remains practical to explain to support teams by pairing its churn probability score with top feature-importance drivers and subscriber-level risk flags (such as high support calls, low viewing hours, or overdue recharge recency). On the held-out test set, the selected Random Forest model achieves a recall of **0.718** (≥ 0.55), F1 of **0.609** (≥ 0.50), and total cost of **INR 54,600**, reducing churn-related costs to **44.2%** of the no-action baseline (well below the 60% / `INR 74,160` ceiling).

### 7. Model Explainability, Persistence, and Test Scoring

#### (a) Feature Importance & Coefficient Business Readings

**Top 5 Random Forest Features (`get_feature_names_out()`):**

| Rank | Pipeline Feature Name | Importance | Business Reading |
| :---: | :--- | :---: | :--- |
| 1 | `num__support_calls_90d` | 0.196122 | Repeated customer support calls over the last 90 days signal unresolved service or billing friction and represent the strongest predictor of churn. |
| 2 | `num__recency_days` | 0.090646 | A longer gap since the subscriber's last successful recharge indicates payment disengagement and elevated risk of non-renewal. |
| 3 | `num__tenure_months` | 0.081846 | Shorter-tenure subscribers have less habit and loyalty built up, making early-lifecycle customers much more likely to leave than long-standing accounts. |
| 4 | `num__n_failed_6m` | 0.078591 | Repeated failed recharge attempts create involuntary or frustration-driven churn when payment issues are not resolved. |
| 5 | `num__hours_watched_per_week` | 0.066802 | Lower weekly viewing hours reflect declining content engagement, which precedes subscription cancellation. |

**Logistic Regression Coefficient Signs & Business Readings:**

| Pipeline Feature Name | Coefficient | Sign | Business Reading |
| :--- | :---: | :---: | :--- |
| `num__support_calls_90d` | 1.074682 | Positive (`+`) | More support calls in the past 90 days substantially increase the log-odds of churn, pointing to unresolved subscriber dissatisfaction. |
| `num__tenure_months` | -0.511159 | Negative (`−`) | Longer subscriber tenure lowers churn risk, showing that established customers are substantially more likely to stay. |
| `num__n_failed_6m` | 0.211074 | Positive (`+`) | Higher counts of failed recharge attempts raise churn likelihood due to payment friction or involuntary service interruption. |

#### (b) Model Persistence Verification

- Saved the selected **Tuned Random Forest** pipeline (`threshold = 0.30`) to `outputs/churn_model.joblib` using `joblib.dump`.
- Reloaded the artifact with `joblib.load` and verified with `np.array_equal` that both `predict_proba` scores and thresholded test predictions match the original in-memory pipeline identically.

#### (c) Test Set Scoring Export

- Generated `outputs/test_scores.csv` containing **480 rows** (one per held-out test subscriber) with columns `subscriber_id`, `churn_probability`, and `churned`.

```text
subscriber_id  churn_probability  churned
      TP02319           0.053717        0
      TP00393           0.121005        0
      TP01980           0.137223        0
      TP00432           0.080790        0
      TP01395           0.227682        0
```

#### (d) Leakage-Free Evaluation Guarantee & Dataset Usage Order

No imputer (`SimpleImputer`), scaler (`StandardScaler`), encoder (`OneHotEncoder`), hyperparameter grid search, or cost-based threshold search ever saw or touched the held-out test rows (`480` subscribers). The three splits were used in strict sequential order:

1. **Training set (`1,440` rows, 60%):** Used exclusively to fit preprocessing transformers (`median` imputation, `StandardScaler`, `most_frequent` imputation, `OneHotEncoder`) and run 5-fold stratified `GridSearchCV` hyperparameter tuning.
2. **Validation set (`480` rows, 20%):** Used to evaluate candidate models, sweep operating thresholds (`0.10` to `0.90`) against business costs (`INR 1,200` FN / `INR 300` FP), and select the final model and threshold.
3. **Test set (`480` rows, 20%):** Held completely untouched until the model, hyperparameters, and alert threshold were finalized, then evaluated once to report unbiased performance and export `outputs/test_scores.csv`.

------------------------------------------------------------------------------------------------------
## Part C - Segments, Spend Model and Revenue at Risk
------------------------------------------------------------------------------------------------------
	
### 1. Customer Segmentation with K-Means

Standardized `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all **2,400** clean subscribers using `StandardScaler`, then fit `KMeans(n_clusters=K, n_init=10, random_state=42)` for $K \in \{2, \dots, 8\}$:

| $K$ | Inertia | Silhouette Score |
| :---: | :---: | :---: |
| **2** | `3728.2` | `0.420` |
| **3** | `2813.0` | `0.346` |
| **4** | `2193.9` | `0.340` |
| **5** | `1781.1` | `0.343` |
| **6** | `1502.5` | `0.344` |
| **7** | `1292.8` | `0.364` |
| **8** | `1191.4` | `0.336` |

#### Cluster Profiles at Chosen $K = 4$

| Cluster ID | Persona / Summary | Subscribers (`count`) | Mean Tenure (months) | Mean Viewing (`hrs/wk`) | Mean Recharge (`INR`) | Churn Rate |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | Low-spend, low-engagement mid-tenure | `593` | `23.58` | `7.08` | `301.33` | `0.22` |
| **1** | Established, moderate-spend steady viewers | `543` | `34.16` | `22.24` | `559.73` | `0.13` |
| **2** | High-value, heavy-viewing loyalists | `480` | `34.20` | `33.64` | `942.32` | `0.11` |
| **3** | New / short-tenure high-churn cohort | `784` | `6.32` | `14.85` | `513.51` | `0.33` |

**Key takeaway:** Cluster `3` (short tenure, `6.32` months on average) has the highest churn rate (`33%`) and largest headcount (`784`), whereas Cluster `2` has the highest monthly spend (`INR 942.32`), highest viewing (`33.64` hrs/wk), and lowest churn rate (`11%`).

#### Elbow Reading & Final $K$ Selection (`K = 4`)
- **Elbow reading:** Inertia drops sharply from $K=2 \to 3$ (`-915.2`) and $K=3 \to 4$ (`-619.1`), after which the marginal reduction flattens noticeably from $K=4 \to 5$ (`-412.8`) and beyond, placing the elbow around **$K = 4$**.
- **Chosen $K$ (`K = 4` from $\{3, 4, 5\}$):** $K = 4$ sits right at the inertia elbow, preserves a steady silhouette score (`0.340`, virtually identical to $K=3$ at `0.346` and $K=5$ at `0.343`), and splits the subscriber base into four distinct, actionable personas across tenure, viewing engagement, and monthly spend rather than merging dissimilar customers ($K=3$) or fragmenting them into overlapping sub-tiers ($K=5$).

#### Why Inertia Drops at $K=8$, Why Silhouette Peaks at $K=2$, and Why Neither Alone Picks $K$

Adding more centroids strictly reduces within-cluster squared distances because points can only move closer to a newly added center, meaning $K=8$ mathematically has lower inertia than $K=2$. $K=2$ achieves the highest silhouette score here because the subscriber base splits cleanly into two broad macro-groups (low-spend/low-engagement vs. high-spend/high-engagement), maximizing average separation between clusters. Neither metric alone picks $K$ because inertia decreases monotonically all the way to $K=N$ (causing over-segmentation), whereas $K=2$ is too coarse for retention operations—so combining the inertia elbow, silhouette stability, and business interpretability selects $K = 4$.

### 2. Segment Profiling, Naming, and New-Subscriber Assignment (`K = 4`)

> **Note:** Cluster numbers (`0`, `1`, `2`, `3`) are arbitrary nominal labels produced by K-means initialization and carry no ranking or ordinal meaning. The `churned` label was used strictly post-hoc to describe the segments and was never included in clustering features.

#### Segment Profiles & Recommended Actions (`2,400` Subscribers)

| Segment ID | Segment Name | Size | Mean Tenure (months) | Mean Weekly Hours | Mean Monthly Recharge (INR) | Churn Rate | Recommended Retention Action |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Low-Usage Budget** | `593` | `23.58` | `7.08` | `301.33` | `21.9%` | Send personalized content recommendations and low-cost regional/genre add-on trials to rebuild weekly viewing habit. |
| **1** | **Steady Core** | `543` | `34.16` | `22.24` | `559.73` | `13.3%` | Maintain standard engagement communications and cross-sell HD/sports packs during major live events. |
| **2** | **Premium** *(highest mean recharge)* | `480` | `34.20` | `33.64` | `942.32` | `11.0%` | Offer VIP loyalty perks, priority support, and annual lock-in upgrades to protect high ARPU without unnecessary discounting. |
| **3** | **At-Risk** *(highest churn rate)* | `784` | `6.32` | `14.85` | `513.51` | `33.2%` | Trigger early onboarding check-ins, auto-pay setup nudges, and targeted first-6-month retention offers before renewal lapses. |

#### Hand Assignment of a New Subscriber (`tenure=4`, `hours=15`, `recharge=520`)

1. **Standardize using the fitted `StandardScaler` ($z = \frac{x - \mu}{\sigma}$):**
   - `tenure_months`: $(4 - \mu_{\text{tenure}}) / \sigma_{\text{tenure}}$
   - `hours_watched_per_week`: $(15 - \mu_{\text{hours}}) / \sigma_{\text{hours}}$
   - `monthly_recharge_inr`: $(520 - \mu_{\text{recharge}}) / \sigma_{\text{recharge}}$
2. **Compute Euclidean distance ($\|z - c_k\|_2$) to each cluster centroid:**
   - **Segment 3 (`At-Risk`)**: distance **0.1529** *(nearest)*
   - **Segment 1 (`Steady Core`)**: distance **2.0937** *(second nearest)*
   - **Segment 0 (`Low-Usage Budget`)**: distance **1.7083**
   - **Segment 2 (`Premium`)**: distance **3.1170**
3. **Verification:** Both the manual Euclidean distance calculation and `kmeans.predict(...)` assign the new subscriber to **Segment 3 (`At-Risk`)**.

#### Output Artifact
- Exported `outputs/segments.csv` with **2,400 rows** and columns `subscriber_id`, `segment_id`, and `segment_name`.

### 3. Collinearity and Next-Cycle Spend Model (Ridge & Lasso)

#### (a) Viewing Feature Correlation Matrix

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
| :--- | :---: | :---: | :---: | :---: |
| **`hours_watched_per_week`** | `1.000` | `0.979` | `0.947` | `0.938` |
| **`hd_hours_per_week`** | `0.979` | `1.000` | `0.927` | `0.921` |
| **`sports_hours_per_week`** | `0.947` | `0.927` | `1.000` | `0.891` |
| **`channels_watched`** | `0.938` | `0.921` | `0.891` | `1.000` |

**Pairs with absolute correlation above `0.90` (5 of 6 pairs):**
1. `hours_watched_per_week` – `hd_hours_per_week`: **`0.979`**
2. `hours_watched_per_week` – `sports_hours_per_week`: **`0.947`**
3. `hours_watched_per_week` – `channels_watched`: **`0.938`**
4. `hd_hours_per_week` – `sports_hours_per_week`: **`0.927`**
5. `hd_hours_per_week` – `channels_watched`: **`0.921`**
*(Only `sports_hours_per_week` – `channels_watched` at `0.891` is below `0.90`.)*

#### (b) Predicting `next_cycle_recharge_inr` on Retained Subscribers (`churned = 0`)

Using `train_test_split(test_size=0.2, random_state=42)` on the `1,886` retained subscribers (**1,508 train**, **378 test** rows) with `StandardScaler` + estimator and `GridSearchCV(cv=5, scoring="r2")` over `alpha ∈ {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}`:

| Model | Best Alpha | CV R2 | Test R2 | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LinearRegression** | — | 0.9941 | 0.993 | 20.16 | 24.70 |
| **Ridge** | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| **Lasso** | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

#### (c) Lasso Feature Selection (`0.0` Coefficients)

- **Features shrunk to exactly `0.0` by Lasso (`alpha = 0.1`):** `tenure_months`, `hours_watched_per_week`, and `channels_watched`.
- **Why Lasso drops correlated, redundant features:** Because `hours_watched_per_week` and `channels_watched` share `>0.93` correlation with `hd_hours_per_week` and `sports_hours_per_week`, retaining all of them adds little unique predictive signal while incurring extra $L_1$ penalty (`α ∑ |β_j|`). Lasso's $L_1$ geometry corners solutions onto coordinate axes, zeroing out redundant collinear predictors so their linear signal is carried more economically by the surviving correlated features.

#### (d) Coefficient Stability Across Five 80% Subsamples (`k = 0..4`)

| Pipeline | Subsample Std Dev of `hours_watched_per_week` Coef (`ddof=0`) | Sample Std Dev (`ddof=1`) |
| :--- | :---: | :---: |
| **StandardScaler + LinearRegression** | `1.945` | `2.175` |
| **StandardScaler + Ridge(`alpha=30`)** | `0.896` | `1.001` |

**What this means for interpreting coefficients under collinearity:** When predictors are strongly correlated, unregularized linear regression can trade off large positive and negative weights between collinear variables with almost no change in training predictions, causing individual coefficients to swing widely across small sample perturbations. Adding an $L_2$ penalty (Ridge) shrinks and stabilizes those weights, showing that raw OLS weights on collinear features should not be interpreted in isolation as independent causal effects.

### 4. Revenue at Risk & Retention Priority List

Using the tuned **Ridge** spend pipeline (`alpha = 0.01`), predicted `next_cycle_recharge_inr` for all **480** held-out test subscribers (including those who churned) and computed:

$$\text{revenue\_at\_risk\_inr} = \text{churn\_probability} \times \text{predicted\_next\_recharge\_inr}$$

#### Top 15 Test Subscribers by Revenue at Risk (`outputs/retention_priority.csv`)

| Metric | Result |
| :--- | :---: |
| **Output artifact** | `outputs/retention_priority.csv` (`15` rows) |
| **Total Revenue at Risk (Top 15)** | `INR 8716.53`|
| **Actual churners in Top 15 (`churned = 1`)** | `12 of 15` (`80.0%`, vs. `21.4%` overall base rate; acceptance bar: `≥ 9 of 15`) |


> **Methodological Note:** This priority list is built from held-out test-set subscribers whose churn outcomes are already known, so it illustrates the revenue-at-risk ranking method rather than serving as a forward-looking live evaluation.

------------------------------------------------------------------------------------------------------
## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs
------------------------------------------------------------------------------------------------------

### 1. Reliable Chat Client (`llm_client.py`)

Implemented `call_llm(messages, temperature=0.0, max_tokens=300)` in `llm_client.py` with docstrings on every helper and entry-point function:

- **Headers & Payload:** Sends `Content-Type: application/json` and `Authorization: Bearer <token>`, with JSON body `{"model": "openai/gpt-4o-mini", "messages": messages, "temperature": temperature, "max_tokens": max_tokens}`.
- **Mock vs. Live Mode Switch:** Defaults to `mock_llm.post(mock_llm.URL, ...)`. Setting `LLM_MODE=live` in the environment switches the same function to `requests.post` against the configured live endpoint (`LLM_API_URL`, defaulting to `https://openrouter.ai/api/v1/chat/completions`) using an API key read from `OPENROUTER_API_KEY`, `LLM_API_KEY`, or `OPENAI_API_KEY`. No API key is ever hardcoded in source files.
- **Status Handling & Retries:** Returns text only on HTTP `200`. Retries **only** on HTTP `429` up to **3** retries using exponential backoff `0.05 * (2 ** n)` seconds (`0.05s`, `0.10s`, `0.20s` for `n = 0, 1, 2`). Raises a `RuntimeError` immediately without retrying on `400`, `401`, or `404`, and logs a warning whenever `finish_reason == "length"`.

#### Verification Checks (with `mock_llm.reset()` before each)

- **(a) Auth & Endpoint Errors:** Calling without an `Authorization` header returns HTTP **`401`**, and calling a wrong URL returns HTTP **`404`** (both raise immediately without retries).
- **(b) Token Truncation (`max_tokens=3`):** Calling with `max_tokens=3` returns `finish_reason = "length"`, which `call_llm` flags via a truncation warning.
- **(c) Statelessness / Conversation History:** Asking `"What is my name?"` on its own returns `"I do not know your name."`, whereas passing the prior `"My name is Asha."` user turn and assistant reply in the same `messages` list returns `"Your name is Asha."`.
- **(d) Rate-Limit Recovery (`30` calls -> `33` `post` calls):** After `mock_llm.reset()`, running `30` calls in a loop encounters **3** HTTP `429` responses, recovers automatically via retry backoff, and completes with **33** total calls to `post`.

### 2. Prompt Design & Few-Shot Ticket Classification (`src/ticket_classifier.py`)

Built the ticket classifier chain using LangChain's `ChatPromptTemplate.from_messages` and the pipe operator (`prompt | invoke_llm_from_prompt_value | StrOutputParser()`), where `invoke_llm_from_prompt_value` converts `PromptValue.to_messages()` (`msg.type` -> role, `msg.content`) and delegates to `call_llm`. Filtered out the four `"..."` rows from `tickets.csv` to evaluate all **146** readable tickets (calling `mock_llm.reset()` before each prompt run):

| Prompt Variant | Valid Labels (`/ 146`) | Accuracy vs. `true_category` | Recovered Rate Limits (`429`) |
| :--- | :---: | :---: | :---: |
| **Weak** (`TICKET CLASSIFIER. Classify the ticket.`) | `0 / 146` (`0.00%`) | `0 / 146` (`0.00%`) | `18` |
| **Strong Zero-Shot** (role, task, 4 allowed labels, single-label rule, no-new-labels constraint) | `146 / 146` (`100.00%`) | `123 / 146` (`84.25%`) | `18` |
| **Few-Shot** (`Strong Zero-Shot` + `13` examples from `few_shot_examples.csv`) | `146 / 146` (`100.00%`) | `142 / 146` (`97.26%`) | `18` |

- **Output artifact:** Exported `outputs/ticket_classification.csv` (`146` rows) with columns `ticket_id`, `true_category`, `zero_shot`, and `few_shot`.

#### Few-Shot Error Analysis (`4` Misclassified Tickets)

| `ticket_id` | `true_category` | `few_shot` Prediction | Ticket Text |
| :--- | :--- | :--- | :--- |
| `T0041` | `plan_change` | `billing` | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| `T0094` | `cancellation` | `signal` | I want to cancel my subscription because the picture keeps freezing. |
| `T0110` | `signal` | `cancellation` | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| `T0136` | `signal` | `cancellation` | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

- **What the 4 tickets have in common:** Every misclassified ticket mentions **two distinct intents** within the same message (for example, combining a billing/recharge issue with a technical or plan-change request), causing a single-label classifier to select the secondary intent.
- **How to fix them:** Add multi-intent few-shot examples with explicit primary-intent precedence rules (such as prioritizing unresolved service outages or cancellation requests over secondary billing inquiries) to the system prompt. Alternatively, output structured primary and secondary intent fields (`primary_intent`, `secondary_intent`) so dual-intent tickets are routed to multi-issue handling instead of forcing a single label.
- **When Chain-of-Thought (CoT) is worth its token cost vs. why it is unnecessary here:** Chain-of-thought prompting is worth its extra token cost on tasks requiring multi-step deduction, arithmetic, or complex policy rule evaluation where intermediate reasoning prevents logic errors. It is unnecessary here because single-intent support ticket routing is a direct pattern-matching task where 13 few-shot examples already achieve 97.26% accuracy within a compact 50-token budget.

### 3. Validated Structured Extraction with Retry & Graceful Failure (`src/ticket_extractor.py`)

Defined `TicketRecord` using Pydantic (`subscriber_id: Optional[str]`, `category: Literal["billing", "signal", "plan_change", "cancellation", "other"]`, `urgency: int = Field(ge=1, le=5)`, and `wants_refund: bool`), verified type coercion (`urgency="3"` -> `3`) and `ValidationError` reporting (`urgency=9` on `urgency` with `less_than_equal`; `category="refund"` on `category` with `literal_error`), and built the extraction pipeline with `PydanticOutputParser(pydantic_object=TicketRecord)` and `ChatPromptTemplate.from_messages(...).partial(format_instructions=parser.get_format_instructions())` passing the exact ticket text as the human message.

- **Extraction outcomes (`150` tickets in file order after `mock_llm.reset()`):** `118` valid on the first attempt, `28` valid after one retry (`146` valid total), and `4` routed to `manual_review` (the four `"..."` tickets), with **`23`** rate-limited (`429`) responses recovered and output saved to `outputs/ticket_extractions.jsonl`.
- **First-attempt failure breakdown (`32` total):** **`16`** replies were not valid JSON (`12` wrapped in chatty prose and `4` unreadable `"..."` tickets) and **`16`** were valid JSON violating the schema (`6` with out-of-range `urgency` such as `7` and `10` with a `category` outside the allowed list).
- **Valid record highlights (`146` records):** **`31`** have `wants_refund` set to `true` and **`75`** have a `null` (`None`) `subscriber_id`.
- **Production handling for `manual_review` tickets:** In production, `manual_review` records are persisted to a human-in-the-loop triage queue with the original ticket text, attempt count, and last parser/validation error so support agents can resolve malformed or blank inputs without blocking or crashing batch ingestion.

--- Manual Review Tickets Table (4) ---

| `ticket_id` | `status` | `attempts` | `text` |
| :--- | :--- | :---: | :--- |
| `T0018` | `manual_review` | `3` | `...` |
| `T0059` | `manual_review` | `3` | `...` |
| `T0104` | `manual_review` | `3` | `...` |
| `T0141` | `manual_review` | `3` | `...` |


# Step 4: Retrieval-Augmented Policy Assistant

This module implements a Retrieval-Augmented Generation (RAG) policy assistant over the five Tata Play policy documents using chunking, vector retrieval, a keyword baseline, threshold-based grounding/fallback, and a chunk-size ablation experiment.

## Embeddings & Runtime Dependencies

- **Embedding Function Used (`LocalFallbackEmbeddingFunction` / `embed_texts`):** Rather than `embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` or Chroma's `embedding_functions.ONNXMiniLM_L6_V2()`, this implementation uses a local `numpy`-backed fallback embedding function (`LocalFallbackEmbeddingFunction` / `embed_texts`) so the pipeline runs cleanly without requiring PyTorch or ONNX Runtime.
- **No `torch` or `onnxruntime`:** Neither PyTorch (`torch`) nor ONNX Runtime (`onnxruntime`) is imported or required by `src/policy_rag.py`, avoiding native DLL load errors (`WinError 126`) on Windows / Python 3.12 environments.
- **What is actually used:**
  - **`numpy`:** Generates normalized embedding vectors, computes cosine similarity via dot products, and ranks top-$k$ chunks.
  - **Python standard library (`re`, `csv`, `glob`, `os`, `pathlib`):** Handles text tokenization, deterministic hash-based feature mapping, policy/CSV file I/O, and report generation.
  - **`chromadb` / In-Memory Vector Index:** Stores chunk texts, unique chunk IDs, metadata (`source`, `chunk`), and embeddings for retrieval (`k=3`).
  - **`mock_llm`:** Supplies stop words (`mock_llm.STOP`) for the keyword baseline and generates responses via `mock_llm.post(...)`.
  - **Custom & Helper Functions (`sendtech`):** Includes helper and integration routines (including `sendtech`) alongside the core indexing, retrieval, and evaluation functions.


## Overview of Implementation

* **Chunking (`400` chars, `overlap=60`):** Splits policy documents using `step = size - overlap` (`340`) while `start + overlap < len(text)`, producing **13 chunks** across the five policy files (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).
* **Vector Store & Retrieval:** Builds an in-memory Chroma collection with explicit cosine distance (`hnsw:space: "cosine"`), converts distances to similarity via `1 - distance`, stores `{source, chunk}` metadata with unique chunk IDs, and exposes `retrieve(query, k=3)` returning `source`, `similarity`, and `text`.
* **Environment & Embedding Notes:** On Windows (Python 3.12), native `torch` and `onnxruntime` DLL imports (`WinError 126`) blocked standard embedding backends; `src/policy_rag.py` includes a local fallback embedding function (`LocalFallbackEmbeddingFunction` / `embed_texts`) so the evaluation pipeline runs without native DLL errors while keeping the collection and retrieval interface intact. *(Update this note if your environment runs `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` or `ONNXMiniLM_L6_V2()` directly.)*
* **Retrieval Evaluation & Keyword Baseline:** Evaluates all **16** questions from `data/raw/policy_eval.csv` (12 answerable, 4 unanswerable), tracking top-1 and top-3 file accuracy on answerable questions, top-1 similarity ranges for answerable vs. unanswerable questions, and a keyword baseline using lowercase `[a-z]+` tokens minus `mock_llm.STOP` with alphabetical tie-breaking.
* **Thresholding & Grounded vs. Ungrounded Generation:** Applies a rejection threshold (default `0.32`) and returns `"I don't have enough information to answer that."` without calling `mock_llm.post` when similarity falls below threshold; otherwise sends a `POLICY ASSISTANT` system prompt and a structured `CONTEXT:` / `QUESTION:` user prompt, comparing against an ungrounded prompt (`"POLICY ASSISTANT. Answer the question."`) and saving results to `outputs/rag_eval.csv`.
* **Chunk-Size Ablation (`200` chars, `overlap=30`):** Rebuilds the index with `size=200` and `overlap=30` (**25 chunks**) to compare top-3 fact presence and grounded answer accuracy against the `400/60` configuration.

### 5. The Retention Copilot (`copilot.py`)

Implemented `build_brief(subscriber_id)` in `copilot.py` using shared feature generation from `features.py` (computing `n_success_6m`, `n_failed_6m`, and `recency_days` from `recharges` as of `2026-03-31` with SQL `NULL` sums treated as `0` and `None` values converted via `.replace({None: np.nan})`), asserting agreement within 4 decimals between `outputs/retention_priority.csv` and `outputs/churn_model.joblib`, reading segment labels from `outputs/segments.csv`, retrieving top-3 policy chunks, and validating `RetentionBrief` outputs with retry and consistency checks into `outputs/retention_briefs.jsonl`.

- **Valid Briefs:** `15 / 15` valid and consistent briefs generated (counts reflect your Part B model's probabilities and `risk_band` cut-offs: `High` >= `0.40`, `Medium` >= `0.20`, `Low` < `0.20`).
- **Counts per `risk_band`:** Report your run's `High`, `Medium`, and `Low` counts from `outputs/retention_briefs.jsonl` (with the reference random forest: `13` High, `2` Medium, `0` Low, noting any subscriber near the `0.40` boundary such as `TP01015`).
- **Counts per distinct `recommended_action`:** Report each distinct action count from `outputs/retention_briefs.jsonl` (with the reference random forest: `4` auto-renew setup call and grace extension, `4` loyalty discount of 15 percent, `5` free add-on pack for 2 months, and `2` `"No retention offer applies"`).

#### Verified Retention Offer Policy Rule (`retention_offers_policy.txt`)

| Risk Band | Condition | Recommended Action | Policy Source |
| :--- | :--- | :--- | :--- |
| `High` (`prob >= 0.40`) | `failed_recharges_6m >= 3` | Auto-renew setup call and grace extension | `retention_offers_policy.txt` |
| `High` (`prob >= 0.40`) | `failed_recharges_6m < 3` and `tenure_months >= 12` | Loyalty discount of 15 percent | `retention_offers_policy.txt` |
| `High` (`prob >= 0.40`) | `failed_recharges_6m < 3` and `tenure_months < 12` | Free add-on pack for 2 months | `retention_offers_policy.txt` |
| `Medium` (`0.20 <= prob < 0.40`) or `Low` (`prob < 0.20`) | Any tenure / failed recharges | No retention offer applies | `retention_offers_policy.txt` |

#### Limitations and Next Steps

1. **Synthetic / Simulated Data:** Subscriber records, recharge histories, and policy evaluation rows are simulated/synthetic rather than live production subscriber logs, so real-world edge cases and noise may differ.
2. **Single Snapshot Window (`2026-03-31`):** Churn features and 6-month aggregates are evaluated at a single fixed reference date (`2026-03-31`) rather than across rolling out-of-time cohorts or seasonal billing cycles.
3. **Deterministic Mock LLM Instead of Live Production Model:** Much of the prompt, extraction, and brief generation verification relies on `mock_llm` and keyword/rule behavior rather than a live hosted LLM, meaning real-world prompt drift and JSON formatting variance require live evaluation.
4. **Test-Set-Based Priority List & Boundary Sensitivity:** The 15-subscriber priority list and probability thresholds (such as `0.40` for `High` risk) are sensitive to model/library versions and test-set split characteristics, so borderline subscribers can shift across bands between builds.
5. **Narrow Retrieval Similarity Margin & Local Runtime Constraints:** The separation between top unanswerable and lowest answerable policy retrieval similarities is narrow (~`0.03`), and local native DLL/runtime constraints (such as PyTorch/ONNX DLL loading on Windows) can affect embedding execution environments.
6. **Next Steps:** Run rolling backtests across multiple snapshot dates, validate prompts against a live LLM endpoint with shadow traffic logging, monitor calibration/drift around the `0.40` churn threshold, and expand policy coverage with multi-turn agent verification before production rollout.

## Limitations and Next Steps

### Limitations

* **Static Point-in-Time Snapshot (`AS_OF_DATE = 2026-03-31`):** All SQL aggregations, feature engineering, churn scoring, and revenue-at-risk calculations are anchored to a fixed cutoff date (`2026-03-31`) rather than live streaming subscriber and recharge updates.
* **Lexical/Hash-Based Local Fallback Embeddings vs. Dense Neural Embeddings:** To avoid native `torch` and `onnxruntime` DLL load errors (`WinError 126`) on Windows / Python 3.12, `src/policy_rag.py` uses a local `numpy`-based fallback embedding function (`LocalFallbackEmbeddingFunction` / `embed_texts`) instead of dense transformer models (`all-MiniLM-L6-v2`). While deterministic and fast, hash/token-based vectors capture less semantic nuance on paraphrased queries (for example, queries phrased around `"paid cash"` when policy text uses `"offline"` or `"cash payment"` terminology).
* **Similarity Threshold Sensitivity (`0.32`):** With normalized fallback embeddings, top-1 similarity scores across answerable policy questions span `0.1711` to `0.3980`, while unanswerable queries span `0.2413` to `0.3121`. A `0.32` cutoff achieves `100%` rejection accuracy on unanswerable questions (`4/4`) and a `91.67%` top-3 hit rate (`11/12`), but triggers conservative abstentions on valid queries whose top-1 cosine similarity falls below `0.32`.
* **Simulated LLM Backend & Deterministic Rule Guardrails:** Generation and structured brief parsing are validated against `mock_llm` and rule-based consistency checks (`derive_risk_band`, `policy_rule_action`, `PydanticOutputParser`), which ensures deterministic reproducibility for evaluation but does not yet test latency, token limits, or prompt drift on a live production LLM endpoint.
* **Single-Snapshot Model Calibration & Drift:** `churn_model.joblib` and `retention_priority.csv` reflect historical training patterns; without periodic retraining or probability calibration monitoring, feature drift in recharge cadence or plan changes could degrade calibration over time.

### Next Steps

* **Upgrade to Dense Sentence Embeddings & Hybrid Retrieval:** In a Linux/containerized deployment where PyTorch or ONNX Runtime runs without Windows DLL conflicts, switch the Chroma collection to `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` or `ONNXMiniLM_L6_V2()`, and combine dense vector retrieval with BM25/keyword scoring (hybrid search + reranking) to improve top-1 recall on paraphrased policy queries.
* **Calibrate Retrieval Thresholds & Expand Policy Evaluation:** Tune the abstention threshold on a larger validation set of real support desk tickets and expand `policy_eval.csv` with multi-turn and edge-case phrasing to separate answerable and unanswerable similarity distributions more cleanly.
* **Automate Incremental Feature & Scoring Pipelines:** Schedule daily or weekly SQL feature refreshes (`build_subscriber_features`) and batch scoring jobs so `retention_priority.csv`, `segments.csv`, and live copilot lookups stay synchronized automatically.
* **Production LLM Integration & Agent Feedback Loop:** Connect `llm_client.py` to a production LLM provider with structured JSON schema enforcement, audit logging of `policy_source` citations, and retention-desk agent feedback tracking (offer acceptance and actual 30/60-day churn outcomes) to measure real retention lift.
