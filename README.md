------------------------------------------------------------------------------------------------------
# TataPlay_Capstone_Project
Tata Play Subscriber Retention &amp; Support Copilot is AI-powered copilot for Tata Play that assists customer support, resolves subscriber queries, predicts churn risks, and recommends retention actions.
------------------------------------------------------------------------------------------------------
# Tata Play Subscriber Retention & Support Copilot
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