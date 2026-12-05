import sqlite3
import pandas as pd

# Load clean data
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Create database
conn = sqlite3.connect("data/tataplay.db")

# Write tables to database
subscribers.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False)

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    conn,
    if_exists="replace", 
    index=False
)

print("Database created successfully!")

# ==================================================
# Q1 Revenue By Plan
# ==================================================

q1 = pd.read_sql_query("""
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr),2) AS avg_revenue,
    COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status='success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC
""", conn)

print("\nQ1 - Revenue By Plan")
print(q1)
merged_df = (
    recharges[recharges["status"] == "success"]
    .merge(subscribers, on="subscriber_id")
    .merge(plans, on="plan_id")
)

premium_check = (
    merged_df[merged_df["plan_name"] == "Premium"]
    .groupby("plan_name")
    .agg(
        total_revenue=("amount_inr", "sum"),
        avg_revenue=("amount_inr", "mean"),
        subscribers=("subscriber_id", "nunique")
    )
)

print("\nPANDAS VALIDATION FOR PREMIUM PLAN")
print(premium_check)
# ==================================================
# Q2 Never Successfully Recharged
# ==================================================

q2 = pd.read_sql_query("""
SELECT s.*
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status='success'
WHERE r.recharge_id IS NULL
""", conn)

print("\nQ2 - Never Successfully Recharged")
print(q2.head())

print("\nTotal Subscribers:")
print(len(q2))

print("\nTenure = 0")
print((q2["tenure_months"] == 0).sum())
print(
    """
INNER JOIN returns only rows that have matching
successful recharges. Subscribers with no successful
recharge records are excluded and therefore cannot be
identified. LEFT JOIN preserves all subscribers and
allows missing matches to be detected using NULL values.
"""
)
# ==================================================
# Q3 Ranking Within City
# ==================================================

q3 = pd.read_sql_query("""
WITH subscriber_totals AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status='success'
    GROUP BY
        s.city,
        s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_value,

    DENSE_RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_value,

    ROW_NUMBER() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_number_value

FROM subscriber_totals
""", conn)

print("\nQ3 Rankings")
print(q3.head())

# Rank 1 count per city

rank1 = (
    q3[q3["rank_value"] == 1]
    .groupby("city")
    .size()
)

print("\nRank 1 Subscribers Per City")
print(rank1)

print("\nKolkata Top 4")

kolkata = (
    q3[q3["city"] == "Kolkata"]
    .sort_values(
        ["total_amount", "subscriber_id"],
        ascending=[False, True]
    )
    .head(4)
)

print(
    kolkata[
        [
            "subscriber_id",
            "total_amount",
            "rank_value",
            "dense_rank_value",
            "row_number_value"
        ]
    ]
)
print(
    """
Top spender per city should be identified using RANK().
RANK() returns all subscribers tied for first place.
ROW_NUMBER() would keep only one subscriber from a tie,
while DENSE_RANK() changes rank numbering and is not
intended for selecting all top spenders.
"""
)
# ==================================================
# Q4 Running Total
# ==================================================

q4 = pd.read_sql_query("""
SELECT
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER
    (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total

FROM recharges
WHERE
    subscriber_id='TP00010'
    AND status='success'
ORDER BY
    recharge_date,
    recharge_id
""", conn)

print("\nQ4 Running Total")
print(q4)

print("\nFinal Running Total")
if not q4.empty:
    print("\nFinal Running Total")
    print(q4.iloc[-1]["running_total"])

conn.close()
