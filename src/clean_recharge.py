import pandas as pd
import os

# ==========================================
# Load data
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

print("Original recharge rows:", len(recharges))

# ==========================================
# Remove duplicate rows
# ==========================================

duplicate_count = recharges.duplicated().sum()

recharges = recharges.drop_duplicates()

print("Duplicate rows removed:", duplicate_count)

# ==========================================
# Remove invalid subscriber ids
# ==========================================

before_rows = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(
        subscribers["subscriber_id"]
    )
]

invalid_rows_removed = before_rows - len(recharges)

print(
    "Rows removed due to invalid subscriber_id:",
    invalid_rows_removed
)

print("Rows remaining:", len(recharges))

# ==========================================
# Standardize status
# ==========================================

recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# ==========================================
# Convert amount_inr
# ==========================================

recharges["amount_numeric"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# ==========================================
# Bring monthly recharge amount
# ==========================================

recharges = recharges.merge(
    subscribers[
        ["subscriber_id", "monthly_recharge_inr"]
    ],
    on="subscriber_id",
    how="left"
)

# ==========================================
# Rebuild invalid amounts
# ==========================================

invalid_amount_mask = recharges["amount_numeric"].isna()

rebuilt_amounts = invalid_amount_mask.sum()

print("Amounts needing rebuild:", rebuilt_amounts)

recharges.loc[
    invalid_amount_mask,
    "amount_numeric"
] = recharges.loc[
    invalid_amount_mask,
    "monthly_recharge_inr"
]

# Replace amount column

recharges["amount_inr"] = recharges["amount_numeric"]

# Cleanup helper columns

recharges.drop(
    columns=[
        "amount_numeric",
        "monthly_recharge_inr"
    ])

# ==========================================
# Parse recharge_date
# ==========================================

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# ==========================================
# Validation
# ==========================================

status_counts = recharges["status"].value_counts(dropna=False)

success_total = recharges.loc[recharges["status"] == "success", "amount_inr"].sum()

print("\nCleaning Results:\n")
print(f"- Remaining recharge rows: {len(recharges)}")
print(f"- Rebuilt amount values: {rebuilt_amounts}")

print("\nFinal Status Distribution:\n")
for status_label, count in status_counts.items():
    print(f"- {status_label}: {count}")

print("\nTotal successful recharge amount:\n")
print(f"- INR {success_total:,.0f}")

# ==========================================
# Save clean data
# ==========================================

recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

plans.to_csv(
    "data/clean/plans.csv",
    index=False
)

print("\nFiles saved successfully.")