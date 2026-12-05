import pandas as pd

# -----------------------------
# Load data
# -----------------------------

subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

# -----------------------------
# Shape
# -----------------------------

print("\n" + "=" * 50)
print("SUBSCRIBERS SHAPE")
print("=" * 50)
print(subscribers.shape)

print("\n" + "=" * 50)
print("RECHARGES SHAPE")
print("=" * 50)
print(recharges.shape)

# -----------------------------
# Data Types
# -----------------------------

print("\n" + "=" * 50)
print("SUBSCRIBERS DATA TYPES")
print("=" * 50)
print(subscribers.dtypes)

print("\n" + "=" * 50)
print("RECHARGES DATA TYPES")
print("=" * 50)
print(recharges.dtypes)

# -----------------------------
# Missing Values Count
# -----------------------------

print("\n" + "=" * 50)
print("SUBSCRIBERS MISSING VALUES")
print("=" * 50)
print(subscribers.isnull().sum())

print("\n" + "=" * 50)
print("RECHARGES MISSING VALUES")
print("=" * 50)
print(recharges.isnull().sum())

# -----------------------------
# Missing Values Percentage
# -----------------------------

print("\n" + "=" * 50)
print("SUBSCRIBERS MISSING VALUE %")
print("=" * 50)
print(round((subscribers.isnull().sum() / len(subscribers)) * 100, 2))

print("\n" + "=" * 50)
print("RECHARGES MISSING VALUE %")
print("=" * 50)
print(round((recharges.isnull().sum() / len(recharges)) * 100, 2))

# -----------------------------
# Duplicate Rows
# -----------------------------

print("\n" + "=" * 50)
print("DUPLICATE ROWS")
print("=" * 50)

print("Subscriber duplicate rows:",
      subscribers.duplicated().sum())

print("Recharge duplicate rows:",
      recharges.duplicated().sum())

# -----------------------------
# Unique IDs
# -----------------------------

print("\n" + "=" * 50)
print("UNIQUE IDS")
print("=" * 50)

print("Distinct subscriber_id:",
      subscribers["subscriber_id"].nunique())

print("Distinct recharge_id:",
      recharges["recharge_id"].nunique())

# -----------------------------
# Subscribers Audit
# -----------------------------

print("\n" + "=" * 50)
print("SUBSCRIBERS AUDIT")
print("=" * 50)

print("Missing age values:",
      subscribers["age"].isna().sum())

invalid_age = subscribers[
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
]

print("Age outside 10-100:",
      len(invalid_age))

print("Missing payment_mode:",
      subscribers["payment_mode"].isna().sum())

print("Distinct city spellings:",
      subscribers["city"].nunique())

print("Distinct auto_renew spellings:",
      subscribers["auto_renew"].nunique())

print("Missing next_cycle_recharge_inr:",
      subscribers["next_cycle_recharge_inr"].isna().sum())

# -----------------------------
# Recharges Audit
# -----------------------------

print("\n" + "=" * 50)
print("RECHARGES AUDIT")
print("=" * 50)

print("Distinct status spellings:",
      recharges["status"].nunique())

# Non-numeric amounts
invalid_amounts = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
).isna().sum()

print("Non-numeric amount_inr values:",
      invalid_amounts)

# Subscriber IDs not present in subscribers table
invalid_subscribers = recharges[
    ~recharges["subscriber_id"].isin(
        subscribers["subscriber_id"]
    )
]

print("Recharge rows with invalid subscriber_id:",
      len(invalid_subscribers))