import pandas as pd

# Load raw data
subscribers = pd.read_csv("data/raw/subscribers.csv")

print("Original Shape:", subscribers.shape)

# --------------------------------------------------
# 1. Remove exact duplicates
# --------------------------------------------------

subscribers = subscribers.drop_duplicates()

print("Shape after removing duplicates:", subscribers.shape)

# --------------------------------------------------
# 2. Standardize city names
# --------------------------------------------------

subscribers["city"] = subscribers["city"].str.strip()

city_mapping = {
    "Bangalore": "Bengaluru",
    "Bombay": "Mumbai",
    "Madras": "Chennai",
    "Calcutta": "Kolkata",
    "New Delhi": "Delhi",
    "Hyd": "Hyderabad"
}

subscribers["city"] = subscribers["city"].replace(city_mapping)

subscribers["city"] = subscribers["city"].str.title()

# --------------------------------------------------
# 3. Standardize auto_renew
# --------------------------------------------------

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype(str)
    .str.strip()
    .str.lower()
)

auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",

    "no": "No",
    "n": "No",
    "false": "No"
}

subscribers["auto_renew"] = subscribers["auto_renew"].replace(
    auto_renew_mapping
)

# --------------------------------------------------
# 4. Convert age to numeric
# --------------------------------------------------

subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

# --------------------------------------------------
# 5. Invalid ages become missing
# --------------------------------------------------

subscribers.loc[
    (subscribers["age"] < 10)
    | (subscribers["age"] > 100),
    "age"
] = pd.NA

# --------------------------------------------------
# 6. Validation Checks
# --------------------------------------------------

print("\nCITY COUNTS")
print(subscribers["city"].value_counts())

print("\nAUTO RENEW COUNTS")
print(subscribers["auto_renew"].value_counts())

print("\nMissing Age:")
print(subscribers["age"].isna().sum())

print("\nMissing Payment Mode:")
print(subscribers["payment_mode"].isna().sum())

print("\nChurn Distribution")
print(subscribers["churned"].value_counts())

print(
    "\nChurn Percentage:",
    round(
        subscribers["churned"].mean() * 100,
        2
    ),
    "%"
)

# --------------------------------------------------
# 7. Save cleaned file
# --------------------------------------------------

subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("\nCleaned subscribers file saved.")
