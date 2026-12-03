import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"


subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")

print("Subscribers shape:", subscribers.shape)
print("Recharges shape:", recharges.shape)
print("Plans shape:", plans.shape)
print(subscribers.dtypes)
print(recharges.dtypes)
print("\n--- Subscribers Missing Values ---")

for col in subscribers.columns:
    missing_count = subscribers[col].isnull().sum()
    missing_percentage = (missing_count / len(subscribers)) * 100

    print(f"{col}: Missing Count = {missing_count}, Missing Percentage = {missing_percentage:.2f}%")


print("\n--- Recharges Missing Values ---")

for col in recharges.columns:
    missing_count = recharges[col].isnull().sum()
    missing_percentage = (missing_count / len(recharges)) * 100

    print(f"{col}: Missing Count = {missing_count}, Missing Percentage = {missing_percentage:.2f}%")

print("\n--- Subscriber Audit ---")

print(f"Total rows: {len(subscribers)}")

duplicate_rows = subscribers.duplicated().sum()
print(f"Duplicate rows: {duplicate_rows}")

unique_ids = subscribers["subscriber_id"].nunique()
print(f"Unique subscriber IDs: {unique_ids}")

missing_age = subscribers["age"].isnull().sum()
print(f"Missing age: {missing_age}")

invalid_age = 0

for age in subscribers["age"]:
    if pd.notnull(age):
        if age < 10 or age > 100:
            invalid_age = invalid_age + 1

print(f"Invalid age: {invalid_age}")

missing_payment = subscribers["payment_mode"].isnull().sum()
print(f"Missing payment mode: {missing_payment}")

unique_cities = subscribers["city"].nunique()
print(f"Unique city spellings: {unique_cities}")

unique_auto_renew = subscribers["auto_renew"].nunique()
print(f"Unique auto renew values: {unique_auto_renew}")

missing_recharge = subscribers["next_cycle_recharge_inr"].isnull().sum()
print(f"Missing next cycle recharge: {missing_recharge}")
print("\n--- Recharge Audit ---")

print(f"Total rows: {len(recharges)}")

duplicate_rows = recharges.duplicated().sum()
print(f"Duplicate rows: {duplicate_rows}")

unique_ids = recharges["recharge_id"].nunique()
print(f"Unique recharge IDs: {unique_ids}")

unique_status = recharges["status"].nunique()
print(f"Unique status values: {unique_status}")
invalid_amount = 0

for amount in recharges["amount_inr"]:
    amount = str(amount)

    if amount.startswith("INR"):
        invalid_amount = invalid_amount + 1

print(f"Invalid amount values: {invalid_amount}")
orphan_rows = 0

for subscriber_id in recharges["subscriber_id"]:
    if subscriber_id not in subscribers["subscriber_id"].values:
        orphan_rows = orphan_rows + 1

print(f"Orphan recharge rows: {orphan_rows}")

print("\n--- Cleaning Subscribers ---")

before_rows = len(subscribers)

subscribers = subscribers.drop_duplicates()

after_rows = len(subscribers)

removed_rows = before_rows - after_rows

print(f"Rows before cleaning: {before_rows}")
print(f"Rows after cleaning: {after_rows}")
print(f"Duplicate rows removed: {removed_rows}")
city_names = []

for city in subscribers["city"]:

    city = city.strip().lower()

    if city == "bangalore":
        city = "Bengaluru"
    elif city == "bombay":
        city = "Mumbai"
    elif city == "madras":
        city = "Chennai"
    elif city == "calcutta":
        city = "Kolkata"
    elif city == "new delhi":
        city = "Delhi"
    elif city == "hyd":
        city = "Hyderabad"
    else:
        city = city.title()

    city_names.append(city)

subscribers["city"] = city_names

print("\n--- City Counts ---")

for city in subscribers["city"].unique():
    count = (subscribers["city"] == city).sum()
    print(f"{city}: {count}")
print("\n--- Auto Renew Values ---")

for value in subscribers["auto_renew"].unique():
    print(value)
    auto_renew_list = []

for value in subscribers["auto_renew"]:

    value = str(value).strip().lower()

    if value in ["yes", "y", "true", "1"]:
        value = "Yes"
    else:
        value = "No"

    auto_renew_list.append(value)

subscribers["auto_renew"] = auto_renew_list

print("\n--- Auto Renew Counts ---")
print(f"Yes: {(subscribers['auto_renew'] == 'Yes').sum()}")
print(f"No: {(subscribers['auto_renew'] == 'No').sum()}")
for age in subscribers["age"].index:

    if pd.notnull(subscribers.loc[age, "age"]):

        if subscribers.loc[age, "age"] < 10 or subscribers.loc[age, "age"] > 100:

            subscribers.loc[age, "age"] = np.nan

print("\n--- Age Cleaning ---")
print(f"Missing ages after cleaning: {subscribers['age'].isnull().sum()}")
print("\n--- Final Subscriber Results ---")

print(f"Total subscribers: {len(subscribers)}")

print("\nCity Counts:")

for city in subscribers["city"].unique():
    count = (subscribers["city"] == city).sum()
    print(f"{city}: {count}")

print("\nAuto Renew Counts:")

print(f"Yes: {(subscribers['auto_renew'] == 'Yes').sum()}")
print(f"No: {(subscribers['auto_renew'] == 'No').sum()}")

print(f"\nMissing age: {subscribers['age'].isnull().sum()}")
print(f"Missing payment mode: {subscribers['payment_mode'].isnull().sum()}")

churned_count = (subscribers["churned"] == 1).sum()

churn_percentage = (churned_count / len(subscribers)) * 100

print(f"Churned subscribers: {churned_count}")
print(f"Churn percentage: {churn_percentage:.2f}%")
subscribers.to_csv(CLEAN_DIR / "subscribers.csv", index=False)

print("Cleaned subscribers file saved successfully!")
print("\n--- Cleaning Recharges ---")

before_rows = len(recharges)

recharges = recharges.drop_duplicates()

after_rows = len(recharges)

removed_rows = before_rows - after_rows

print(f"Rows before cleaning: {before_rows}")
print(f"Rows after removing duplicates: {after_rows}")
print(f"Duplicate rows removed: {removed_rows}")
# Remove recharges with invalid subscriber IDs

valid_subscriber_ids = set(subscribers["subscriber_id"])

before_invalid_removal = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

removed_invalid = before_invalid_removal - len(recharges)

print("Rows after removing invalid subscriber IDs:", len(recharges))
print("Invalid subscriber rows removed:", removed_invalid)

recharges["status"] = recharges["status"].str.lower()

print("\nStatus counts after cleaning:")
print(recharges["status"].value_counts())


# Convert amount_inr into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)


missing_amount = recharges["amount_inr"].isna()

# Count invalid amounts
rebuilt_count = missing_amount.sum()

# Replace invalid amounts with monthly recharge amount
recharges.loc[missing_amount, "amount_inr"] = recharges.loc[
    missing_amount, "subscriber_id"
].map(
    subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
)

print("Amounts rebuilt:", rebuilt_count)
print("Missing amounts remaining:", recharges["amount_inr"].isna().sum())


recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Check date format
print("Recharge date data type:")
print(recharges["recharge_date"].dtype)

# Check missing dates
print("Missing dates:")
print(recharges["recharge_date"].isna().sum())
#  Save cleaned recharge data

recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

print("Cleaned recharge data saved successfully")
print("Final recharge rows:", len(recharges))
# Copy plans data

plans = pd.read_csv("data/raw/plans.csv")

plans.to_csv(
    "data/clean/plans.csv",
    index=False
)

print("Plans data copied successfully")


subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("Subscribers data saved successfully")
#  Final recharge verification

print("\nFinal Recharge Rows:", len(recharges))

print("\nStatus Counts:")
print(recharges["status"].value_counts())

# Select successful recharges
successful_recharges = recharges[
    recharges["status"] == "success"
]

# Calculate total recharge amount
total_amount = successful_recharges["amount_inr"].sum()

print("\nTotal Successful Recharge Amount:", total_amount)