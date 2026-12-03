
import pandas as pd
import sqlite3

# Step 1: Read cleaned CSV files

subscribers = pd.read_csv("data/clean/subscribers.csv")

recharges = pd.read_csv("data/clean/recharges.csv")

plans = pd.read_csv("data/clean/plans.csv")


# Step 2: Create database

conn = sqlite3.connect("data/tataplay.db")


# Step 3: Store subscribers table

subscribers.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False
)


# Step 4: Store recharges table

recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)


# Step 5: Store plans table

plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)
# Step 6: Close connection

conn.close()

print("Database created successfully!")
print("Subscribers, Recharges and Plans tables stored!")