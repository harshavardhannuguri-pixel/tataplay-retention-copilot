
import pandas as pd
import sqlite3
import os

# STEP 1: Read cleaned CSV files
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# STEP 2: Create the database connection
conn = sqlite3.connect("data/tataplay.db")

print("SQLite database connected!")

# STEP 3: Store subscribers
subscribers.to_sql(
    "subscribers",
    conn,
    if_exists="replace",
    index=False
)

# STEP 4: Store recharges
recharges.to_sql(
    "recharges",
    conn,
    if_exists="replace",
    index=False
)

# STEP 5: Store plans
plans.to_sql(
    "plans",
    conn,
    if_exists="replace",
    index=False
)

# STEP 6: Display database tables
tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

print("\nDatabase tables:")
print(tables)

# STEP 7: Check records
print("\nSubscriber records:", len(subscribers))
print("Recharge records:", len(recharges))
print("Plan records:", len(plans))

# STEP 8: Close connection
conn.close()

print("\nDATABASE CREATED SUCCESSFULLY!")
