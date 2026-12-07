
import pandas as pd
import sqlite3
import re

# Connect to the SQLite database
conn = sqlite3.connect("data/tataplay.db")

# Read SQL queries from the file
with open("sql/queries.sql", "r", encoding="utf-8") as file:
    sql_text = file.read()

# Separate the four queries using their headings
queries = re.split(r"-- Q[1-4]:[^\n]*\n", sql_text)[1:]

if len(queries) != 4:
    raise ValueError(
        "Expected 4 SQL queries. Check the headings in sql/queries.sql."
    )

# Q1: Revenue by plan
print("\n========== Q1: REVENUE BY PLAN ==========")
q1 = pd.read_sql_query(queries[0], conn)
print(q1.to_string(index=False))

# Q2: Subscribers who never successfully recharged
print("\n========== Q2: NEVER SUCCESSFULLY RECHARGED ==========")
q2 = pd.read_sql_query(queries[1], conn)
print(q2.to_string(index=False))
print("\nTotal subscribers:", len(q2))
print("Subscribers with zero tenure:", (q2["tenure_months"] == 0).sum())

# Q3: Customer ranking within each city
print("\n========== Q3: CUSTOMER RANKING ==========")
q3 = pd.read_sql_query(queries[2], conn)
print(q3.to_string(index=False))

print("\nNumber of customers ranked first by RANK in each city:")
print(q3[q3["spend_rank"] == 1].groupby("city").size())

print("\nNumber of customers ranked first by ROW_NUMBER in each city:")
print(q3[q3["row_number"] == 1].groupby("city").size())

# Q4: Running recharge total for TP00010
print("\n========== Q4: RUNNING RECHARGE TOTAL ==========")
q4 = pd.read_sql_query(queries[3], conn)
print(q4.to_string(index=False))

# Close database connection
conn.close()

print("\nALL FOUR SQL QUERIES EXECUTED SUCCESSFULLY!")
