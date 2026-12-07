
import pandas as pd
import os
import shutil

print("=" * 55)
print("TATA PLAY - DATA CLEANING")
print("=" * 55)

# ------------------------------------------------
# STEP 1: LOAD RAW DATA
# ------------------------------------------------

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

print("\nRaw subscribers:", len(subs))
print("Raw recharges:", len(rech))


# ------------------------------------------------
# STEP 2: CLEAN SUBSCRIBERS
# ------------------------------------------------

# Remove exact duplicate rows
subs = subs.drop_duplicates()

print("\nAfter removing subscriber duplicates:", len(subs))


# Standardise city names
city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subs["city"] = (
    subs["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

print("\nCity distribution:")
print(subs["city"].value_counts())


# Standardise auto-renew values
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subs["auto_renew"] = (
    subs["auto_renew"]
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

print("\nAuto-renew distribution:")
print(subs["auto_renew"].value_counts())


# Convert age into numeric values
subs["age"] = pd.to_numeric(
    subs["age"], errors="coerce"
)

# Replace impossible ages with missing values
invalid_age = (
    (subs["age"] < 10) |
    (subs["age"] > 100)
)

print("\nImpossible ages corrected:", invalid_age.sum())

subs.loc[invalid_age, "age"] = pd.NA

# Preserve missing ages using nullable integer type
subs["age"] = subs["age"].astype("Int64")

print("Missing ages after cleaning:", subs["age"].isna().sum())
print("Missing payment modes:", subs["payment_mode"].isna().sum())

print("\nChurn distribution:")
print(subs["churned"].value_counts())

# ------------------------------------------------
# STEP 3: CLEAN RECHARGES
# ------------------------------------------------

# Remove exact duplicate recharge rows
rech = rech.drop_duplicates()

print("\nAfter removing recharge duplicates:", len(rech))


# Remove recharge rows without a valid subscriber
valid_ids = set(subs["subscriber_id"])

before_filter = len(rech)

rech = rech[
    rech["subscriber_id"].isin(valid_ids)
].copy()

print("Orphan recharge rows removed:",
      before_filter - len(rech))


# Standardise status
rech["status"] = rech["status"].str.strip().str.lower()


# Convert recharge amount into numeric values
amounts = pd.to_numeric(
    rech["amount_inr"], errors="coerce"
)

# Identify corrupted amounts
invalid_amount = amounts.isna()

print("\nAmounts requiring reconstruction:",
      invalid_amount.sum())


# Create subscriber ID to monthly recharge mapping
monthly_mapping = subs.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]


# Rebuild only corrupted recharge amounts

# First convert the complete column into numeric format
rech["amount_inr"] = amounts.astype("float64")

# Get the correct monthly amount for affected subscribers
reconstructed_amounts = (
    rech.loc[invalid_amount, "subscriber_id"]
    .map(monthly_mapping)
)

# Insert the reconstructed numeric values
rech.loc[invalid_amount, "amount_inr"] = (
    reconstructed_amounts.astype("float64")
)

print("Rebuilt amounts successfully:",
      rech["amount_inr"].isna().sum() == 0)


# Convert recharge date to datetime
rech["recharge_date"] = pd.to_datetime(
    rech["recharge_date"]
)

print("Recharge status distribution:")
print(rech["status"].value_counts())


# ------------------------------------------------
# STEP 4: CREATE CLEAN DATA FOLDER
# ------------------------------------------------

os.makedirs("data/clean", exist_ok=True)

# Save cleaned datasets
subs.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

rech.to_csv(
    "data/clean/recharges.csv",
    index=False
)

plans.to_csv(
    "data/clean/plans.csv",
    index=False
)


# ------------------------------------------------
# STEP 5: FINAL VERIFICATION
# ------------------------------------------------

print("\n" + "=" * 55)
print("CLEANING SUMMARY")
print("=" * 55)

print("Clean subscribers:", len(subs))
print("Clean recharges:", len(rech))
print("Clean plans:", len(plans))

print("\nCity counts:")
print(subs["city"].value_counts())

print("\nAuto-renew counts:")
print(subs["auto_renew"].value_counts())

print("\nMissing ages:", subs["age"].isna().sum())
print("Missing payment modes:", subs["payment_mode"].isna().sum())

print("\nRecharge statuses:")
print(rech["status"].value_counts())

print("Rebuilt amounts:", invalid_amount.sum())

print("\nCLEANING COMPLETED SUCCESSFULLY!")
