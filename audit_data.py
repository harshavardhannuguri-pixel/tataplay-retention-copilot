
import pandas as pd
import re

print("=" * 60)
print("TATA PLAY - COMPLETE RAW DATA AUDIT")
print("=" * 60)

# Load raw datasets
subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

# Function to audit each dataset
def audit_dataset(df, name):

    print(f"\n{'=' * 60}")
    print(f"AUDIT: {name}")
    print("=" * 60)

    print("\n1. DATASET SHAPE")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n2. DATA TYPES")
    print(df.dtypes)

    print("\n3. MISSING VALUES AND PERCENTAGES")

    audit = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().sum() / len(df) * 100
        ).round(2)
    })

    print(audit)

    print("\n4. EXACT DUPLICATE ROWS")
    print(df.duplicated().sum())


# Audit subscribers
audit_dataset(subs, "SUBSCRIBERS")

print("\nSUBSCRIBER CHECKPOINTS")
print("Distinct subscriber IDs:", subs["subscriber_id"].nunique())
print("Blank ages:", subs["age"].isnull().sum())
print("Invalid ages:", ((pd.to_numeric(subs["age"], errors="coerce") < 10) |
                         (pd.to_numeric(subs["age"], errors="coerce") > 100)).sum())
print("Blank payment modes:", subs["payment_mode"].isnull().sum())
print("Distinct raw city spellings:", subs["city"].nunique())
print("Distinct auto-renew spellings:", subs["auto_renew"].nunique())
print("Blank next-cycle amounts:", subs["next_cycle_recharge_inr"].isnull().sum())

# Audit recharges
audit_dataset(rech, "RECHARGES")

print("\nRECHARGE CHECKPOINTS")

numeric_amount = rech["amount_inr"].astype(str).str.fullmatch(
    r"\s*\d+(?:\.\d+)?\s*"
)

print("Distinct recharge IDs:", rech["recharge_id"].nunique())
print("Non-numeric recharge amounts:", (~numeric_amount).sum())
print("Distinct raw status spellings:", rech["status"].nunique())

valid_subscribers = set(subs["subscriber_id"])

orphan_rows = ~rech["subscriber_id"].isin(valid_subscribers)

print("Recharge rows without matching subscriber:",
      orphan_rows.sum())

print("\nAUDIT COMPLETED SUCCESSFULLY!")
