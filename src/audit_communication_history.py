import pandas as pd

PATH = "data/processed/meajor_cleaned.parquet"
df = pd.read_parquet(PATH)

print("\nCOMMUNICATION HISTORY AUDIT")
print("=" * 65)

for column in ["sender", "sender_domain", "receiver", "receiver_domain"]:
    if column not in df.columns:
        continue

    values = df[column].dropna().astype(str).str.strip()
    values = values[values != ""]

    frequencies = values.value_counts()

    print(f"\n{column.upper()}")
    print("-" * 50)
    print("Records with values:", len(values))
    print("Unique values:", values.nunique())
    print("Entities appearing more than once:", (frequencies > 1).sum())
    print("Entities appearing at least 5 times:", (frequencies >= 5).sum())
    print("Records belonging to repeated entities:", frequencies[frequencies > 1].sum())
    print("Maximum occurrences:", frequencies.max() if len(frequencies) else 0)

# Sender-recipient relationship analysis
print("\nSENDER-RECIPIENT RELATIONSHIPS")
print("-" * 50)

pairs = df.dropna(subset=["sender", "receiver"]).copy()

pairs["sender"] = pairs["sender"].astype(str).str.strip()
pairs["receiver"] = pairs["receiver"].astype(str).str.strip()

pairs = pairs[
    (pairs["sender"] != "") &
    (pairs["receiver"] != "")
]

pair_counts = pairs.groupby(["sender", "receiver"]).size()

print("Records with both identities:", len(pairs))
print("Unique sender-recipient pairs:", len(pair_counts))
print("Pairs appearing more than once:", (pair_counts > 1).sum())
print("Pairs appearing at least 5 times:", (pair_counts >= 5).sum())

# Temporal coverage
print("\nTEMPORAL DATA AUDIT")
print("-" * 50)

dates = pd.to_datetime(df["date"], errors="coerce", utc=True)

print("Valid dates:", dates.notna().sum())
print("Invalid dates:", dates.isna().sum())

df["parsed_date"] = dates

for source, group in df.groupby("source", dropna=False):
    valid = group["parsed_date"].dropna()

    print(f"\nSource: {source}")
    if len(valid):
        print("Earliest:", valid.min())
        print("Latest:", valid.max())
        print("Valid date count:", len(valid))
    else:
        print("No valid dates")

# Repeated sender identities by label
print("\nSENDER REUSE BY CLASS")
print("-" * 50)

for label, group in df.groupby("label"):
    senders = group["sender"].dropna().astype(str).str.strip()
    senders = senders[senders != ""]
    counts = senders.value_counts()

    print(
        f"Label {label}: unique senders={senders.nunique()}, "
        f"repeated senders={(counts > 1).sum()}, "
        f"senders with >=5 emails={(counts >= 5).sum()}"
    )

print("\nAudit completed.")
