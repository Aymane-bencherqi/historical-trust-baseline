import pandas as pd

PATH = "data/processed/enron_full.parquet"

df = pd.read_parquet(PATH)

TARGET = (
    "Enron Net Works and Enron Global Strategic Sourcing "
    "announce new procedure for using 800-97-Enron telephone number"
)

group = df[df["subject"].str.strip() == TARGET].copy()

print("TARGET GROUP")
print("=" * 70)
print("Occurrences:", len(group))
print("Unique Message-IDs:", group["message_id"].nunique())
print("Unique dates:", group["date_raw"].nunique())
print("Unique senders:", group["sender"].astype(str).nunique())
print("Unique recipient lists:", group["to"].astype(str).nunique())
print("Unique mailboxes:", group["mailbox"].nunique())

print("\nSENDER DISTRIBUTION")
print(group["sender"].astype(str).value_counts().head(10))

print("\nRECIPIENT LISTS")
for recipients, count in group["to"].astype(str).value_counts().head(10).items():
    print(f"{count} occurrences: {recipients[:300]}")

print("\nDATE DISTRIBUTION")
print(group["date_raw"].value_counts().head(10))

print("\nARCHIVE LOCATIONS")
for _, row in group.head(20).iterrows():
    print(
        row["mailbox"],
        "|",
        row["message_id"],
        "|",
        row["archive_path"]
    )

print("\nBODY LENGTHS")
print(group["body"].str.len().describe())

print("\nAUDIT COMPLETE")
