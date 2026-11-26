import pandas as pd

PATH = "data/processed/enron_full.parquet"

df = pd.read_parquet(PATH, columns=[
    "archive_path", "mailbox", "message_id",
    "date_raw", "date_utc", "sender", "subject"
])

df["date_utc"] = pd.to_datetime(df["date_utc"], errors="coerce", utc=True)
df["year"] = df["date_utc"].dt.year

print("\nYEAR DISTRIBUTION")
print("=" * 50)
print(df["year"].value_counts(dropna=False).sort_index().to_string())

print("\nDATE QUALITY SUMMARY")
print("=" * 50)
print("Total:", len(df))
print("Missing normalized dates:", df["date_utc"].isna().sum())
print("Before 1997:", (df["year"] < 1997).sum())
print("After 2002:", (df["year"] > 2002).sum())

for year in [1980, 1986, 1997, 1998, 2004, 2005, 2007, 2012, 2020, 2024, 2043, 2044]:
    subset = df[df["year"] == year]

    if subset.empty:
        continue

    print(f"\nYEAR {year}: {len(subset)} MESSAGES")
    print("-" * 50)

    print("Top mailboxes:")
    print(subset["mailbox"].value_counts().head(10).to_string())

    print("\nExamples:")
    for _, row in subset.head(5).iterrows():
        print({
            "date_raw": row["date_raw"],
            "sender": row["sender"],
            "subject": row["subject"][:100] if row["subject"] else "",
            "archive_path": row["archive_path"]
        })

print("\nAUDIT COMPLETE")
