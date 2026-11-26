import pandas as pd

PATH = "data/processed/enron_representative_sample.parquet"

df = pd.read_parquet(PATH)
df["parsed_date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)

print("TOTAL MESSAGES:", len(df))
print("UNPARSEABLE DATES:", df["parsed_date"].isna().sum())

print("\nYEAR DISTRIBUTION")
print("=" * 40)
print(df["parsed_date"].dt.year.value_counts(dropna=False).sort_index())

print("\nDATE RANGE")
print("=" * 40)
print("Earliest:", df["parsed_date"].min())
print("Latest:", df["parsed_date"].max())

# Provisional audit window only, not yet a final filtering decision.
outside = df[
    df["parsed_date"].isna()
    | (df["parsed_date"].dt.year < 1998)
    | (df["parsed_date"].dt.year > 2002)
]

print("\nOUTSIDE PROVISIONAL 1998-2002 WINDOW")
print("=" * 40)
print("Count:", len(outside))

for _, row in outside.iterrows():
    print(
        row["parsed_date"],
        "|", row["sender"],
        "|", row["subject"],
        "|", row["archive_path"]
    )
