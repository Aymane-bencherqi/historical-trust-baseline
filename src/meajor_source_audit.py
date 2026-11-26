import pandas as pd

PATH = "data/raw/meajor.parquet.gzip"

df = pd.read_parquet(PATH)

# Parse labels and dates
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df["date_parsed"] = pd.to_datetime(
    df["date"], errors="coerce", utc=True
)

print("\nMEAJOR SOURCE AND LABEL AUDIT")
print("=" * 65)

print("\n1. SOURCE x LABEL COUNTS")
print(
    pd.crosstab(
        df["source"],
        df["label"],
        margins=True,
        dropna=False
    ).to_string()
)

print("\n2. LABEL PROPORTIONS WITHIN EACH SOURCE")
print(
    pd.crosstab(
        df["source"],
        df["label"],
        normalize="index",
        dropna=False
    ).round(4).to_string()
)

print("\n3. DATE COVERAGE BY SOURCE AND LABEL")

for source in sorted(df["source"].dropna().unique()):
    for label in sorted(df["label"].dropna().unique()):
        subset = df[
            (df["source"] == source) &
            (df["label"] == label)
        ]

        dates = subset["date_parsed"].dropna()

        print(
            f"\nSource={source}, Label={label}, "
            f"Rows={len(subset):,}, "
            f"Valid dates={len(dates):,}"
        )

        if len(dates):
            print("Earliest:", dates.min())
            print("Latest:", dates.max())

print("\n4. DATE PARSING")
print("Invalid or missing dates:", df["date_parsed"].isna().sum())

print("\n5. URL FIELD CONSISTENCY")
url_count = pd.to_numeric(df["url_count"], errors="coerce")
print("Missing URL strings:", df["urls"].isna().sum())
print("Rows with url_count > 0:", (url_count > 0).sum())
print("Rows with url_count = 0:", (url_count == 0).sum())
print("Rows with missing URL strings but url_count > 0:",
      (df["urls"].isna() & (url_count > 0)).sum())

print("\n6. ATTACHMENT FIELD CONSISTENCY")
attachment_count = pd.to_numeric(
    df["attachment_count"], errors="coerce"
)
print("Missing attachment_types:", df["attachment_types"].isna().sum())
print("Rows with attachment_count > 0:",
      (attachment_count > 0).sum())
print("Rows with attachment_count = 0:",
      (attachment_count == 0).sum())

print("\n7. DATA QUALITY")
print("Missing source:", df["source"].isna().sum())
print("Missing label:", df["label"].isna().sum())
print("Exact duplicate rows:", df.duplicated().sum())

print("\nAUDIT COMPLETED")
