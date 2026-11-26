import pandas as pd

df = pd.read_parquet("data/raw/meajor.parquet.gzip")

df["label"] = pd.to_numeric(df["label"], errors="coerce")
df["parsed_date"] = pd.to_datetime(
    df["date"], errors="coerce", utc=True
)
df["year"] = df["parsed_date"].dt.year

print("\nDATE QUALITY INVESTIGATION")
print("=" * 60)

print("\n1. YEAR DISTRIBUTION")
print(df["year"].value_counts().sort_index().to_string())

print("\n2. YEARS OUTSIDE 1990-2010")

outside = df[
    (df["year"] < 1990) | (df["year"] > 2010)
]

print("Total suspicious dates:", len(outside))

print("\nBy source and label:")
print(
    pd.crosstab(
        [outside["source"], outside["label"]],
        outside["year"].apply(
            lambda y: "Before 1990" if y < 1990 else "After 2010"
        )
    ).to_string()
)

print("\n3. MOST EXTREME ORIGINAL DATE VALUES")

for _, row in pd.concat([
    df.nsmallest(10, "year"),
    df.nlargest(10, "year")
]).iterrows():
    print(
        "Source:", row["source"],
        "| Label:", row["label"],
        "| Original date:", repr(row["date"]),
        "| Parsed year:", row["year"]
    )

print("\n4. YEAR RANGE BY SOURCE AND LABEL")

for (source, label), group in df.groupby(
    ["source", "label"], dropna=False
):
    years = group["year"].dropna()
    if len(years):
        print(
            f"{source} | label={label} | "
            f"min={years.min()} | max={years.max()} | "
            f"outside 1990-2010="
            f"{((years < 1990) | (years > 2010)).sum()}"
        )

print("\nInvestigation completed.")
