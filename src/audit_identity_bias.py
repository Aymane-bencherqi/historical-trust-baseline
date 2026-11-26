import pandas as pd

df = pd.read_parquet("data/processed/meajor_cleaned.parquet")

print("\nIDENTITY AND TEMPORAL BIAS AUDIT")
print("=" * 65)

# 1. Sender identities occurring in both classes
sender_labels = df.groupby("sender")["label"].nunique()

mixed_senders = set(sender_labels[sender_labels > 1].index)
print("\n1. SENDER IDENTITIES SHARED ACROSS LABELS")
print("Senders appearing in both classes:", len(mixed_senders))

# 2. Sender identities occurring in multiple sources
sender_sources = df.groupby("sender")["source"].nunique()

multi_source_senders = set(
    sender_sources[sender_sources > 1].index
)

print("\n2. SENDER IDENTITIES ACROSS SOURCES")
print("Senders appearing in multiple sources:", len(multi_source_senders))

# 3. Sender reuse by source and label
print("\n3. SENDER REUSE BY SOURCE AND LABEL")

for (source, label), group in df.groupby(["source", "label"]):
    counts = group["sender"].value_counts()

    print(
        f"{source} | label={label}: "
        f"records={len(group)}, "
        f"unique_senders={counts.size}, "
        f"repeated_senders={(counts > 1).sum()}, "
        f"senders_5plus={(counts >= 5).sum()}"
    )

# 4. Timestamp plausibility
print("\n4. TIMESTAMP PLAUSIBILITY")

dates = pd.to_datetime(df["date"], errors="coerce", utc=True)

df["year"] = dates.dt.year

for source, group in df.groupby("source"):
    print(f"\n{source}")

    for label, subset in group.groupby("label"):
        years = subset["year"]

        print(
            f"label={label}: "
            f"1990-2010={years.between(1990, 2010).sum()}, "
            f"outside_range={(~years.between(1990, 2010)).sum()}, "
            f"median_year={years.median()}"
        )

# 5. Relationship consistency
print("\n5. REPEATED PAIR LABEL CONSISTENCY")

pair_labels = (
    df.groupby(["sender", "receiver"])["label"]
    .nunique()
)

print("Unique sender-recipient pairs:", len(pair_labels))
print(
    "Pairs appearing with both labels:",
    (pair_labels > 1).sum()
)

print("\nAudit completed.")
