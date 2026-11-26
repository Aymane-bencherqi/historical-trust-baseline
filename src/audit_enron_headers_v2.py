from pathlib import Path
import pandas as pd

folder = Path("data/processed/enron_header_batches_v2")
files = sorted(folder.glob("part_*.parquet"))

print("Batch files:", len(files))

total = 0
missing = {}
id_counts = {}
samples = []

fields = [
    "message_id", "date", "from", "to", "cc", "bcc",
    "reply_to", "in_reply_to", "references", "received",
    "x_from", "x_to", "x_cc", "x_bcc",
    "x_folder", "x_origin", "x_filename"
]

for file in files:
    df = pd.read_parquet(file)
    total += len(df)

    for field in fields:
        missing[field] = missing.get(field, 0) + int(df[field].isna().sum())

    ids = df["message_id"].dropna()
    for value in ids:
        id_counts[value] = id_counts.get(value, 0) + 1

    if len(samples) < 3:
        samples.extend(df.head(3 - len(samples)).to_dict("records"))

print("\nTotal records:", f"{total:,}")
print("Unique Message-IDs:", f"{len(id_counts):,}")
print("Duplicate Message-ID values:", sum(1 for n in id_counts.values() if n > 1))

print("\nHeader coverage:")
for field in fields:
    present = total - missing[field]
    pct = 100 * present / total if total else 0
    print(f"{field:15} {present:>9,} present | {pct:6.2f}%")

print("\nSample records:")
for row in samples:
    for field in ["message_id", "date", "from", "to", "in_reply_to",
                  "references", "x_from", "x_to", "x_folder", "x_origin"]:
        print(f"{field}: {row.get(field)}")
    print("-" * 50)
