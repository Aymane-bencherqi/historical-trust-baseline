from pathlib import Path
from collections import Counter
import pandas as pd

folder = Path("data/processed/enron_header_batches_v2")
files = sorted(folder.glob("part_*.parquet"))

x_to_counts = Counter()
to_counts = Counter()
x_to_examples = {}
x_to_multi = 0
x_to_empty = 0

for file in files:
    df = pd.read_parquet(file, columns=["to", "x_to"])

    for value in df["x_to"].dropna():
        value = str(value).strip()
        if not value:
            x_to_empty += 1
            continue
        x_to_counts[value] += 1
        x_to_examples.setdefault(value, value)

        if any(sep in value for sep in [";", "\n", " and "]):
            x_to_multi += 1

    for value in df["to"].dropna():
        value = str(value).strip()
        if value:
            to_counts[value] += 1

print("UNIQUE X-To values:", len(x_to_counts))
print("X-To records with separators suggesting multiple recipients:", x_to_multi)
print("Empty X-To values:", x_to_empty)

print("\nTOP 25 X-To values:")
for value, count in x_to_counts.most_common(25):
    print(f"{count:>7,} | {value[:250]}")

print("\nTOP 15 STANDARD To values:")
for value, count in to_counts.most_common(15):
    print(f"{count:>7,} | {value[:250]}")

print("\nX-To values containing 'all', 'everyone', 'worldwide', or 'distribution':")
terms = ("all", "everyone", "worldwide", "distribution")
matches = [
    (value, count) for value, count in x_to_counts.most_common()
    if any(term in value.lower() for term in terms)
]
for value, count in matches[:30]:
    print(f"{count:>7,} | {value[:250]}")
