from pathlib import Path
from collections import Counter
from email.utils import getaddresses
import pandas as pd

folder = Path("data/processed/enron_header_batches_v2")
files = sorted(folder.glob("part_*.parquet"))

counts = Counter()
examples = {}

for file in files:
    df = pd.read_parquet(file, columns=["to"])

    for raw in df["to"]:
        if pd.isna(raw) or not str(raw).strip():
            counts["missing"] += 1
            continue

        value = str(raw).replace("\n---\n", ",")
        parsed = getaddresses([value])

        valid = [
            (name, address)
            for name, address in parsed
            if "@" in address and "." in address.rsplit("@", 1)[-1]
        ]

        if not valid:
            category = "unparseable"
        elif len(valid) == 1:
            category = "one_recipient"
        else:
            category = "multiple_recipients"

        counts[category] += 1

        if len(examples.setdefault(category, [])) < 10:
            examples[category].append({
                "raw": value,
                "parsed": valid
            })

total = sum(counts.values())

print("STANDARD TO FIELD AUDIT")
for category, count in counts.most_common():
    print(f"{category:25} {count:>9,} ({count/total*100:.2f}%)")

for category, items in examples.items():
    print(f"\n--- {category.upper()} EXAMPLES ---")
    for item in items:
        print("RAW:", item["raw"][:300])
        print("PARSED:", item["parsed"])
        print()
