from pathlib import Path
from collections import Counter
import re
import pandas as pd

folder = Path("data/processed/enron_header_batches_v2")
files = sorted(folder.glob("part_*.parquet"))

email_pattern = re.compile(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}")
counts = Counter()
examples = {}

for file in files:
    df = pd.read_parquet(file, columns=["x_to"])

    for raw in df["x_to"].dropna():
        value = str(raw).strip()
        emails = email_pattern.findall(value)

        if not value:
            category = "empty"
        elif len(emails) >= 2:
            category = "multiple_email_addresses"
        elif len(emails) == 1 and ("<" in value or ">" in value):
            category = "single_email_with_display_name_or_metadata"
        elif len(emails) == 1:
            category = "single_email"
        elif any(x in value for x in [",", ";", "\n"]):
            category = "possible_multiple_names"
        else:
            category = "single_name_or_alias"

        counts[category] += 1
        examples.setdefault(category, [])
        if len(examples[category]) < 8:
            examples[category].append(value)

total = sum(counts.values())

print("RECIPIENT STRUCTURE")
for category, count in counts.most_common():
    print(f"{category:50} {count:>9,} ({count/total*100:.2f}%)")

for category, values in examples.items():
    print(f"\n--- {category} ---")
    for value in values:
        print(value[:300])
