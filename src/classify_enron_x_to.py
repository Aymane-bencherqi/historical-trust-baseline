from pathlib import Path
from collections import Counter
import re
import pandas as pd

folder = Path("data/processed/enron_header_batches_v2")
files = sorted(folder.glob("part_*.parquet"))

group_pattern = re.compile(
    r"\b(all|everyone|worldwide|employees|distribution|"
    r"mailing list|group|dl[-_])\b",
    re.I
)
email_pattern = re.compile(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}")

counts = Counter()
examples = {k: [] for k in [
    "individual_email", "individual_name",
    "likely_group", "ambiguous"
]}

for file in files:
    df = pd.read_parquet(file, columns=["x_to"])

    for raw in df["x_to"].dropna():
        value = str(raw).strip()

        if not value:
            continue

        emails = email_pattern.findall(value)

        if group_pattern.search(value):
            category = "likely_group"
        elif len(emails) > 1:
            category = "ambiguous"
        elif len(emails) == 1 and len(value.split()) <= 4:
            category = "individual_email"
        elif len(emails) == 0 and not any(
            separator in value for separator in [";", "\n"]
        ):
            category = "individual_name"
        else:
            category = "ambiguous"

        counts[category] += 1

        if len(examples[category]) < 12:
            examples[category].append(value)

print("PROVISIONAL X-To CLASSIFICATION")
total = sum(counts.values())

for category, count in counts.most_common():
    print(f"{category:20} {count:>9,} ({count/total*100:.2f}%)")

for category, values in examples.items():
    print(f"\n--- {category.upper()} EXAMPLES ---")
    for value in values:
        print(value[:300])
