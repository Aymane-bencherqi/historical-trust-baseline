from pathlib import Path
from collections import Counter
from email.utils import getaddresses
import json
import re
import pandas as pd

INPUT = Path("data/processed/enron_header_batches_v2")
OUTPUT = Path("data/processed/enron_message_level")
OUTPUT.mkdir(parents=True, exist_ok=True)

EMAIL_PATTERN = re.compile(
    r"^[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+$"
)

def parse_addresses(value):
    if value is None or pd.isna(value):
        return []

    addresses = []

    for _, address in getaddresses([str(value)]):
        address = address.strip().lower()

        if EMAIL_PATTERN.fullmatch(address):
            addresses.append(address)

    return list(dict.fromkeys(addresses))


def classify_message(recipient_count):
    if recipient_count == 0:
        return "no_valid_recipient"
    elif recipient_count == 1:
        return "direct"
    elif recipient_count <= 10:
        return "small_group"
    elif recipient_count <= 100:
        return "large_group"
    else:
        return "broadcast"


files = sorted(INPUT.glob("part_*.parquet"))

total_messages = 0
missing_ids = 0
duplicate_ids = 0
invalid_senders = 0
invalid_dates = 0

category_counts = Counter()
recipient_distribution = Counter()

output_file = OUTPUT / "enron_messages.parquet"

# Build one output file incrementally using batches
for i, file in enumerate(files, 1):
    df = pd.read_parquet(
        file,
        columns=["message_id", "date", "from", "to"]
    )

    rows = []

    for mid, date_raw, sender_raw, to_raw in zip(
        df["message_id"],
        df["date"],
        df["from"],
        df["to"]
    ):
        total_messages += 1

        if mid is None or pd.isna(mid):
            missing_ids += 1
            continue

        sender_addresses = parse_addresses(sender_raw)
        recipients = parse_addresses(to_raw)

        sender = (
            sender_addresses[0]
            if len(sender_addresses) == 1
            else None
        )

        if sender is None:
            invalid_senders += 1

        timestamp = pd.to_datetime(
            date_raw,
            errors="coerce",
            utc=True
        )

        if pd.isna(timestamp):
            invalid_dates += 1

        recipient_count = len(recipients)
        category = classify_message(recipient_count)

        category_counts[category] += 1
        recipient_distribution[recipient_count] += 1

        rows.append({
            "message_id": str(mid),
            "timestamp": timestamp,
            "sender": sender,
            "recipient_count": recipient_count,
            "communication_type": category
        })

    batch = pd.DataFrame(rows)

    # Append each batch to a separate Parquet file
    batch_file = OUTPUT / f"messages_{i:05d}.parquet"
    batch.to_parquet(batch_file, index=False)

    print(f"Processed {i}/{len(files)}: {file.name}")

summary = {
    "total_source_messages": total_messages,
    "messages_written": sum(category_counts.values()),
    "missing_message_ids": missing_ids,
    "invalid_sender_messages": invalid_senders,
    "invalid_dates": invalid_dates,
    "communication_categories": dict(category_counts),
    "recipient_count_distribution": {
        str(k): v for k, v in sorted(recipient_distribution.items())
    }
}

with open(OUTPUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nMESSAGE-LEVEL DATASET SUMMARY")
print(json.dumps({
    k: v for k, v in summary.items()
    if k != "recipient_count_distribution"
}, indent=2))

print("\nCommunication category percentages:")

written = summary["messages_written"]

for category, count in category_counts.most_common():
    percentage = count / written * 100 if written else 0
    print(f"{category:25} {count:>9,} ({percentage:6.2f}%)")

print("\nSaved to:", OUTPUT)
