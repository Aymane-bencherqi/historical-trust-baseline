from collections import defaultdict
import pandas as pd

INPUT = "data/processed/enron_canonical_events/enron_canonical_events.parquet"
OUTPUT = "data/processed/enron_sender_recipient_relationships.parquet"

def normalize_addresses(value):
    if value is None:
        return []

    if hasattr(value, "tolist"):
        value = value.tolist()

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, (list, tuple)):
        return []

    addresses = set()

    for item in value:
        if not isinstance(item, str):
            continue

        address = item.strip().lower()

        if "@" in address and " " not in address:
            addresses.add(address)

    return sorted(addresses)


print("Loading canonical Enron events...")
df = pd.read_parquet(INPUT)

relationships = defaultdict(lambda: {
    "direct_count": 0,
    "small_group_count": 0,
    "large_group_count": 0,
    "broadcast_count": 0,
    "first_seen": None,
    "last_seen": None
})

invalid_sender = 0
invalid_date = 0
messages_processed = 0

print("Building sender-recipient relationships...")

for row in df[["sender", "to", "timestamp"]].itertuples(index=False):
    senders = normalize_addresses(row.sender)
    recipients = normalize_addresses(row.to)

    if len(senders) != 1:
        invalid_sender += 1
        continue

    if not recipients:
        continue

    timestamp = pd.to_datetime(row.timestamp, utc=True, errors="coerce")

    if pd.isna(timestamp):
        invalid_date += 1
        continue

    sender = senders[0]
    recipient_count = len(recipients)

    if recipient_count == 1:
        category = "direct_count"
    elif recipient_count <= 10:
        category = "small_group_count"
    elif recipient_count <= 100:
        category = "large_group_count"
    else:
        category = "broadcast_count"

    for recipient in recipients:
        if sender == recipient:
            continue

        key = (sender, recipient)
        record = relationships[key]

        record[category] += 1

        if record["first_seen"] is None or timestamp < record["first_seen"]:
            record["first_seen"] = timestamp

        if record["last_seen"] is None or timestamp > record["last_seen"]:
            record["last_seen"] = timestamp

    messages_processed += 1

print("Converting results...")

records = []

for (sender, recipient), stats in relationships.items():
    records.append({
        "sender": sender,
        "recipient": recipient,
        **stats,
        "total_events": (
            stats["direct_count"]
            + stats["small_group_count"]
            + stats["large_group_count"]
            + stats["broadcast_count"]
        )
    })

result = pd.DataFrame(records)

result.to_parquet(OUTPUT, index=False)

print("\n========== RELATIONSHIP INDEX ==========")
print("Canonical events:", len(df))
print("Messages processed:", messages_processed)
print("Invalid sender records skipped:", invalid_sender)
print("Invalid date records skipped:", invalid_date)
print("Unique sender-recipient pairs:", len(result))
print("Output:", OUTPUT)

target = "karen.cordova@enron.com"

karen = result[result["sender"] == target].copy()
karen = karen.sort_values("total_events", ascending=False)

print("\n========== KAREN CORDOVA ==========")
print("Unique historical recipients:", len(karen))

print("\nTop 10 recipients:")
print(karen.head(10).to_string(index=False))

test_recipient = "test@example.com"
match = result[
    (result["sender"] == target)
    & (result["recipient"] == test_recipient)
]

print("\nTest recipient relationship:")
if match.empty:
    print("NO HISTORICAL RELATIONSHIP FOUND")
else:
    print(match.to_string(index=False))
