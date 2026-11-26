from pathlib import Path
from collections import Counter
from email.utils import getaddresses
import pandas as pd
import re

folder = Path("data/processed/enron_header_batches_v2")
files = sorted(folder.glob("part_*.parquet"))

senders = Counter()
recipients = Counter()
sender_invalid = 0
recipient_invalid = 0
internal_edges = 0
external_edges = 0
self_edges = 0
message_count = 0
edge_count = 0

def parse_addresses(value):
    if not value:
        return []
    parsed = getaddresses([str(value)])
    return list(dict.fromkeys(
        address.strip().lower()
        for _, address in parsed
        if re.fullmatch(r"[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+", address.strip())
    ))

for file in files:
    df = pd.read_parquet(file, columns=["from", "to"])

    for sender_raw, to_raw in zip(df["from"], df["to"]):
        message_count += 1
        sender_list = parse_addresses(sender_raw)
        recipient_list = parse_addresses(to_raw)

        if len(sender_list) != 1:
            sender_invalid += 1
            continue

        sender = sender_list[0]
        senders[sender] += 1

        if not recipient_list:
            recipient_invalid += 1
            continue

        for recipient in recipient_list:
            recipients[recipient] += 1
            edge_count += 1

            if sender == recipient:
                self_edges += 1
            elif sender.endswith("@enron.com") and recipient.endswith("@enron.com"):
                internal_edges += 1
            else:
                external_edges += 1

print("MESSAGE / EDGE COUNTS")
print("Messages:", f"{message_count:,}")
print("Unique senders:", f"{len(senders):,}")
print("Unique recipients:", f"{len(recipients):,}")
print("Generated To edges:", f"{edge_count:,}")
print("Messages with invalid/non-single From:", f"{sender_invalid:,}")
print("Messages with no valid To:", f"{recipient_invalid:,}")
print("Self-addressed edges:", f"{self_edges:,}")
print("Internal edges:", f"{internal_edges:,}")
print("Edges involving external addresses:", f"{external_edges:,}")

print("\nTOP 30 SENDERS")
for address, count in senders.most_common(30):
    print(f"{count:>7,} | {address}")

print("\nTOP 40 RECIPIENTS")
for address, count in recipients.most_common(40):
    print(f"{count:>7,} | {address}")

print("\nPOSSIBLE GROUP / ALIAS RECIPIENTS")
terms = ("all", "everyone", "worldwide", "group", "list", "dl-", "houston")
candidates = [
    (address, count) for address, count in recipients.most_common()
    if any(term in address.split("@")[0] for term in terms)
]
for address, count in candidates[:40]:
    print(f"{count:>7,} | {address}")
