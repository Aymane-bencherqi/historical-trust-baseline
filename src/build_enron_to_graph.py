from pathlib import Path
from collections import Counter
from email.utils import getaddresses
import json
import re
import pandas as pd

INPUT = Path("data/processed/enron_header_batches_v2")
OUTPUT = Path("data/processed/enron_to_graph")
OUTPUT.mkdir(parents=True, exist_ok=True)

def parse_addresses(value):
    if value is None or pd.isna(value):
        return []
    return list(dict.fromkeys(
        address.strip().lower()
        for _, address in getaddresses([str(value)])
        if re.fullmatch(
            r"[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+",
            address.strip()
        )
    ))

senders = Counter()
recipients = Counter()
total_messages = 0
invalid_senders = 0
no_valid_to = 0
total_edges = 0
internal = 0
external = 0
self_edges = 0

files = sorted(INPUT.glob("part_*.parquet"))

for i, file in enumerate(files, 1):
    df = pd.read_parquet(file, columns=["message_id", "from", "to"])
    edges = []

    for mid, sender_raw, to_raw in zip(
        df["message_id"], df["from"], df["to"]
    ):
        total_messages += 1
        sender_list = parse_addresses(sender_raw)

        if len(sender_list) != 1:
            invalid_senders += 1
            continue

        sender = sender_list[0]
        senders[sender] += 1
        to_list = parse_addresses(to_raw)

        if not to_list:
            no_valid_to += 1
            continue

        for recipient in to_list:
            edges.append({
                "message_id": str(mid),
                "sender": sender,
                "recipient": recipient
            })
            recipients[recipient] += 1
            total_edges += 1

            if sender == recipient:
                self_edges += 1
            elif sender.endswith("@enron.com") and recipient.endswith("@enron.com"):
                internal += 1
            else:
                external += 1

    if edges:
        pd.DataFrame(edges).to_parquet(
            OUTPUT / f"edges_{i:05d}.parquet",
            index=False
        )

    print(f"Processed {i}/{len(files)}: {file.name}")

summary = {
    "recipient_source": "To only",
    "total_messages": total_messages,
    "invalid_sender_messages": invalid_senders,
    "messages_without_valid_to": no_valid_to,
    "unique_senders": len(senders),
    "unique_recipients": len(recipients),
    "unique_message_recipient_edges": total_edges,
    "internal_edges": internal,
    "external_edges": external,
    "self_edges": self_edges,
    "top_30_senders": senders.most_common(30),
    "top_40_recipients": recipients.most_common(40)
}

with open(OUTPUT / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nTO-ONLY GRAPH SUMMARY")
print(json.dumps({
    k: v for k, v in summary.items()
    if k not in ("top_30_senders", "top_40_recipients")
}, indent=2))

print("\nTop 20 recipients:")
for address, count in recipients.most_common(20):
    print(f"{count:>8,} | {address}")

print("\nSaved to:", OUTPUT)
