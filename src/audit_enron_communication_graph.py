from pathlib import Path
from collections import Counter
from email.utils import getaddresses
import json
import re
import pandas as pd

INPUT_DIR = Path("data/processed/enron_header_batches_v2")
OUTPUT_DIR = Path("data/processed/enron_graph_edges")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def parse_addresses(value):
    if value is None or pd.isna(value):
        return []
    parsed = getaddresses([str(value)])
    return list(dict.fromkeys(
        address.strip().lower()
        for _, address in parsed
        if re.fullmatch(
            r"[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+",
            address.strip()
        )
    ))

senders = Counter()
recipients = Counter()
recipient_types = Counter()
field_edge_counts = Counter()
field_message_counts = Counter()

total_messages = 0
invalid_sender_messages = 0
messages_without_recipients = 0
messages_with_edges = 0
self_edges = 0
internal_edges = 0
external_edges = 0
total_edges = 0

files = sorted(INPUT_DIR.glob("part_*.parquet"))

if not files:
    raise FileNotFoundError(f"No parquet files found in {INPUT_DIR}")

for file_index, file in enumerate(files, start=1):
    df = pd.read_parquet(
        file,
        columns=["message_id", "from", "to", "cc", "bcc"]
    )

    edges = []

    for message_id, sender_raw, to_raw, cc_raw, bcc_raw in zip(
        df["message_id"],
        df["from"],
        df["to"],
        df["cc"],
        df["bcc"]
    ):
        total_messages += 1

        sender_list = parse_addresses(sender_raw)

        if len(sender_list) != 1:
            invalid_sender_messages += 1
            continue

        sender = sender_list[0]
        senders[sender] += 1

        fields = {
            "To": parse_addresses(to_raw),
            "Cc": parse_addresses(cc_raw),
            "Bcc": parse_addresses(bcc_raw)
        }

        recipient_field_map = {}

        for field_name, addresses in fields.items():
            if addresses:
                field_message_counts[field_name] += 1

            for address in addresses:
                field_edge_counts[field_name] += 1
                recipient_field_map.setdefault(address, set()).add(field_name)

        if not recipient_field_map:
            messages_without_recipients += 1
            continue

        messages_with_edges += 1

        for recipient, types in recipient_field_map.items():
            types_sorted = sorted(types)
            type_label = ";".join(types_sorted)

            edges.append({
                "message_id": str(message_id),
                "sender": sender,
                "recipient": recipient,
                "recipient_type": type_label
            })

            recipients[recipient] += 1
            recipient_types[type_label] += 1
            total_edges += 1

            if sender == recipient:
                self_edges += 1
            elif sender.endswith("@enron.com") and recipient.endswith("@enron.com"):
                internal_edges += 1
            else:
                external_edges += 1

    if edges:
        edge_df = pd.DataFrame(edges)
        output_file = OUTPUT_DIR / f"edges_{file_index:05d}.parquet"
        edge_df.to_parquet(output_file, index=False)

    print(f"Processed {file_index}/{len(files)}: {file.name}")

summary = {
    "total_messages": total_messages,
    "invalid_sender_messages": invalid_sender_messages,
    "messages_without_valid_recipients": messages_without_recipients,
    "messages_with_edges": messages_with_edges,
    "unique_senders": len(senders),
    "unique_recipients": len(recipients),
    "unique_message_recipient_edges": total_edges,
    "self_edges": self_edges,
    "internal_edges": internal_edges,
    "external_edges": external_edges,
    "recipient_field_message_counts": dict(field_message_counts),
    "recipient_field_edge_counts": dict(field_edge_counts),
    "recipient_type_combinations": dict(recipient_types),
    "top_30_senders": senders.most_common(30),
    "top_40_recipients": recipients.most_common(40)
}

summary_file = OUTPUT_DIR / "graph_audit_summary.json"
with summary_file.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nGRAPH AUDIT SUMMARY")
print(json.dumps({
    key: value for key, value in summary.items()
    if key not in ("top_30_senders", "top_40_recipients")
}, indent=2))

print("\nTOP 20 RECIPIENTS")
for address, count in recipients.most_common(20):
    print(f"{count:>8,} | {address}")

print("\nSaved edge files to:", OUTPUT_DIR)
print("Saved summary to:", summary_file)
