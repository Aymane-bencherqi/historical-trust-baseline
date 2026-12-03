from pathlib import Path
import pandas as pd
import re
import json

INPUT = Path("data/processed/enron_to_graph")
files = sorted(INPUT.glob("edges_*.parquet"))

total_rows = 0
null_counts = {"message_id": 0, "sender": 0, "recipient": 0}
duplicate_edges = 0
invalid_addresses = 0
messages_with_edges = set()
recipient_counts = []

for file in files:
    df = pd.read_parquet(file)
    total_rows += len(df)

    for col in null_counts:
        null_counts[col] += int(df[col].isna().sum())

    duplicate_edges += int(
        df.duplicated(["message_id", "sender", "recipient"]).sum()
    )

    address_pattern = r"^[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+$"

    invalid_addresses += int(
        (~df["sender"].str.match(address_pattern, na=False)).sum()
    )
    invalid_addresses += int(
        (~df["recipient"].str.match(address_pattern, na=False)).sum()
    )

    messages_with_edges.update(df["message_id"].dropna().unique())

    recipient_counts.extend(
        df.groupby("message_id").size().tolist()
    )

summary = {
    "edge_rows": total_rows,
    "unique_messages_with_edges": len(messages_with_edges),
    "null_values": null_counts,
    "duplicate_message_sender_recipient_edges": duplicate_edges,
    "invalid_sender_or_recipient_addresses": invalid_addresses,
    "messages_with_multiple_recipients": sum(
        count > 1 for count in recipient_counts
    ),
    "max_recipients_per_message": max(recipient_counts, default=0)
}

print(json.dumps(summary, indent=2))
