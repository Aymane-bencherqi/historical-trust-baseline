from pathlib import Path
import pandas as pd
import json

MESSAGE_DIR = Path("data/processed/enron_message_level")
GRAPH_DIR = Path("data/processed/enron_to_graph")

# Load message-level records
message_files = sorted(MESSAGE_DIR.glob("messages_*.parquet"))
messages = pd.concat(
    [pd.read_parquet(f) for f in message_files],
    ignore_index=True
)

# Check Message-ID uniqueness
duplicate_ids = int(messages["message_id"].duplicated().sum())

# Aggregate graph edges per Message-ID
edge_files = sorted(GRAPH_DIR.glob("edges_*.parquet"))
edge_counts = []

for file in edge_files:
    df = pd.read_parquet(file, columns=["message_id"])
    edge_counts.append(
        df.groupby("message_id").size().rename("graph_recipient_count")
    )

graph_counts = (
    pd.concat(edge_counts)
    .groupby(level=0)
    .sum()
    .reset_index()
)

# Compare counts
comparison = messages.merge(
    graph_counts,
    on="message_id",
    how="left"
)

comparison["graph_recipient_count"] = (
    comparison["graph_recipient_count"].fillna(0).astype(int)
)

comparison["count_difference"] = (
    comparison["recipient_count"] -
    comparison["graph_recipient_count"]
)

mismatches = comparison[
    comparison["count_difference"] != 0
]

print("MESSAGE-LEVEL / GRAPH RECONCILIATION")
print(json.dumps({
    "message_level_rows": len(messages),
    "unique_message_ids": messages["message_id"].nunique(),
    "duplicate_message_ids": duplicate_ids,
    "graph_messages_with_edges": len(graph_counts),
    "messages_with_count_mismatch": len(mismatches),
    "total_message_level_recipients": int(messages["recipient_count"].sum()),
    "total_graph_edges": int(graph_counts["graph_recipient_count"].sum())
}, indent=2))

if not mismatches.empty:
    print("\nMISMATCHED MESSAGES")
    print(mismatches[
        [
            "message_id", "sender", "recipient_count",
            "graph_recipient_count", "communication_type",
            "count_difference"
        ]
    ].to_string(index=False))

print("\nINVALID SENDER RECORDS")
print(
    messages[messages["sender"].isna()][
        ["message_id", "recipient_count", "communication_type", "timestamp"]
    ].to_string(index=False)
)

print("\nINVALID DATE RECORDS")
print(
    messages[messages["timestamp"].isna()][
        ["message_id", "sender", "recipient_count", "communication_type"]
    ].to_string(index=False)
)
