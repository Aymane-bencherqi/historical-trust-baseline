from pathlib import Path
import pandas as pd

GRAPH = Path("data/processed/enron_to_graph")
HEADERS = Path("data/processed/enron_header_batches_v2")

# Count recipients per message
parts = [
    pd.read_parquet(f, columns=["message_id", "sender", "recipient"])
    for f in sorted(GRAPH.glob("edges_*.parquet"))
]
edges = pd.concat(parts, ignore_index=True)

counts = (
    edges.groupby("message_id")
    .agg(
        recipient_count=("recipient", "nunique"),
        sender=("sender", "first")
    )
    .reset_index()
    .sort_values("recipient_count", ascending=False)
)

top = counts.head(30)

# Retrieve corresponding original header metadata
metadata = []

for file in sorted(HEADERS.glob("part_*.parquet")):
    df = pd.read_parquet(
        file,
        columns=["message_id", "date", "to", "x_to", "x_folder"]
    )
    matched = df[df["message_id"].isin(top["message_id"])]
    if not matched.empty:
        metadata.append(matched)

metadata = pd.concat(metadata, ignore_index=True)

result = top.merge(metadata, on="message_id", how="left")

print("\nTOP 30 HIGH-RECIPIENT MESSAGES")
print(result.to_string(index=False, max_colwidth=100))

print("\nRECIPIENT COUNT DISTRIBUTION")
print(
    counts["recipient_count"]
    .describe(percentiles=[.50, .75, .90, .95, .99])
    .to_string()
)

print("\nMessages with at least 50 recipients:", 
      int((counts["recipient_count"] >= 50).sum()))
print("Messages with at least 100 recipients:", 
      int((counts["recipient_count"] >= 100).sum()))
