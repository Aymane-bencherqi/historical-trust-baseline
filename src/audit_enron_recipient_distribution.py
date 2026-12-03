from pathlib import Path
import pandas as pd
import json

INPUT = Path("data/processed/enron_to_graph")
OUTPUT = Path("data/processed/enron_to_graph")
files = sorted(INPUT.glob("edges_*.parquet"))

counts = []

for file in files:
    df = pd.read_parquet(file, columns=["message_id"])
    counts.append(
        df.groupby("message_id").size().rename("recipient_count")
    )

message_counts = pd.concat(counts).groupby(level=0).sum()

bins = [
    ("1 recipient", 1, 1),
    ("2-10 recipients", 2, 10),
    ("11-50 recipients", 11, 50),
    ("51-100 recipients", 51, 100),
    ("More than 100", 101, float("inf"))
]

summary = {}

for name, lower, upper in bins:
    mask = message_counts.between(lower, upper) if upper != float("inf") else message_counts >= lower
    selected = message_counts[mask]

    summary[name] = {
        "messages": int(len(selected)),
        "recipient_edges": int(selected.sum()),
        "percentage_of_messages": round(len(selected) / len(message_counts) * 100, 2),
        "percentage_of_edges": round(selected.sum() / message_counts.sum() * 100, 2)
    }

print(json.dumps(summary, indent=2))

with open(OUTPUT / "recipient_distribution_audit.json", "w") as f:
    json.dump(summary, f, indent=2)
