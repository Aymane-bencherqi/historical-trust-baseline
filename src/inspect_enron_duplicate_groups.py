import pandas as pd
from pathlib import Path

df = pd.read_parquet("data/processed/enron_full.parquet")

def addresses(value):
    if isinstance(value, list):
        return sorted(set(str(x).lower().strip() for x in value if x))
    return []

def norm(value):
    return " ".join(str(value or "").lower().split())

def fingerprint(row):
    fields = [
        "|".join(addresses(row["sender"])),
        "|".join(addresses(row["to"])),
        norm(row["subject"]),
        norm(row["body"]),
        str(row["date_utc"] or "")
    ]
    import hashlib
    return hashlib.sha256("\x1f".join(fields).encode()).hexdigest()

print("Recomputing fingerprints...")
df["event_fingerprint"] = df.apply(fingerprint, axis=1)

sizes = df.groupby("event_fingerprint").size()
top_ids = sizes[sizes > 1].nlargest(5).index

for number, event_id in enumerate(top_ids, 1):
    group = df[df["event_fingerprint"] == event_id]

    print(f"\n{'='*80}")
    print(f"DUPLICATE GROUP {number}")
    print("Copies:", len(group))
    print("Distinct mailboxes:", group["mailbox"].nunique())
    print("Distinct Message-IDs:", group["message_id"].nunique())
    print("Distinct timestamps:", group["date_utc"].nunique())
    print("Distinct recipient sets:", group["to"].apply(
        lambda x: tuple(addresses(x))
    ).nunique())
    print("Subject:", group["subject"].iloc[0])
    print("Sender:", group["sender"].iloc[0])
    print("Timestamp:", group["date_utc"].iloc[0])

    print("\nArchive locations and Message-IDs:")
    print(group[["mailbox", "archive_path", "message_id"]]
          .head(12).to_string(index=False))

print("\nInspection complete. No files modified.")
