import pandas as pd
import hashlib
import re
import json
from pathlib import Path

INPUT = Path("data/processed/enron_full.parquet")
OUTPUT = Path("reports/enron_event_dedup_audit.json")

df = pd.read_parquet(INPUT)

def normalize_text(value):
    if not isinstance(value, str):
        return ""
    value = value.lower().strip()
    value = re.sub(r"\s+", " ", value)
    return value

def normalize_addresses(value):
    if not isinstance(value, list):
        return ""
    addresses = sorted(set(
        normalize_text(x) for x in value if isinstance(x, str) and x.strip()
    ))
    return "|".join(addresses)

def fingerprint(row):
    fields = [
        normalize_addresses(row["sender"]),
        normalize_addresses(row["to"]),
        normalize_text(row["subject"]),
        normalize_text(row["body"]),
        str(row["date_utc"] or "")
    ]
    payload = "\x1f".join(fields)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

print("Building event fingerprints...")
df["event_fingerprint"] = df.apply(fingerprint, axis=1)

groups = df.groupby("event_fingerprint", dropna=False)

duplicate_groups = groups.filter(lambda x: len(x) > 1)

summary = {
    "total_messages": int(len(df)),
    "unique_event_fingerprints": int(df["event_fingerprint"].nunique()),
    "duplicate_groups": int(
        (groups.size() > 1).sum()
    ),
    "messages_in_duplicate_groups": int(len(duplicate_groups)),
    "excess_duplicate_records": int(
        len(df) - df["event_fingerprint"].nunique()
    ),
    "cross_mailbox_duplicate_groups": int(
        sum(
            group["mailbox"].nunique() > 1
            for _, group in groups if len(group) > 1
        )
    )
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(summary, indent=4), encoding="utf-8")

print("\nAUDIT RESULTS")
print(json.dumps(summary, indent=4))

print("\nTOP 10 DUPLICATE GROUPS")
top = (
    duplicate_groups.groupby("event_fingerprint")
    .agg(
        copies=("message_id", "size"),
        mailboxes=("mailbox", "nunique"),
        sender=("sender", "first"),
        subject=("subject", "first"),
        timestamp=("date_utc", "first")
    )
    .sort_values("copies", ascending=False)
    .head(10)
)

print(top.to_string())
print(f"\nReport saved to: {OUTPUT}")
