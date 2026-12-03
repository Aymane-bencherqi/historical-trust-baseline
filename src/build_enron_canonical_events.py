import pandas as pd
import hashlib
import re
import json
from pathlib import Path

SOURCE = Path("data/processed/enron_full.parquet")
OUT = Path("data/processed/enron_canonical_events")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(SOURCE)

def normalize_text(value):
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value.lower().strip())

def normalize_addresses(value):
    if not isinstance(value, list):
        return []
    return sorted(set(
        str(x).lower().strip()
        for x in value
        if isinstance(x, str) and x.strip()
    ))

def fingerprint(row):
    fields = [
        "|".join(normalize_addresses(row["sender"])),
        "|".join(normalize_addresses(row["to"])),
        normalize_text(row["subject"]),
        normalize_text(row["body"]),
        str(row["date_utc"] or "")
    ]
    return hashlib.sha256("\x1f".join(fields).encode()).hexdigest()

print("Generating event fingerprints...")
df["event_fingerprint"] = df.apply(fingerprint, axis=1)

print("Grouping archive copies...")
records = []

for fingerprint_value, group in df.groupby("event_fingerprint", sort=False):
    canonical = group.iloc[0]

    records.append({
        "event_id": fingerprint_value,
        "message_id": canonical["message_id"],
        "timestamp": canonical["date_utc"],
        "sender": canonical["sender"],
        "to": canonical["to"],
        "subject": canonical["subject"],
        "body": canonical["body"],
        "archive_copy_count": len(group),
        "source_mailboxes": sorted(group["mailbox"].dropna().unique().tolist()),
        "archive_paths": group["archive_path"].dropna().tolist(),
        "message_ids": group["message_id"].dropna().tolist()
    })

events = pd.DataFrame(records)

output_file = OUT / "enron_canonical_events.parquet"
events.to_parquet(output_file, index=False)

summary = {
    "original_records": len(df),
    "canonical_events": len(events),
    "collapsed_archive_copies": len(df) - len(events),
    "events_with_multiple_copies": int(
        (events["archive_copy_count"] > 1).sum()
    ),
    "events_with_multiple_mailboxes": int(
        events["source_mailboxes"].apply(len).gt(1).sum()
    ),
    "output": str(output_file)
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\nCANONICAL CORPUS SUMMARY")
print(json.dumps(summary, indent=4))
print("\nNo original data was modified.")
