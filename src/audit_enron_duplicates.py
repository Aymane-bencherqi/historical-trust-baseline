import pandas as pd
import hashlib
import re
import unicodedata
from collections import Counter

PATH = "data/processed/enron_full.parquet"

df = pd.read_parquet(PATH)

def as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    return [value]

def normalize(value):
    if value is None:
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    value = value.lower()
    value = re.sub(r"\s+", " ", value).strip()
    return value

def make_hash(parts):
    content = "\x1f".join(parts)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()

def recipient_string(value):
    return "|".join(sorted(normalize(x) for x in as_list(value)))

print("Preparing fingerprints...")

df["body_norm"] = df["body"].map(normalize)
df["subject_norm"] = df["subject"].map(normalize)

df["body_hash"] = df["body_norm"].map(
    lambda x: make_hash([x]) if x else None
)

df["content_hash"] = df.apply(
    lambda r: make_hash([
        recipient_string(r["sender"]),
        recipient_string(r["to"]),
        recipient_string(r["cc"]),
        recipient_string(r["bcc"]),
        r["subject_norm"],
        r["body_norm"]
    ]),
    axis=1
)

df["strict_hash"] = df.apply(
    lambda r: make_hash([
        r["content_hash"],
        normalize(r["date_raw"])
    ]),
    axis=1
)

def report_groups(column, name):
    valid = df[df[column].notna()]
    counts = valid[column].value_counts()
    repeated = counts[counts > 1]

    print(f"\n{name}")
    print("=" * 55)
    print("Unique fingerprints:", len(counts))
    print("Repeated groups:", len(repeated))
    print("Rows in repeated groups:", int(repeated.sum()))
    print("Excess duplicate rows:", int((repeated - 1).sum()))

    return repeated

body_groups = report_groups("body_hash", "BODY-ONLY DUPLICATES")
content_groups = report_groups("content_hash", "MESSAGE CONTENT DUPLICATES")
strict_groups = report_groups("strict_hash", "CONTENT + DATE DUPLICATES")

print("\nCROSS-MAILBOX DUPLICATES")
print("=" * 55)

repeated_ids = content_groups.index
repeated = df[df["content_hash"].isin(repeated_ids)]

mailbox_counts = repeated.groupby("content_hash")["mailbox"].nunique()
cross_mailbox = mailbox_counts[mailbox_counts > 1]

print("Repeated groups across multiple mailboxes:", len(cross_mailbox))

print("\nCROSS-FOLDER DUPLICATES")
print("=" * 55)

repeated["folder"] = repeated["archive_path"].str.rsplit("/", n=1).str[0]
folder_counts = repeated.groupby("content_hash")["folder"].nunique()
cross_folder = folder_counts[folder_counts > 1]

print("Repeated groups across multiple folders:", len(cross_folder))

print("\nTOP 10 REPEATED MESSAGE GROUPS")
print("=" * 55)

top_hashes = content_groups.head(10).index

for fingerprint in top_hashes:
    group = df[df["content_hash"] == fingerprint]

    print("\nOccurrences:", len(group))
    print("Distinct mailboxes:", group["mailbox"].nunique())
    print("Sender:", group.iloc[0]["sender"])
    print("Subject:", group.iloc[0]["subject"])
    print("Date:", group.iloc[0]["date_raw"])
    print("Paths:")
    for path in group["archive_path"].head(5):
        print(" ", path)

print("\nAUDIT COMPLETED")
