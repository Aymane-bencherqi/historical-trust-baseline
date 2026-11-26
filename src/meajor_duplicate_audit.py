import hashlib
import re
import pandas as pd
import unicodedata

PATH = "data/raw/meajor.parquet.gzip"

df = pd.read_parquet(PATH)

def normalize(text):
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def make_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

df["body_norm"] = df["body"].apply(normalize)
df["subject_norm"] = df["subject"].apply(normalize)

df["body_hash"] = df["body_norm"].apply(make_hash)

df["message_hash"] = (
    df["subject_norm"] + " " + df["body_norm"]
).apply(make_hash)

print("\nMEAJOR DUPLICATE INVESTIGATION")
print("=" * 65)

def report_duplicates(column, name):
    groups = df.groupby(column, dropna=False)

    repeated = groups.filter(lambda x: len(x) > 1)
    duplicate_groups = (
        groups.size().loc[lambda x: x > 1]
    )

    print(f"\n{name}")
    print("Unique groups:", groups.ngroups)
    print("Repeated groups:", len(duplicate_groups))
    print("Rows belonging to repeated groups:", len(repeated))
    print("Excess duplicate rows:", len(repeated) - len(duplicate_groups))

    return repeated

body_duplicates = report_duplicates(
    "body_hash", "BODY-ONLY DUPLICATES"
)

message_duplicates = report_duplicates(
    "message_hash", "SUBJECT + BODY DUPLICATES"
)

print("\nLABEL CONFLICT INVESTIGATION")

label_counts = (
    df.groupby("body_hash")["label"]
    .nunique()
)

conflicting_hashes = label_counts[label_counts > 1]

print("Body hashes with conflicting labels:", len(conflicting_hashes))

print("\nSOURCE OVERLAP INVESTIGATION")

source_counts = (
    df.groupby("body_hash")["source"]
    .nunique()
)

cross_source = source_counts[source_counts > 1]

print("Body hashes appearing in multiple sources:", len(cross_source))

print("\nCROSS-SOURCE LABEL CONFLICTS")

if len(cross_source):
    cross_source_rows = df[
        df["body_hash"].isin(cross_source.index)
    ]

    conflicts = (
        cross_source_rows.groupby("body_hash")["label"]
        .nunique()
    )

    print("Cross-source hashes with conflicting labels:",
          (conflicts > 1).sum())
else:
    print("No cross-source duplicate bodies detected.")

print("\nAUDIT COMPLETED")
print("Email contents and individual addresses were not displayed.")
