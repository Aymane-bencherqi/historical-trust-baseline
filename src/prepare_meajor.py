import hashlib
import re
import unicodedata
import pandas as pd
from pathlib import Path

RAW = Path("data/raw/meajor.parquet.gzip")
OUTPUT = Path("data/processed/meajor_cleaned.parquet")

def normalize(text):
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()

def body_hash(text):
    return hashlib.sha256(
        normalize(text).encode("utf-8")
    ).hexdigest()

print("Loading original dataset...")
df = pd.read_parquet(RAW)

original_count = len(df)

# Stable row identifier for auditability
df.insert(0, "original_row_id", range(len(df)))

# Identify conflicting body groups
df["body_hash"] = df["body"].apply(body_hash)

conflicting_hashes = (
    df.groupby("body_hash")["label"]
    .nunique()
)

conflicting_hashes = set(
    conflicting_hashes[conflicting_hashes > 1].index
)

conflict_mask = df["body_hash"].isin(conflicting_hashes)

# Identify records without valid classification labels
label_mask = pd.to_numeric(
    df["label"], errors="coerce"
).notna()

# Report before filtering
print("\nCLEANING REPORT")
print("=" * 55)
print("Original records:", original_count)
print("Conflicting body groups:", len(conflicting_hashes))
print("Records in conflicting groups:", conflict_mask.sum())
print("Records with missing labels:", (~label_mask).sum())

# Remove conflicting groups and unlabeled records
cleaned = df.loc[
    (~conflict_mask) & label_mask
].copy()

cleaned["label"] = cleaned["label"].astype(int)

print("\nAFTER CLEANING")
print("Remaining records:", len(cleaned))
print("Removed records:", original_count - len(cleaned))

# Verify no body hash has conflicting labels
remaining_conflicts = (
    cleaned.groupby("body_hash")["label"].nunique()
)

print(
    "Remaining conflicting body groups:",
    (remaining_conflicts > 1).sum()
)

# Save processed dataset without modifying raw data
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
cleaned.to_parquet(OUTPUT, index=False)

print("\nSaved to:", OUTPUT)
print("Cleaning completed.")
