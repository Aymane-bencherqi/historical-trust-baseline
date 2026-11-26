import hashlib
import re
import unicodedata
import pandas as pd

df = pd.read_parquet("data/raw/meajor.parquet.gzip")

def normalize(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value))
    value = value.lower()
    return re.sub(r"\s+", " ", value).strip()

df["body_norm"] = df["body"].apply(normalize)
df["body_hash"] = df["body_norm"].apply(
    lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest()
)
df["body_length"] = df["body_norm"].str.len()

print("\nCONFLICTING BODY INVESTIGATION")
print("=" * 65)

# Ignore empty bodies when looking for meaningful conflicts
nonempty = df[df["body_length"] > 0].copy()

conflicts = (
    nonempty.groupby("body_hash")
    .filter(lambda group: group["label"].nunique() > 1)
)

print("\n1. CONFLICTING NONEMPTY BODY GROUPS")

if conflicts.empty:
    print("No nonempty conflicting bodies found.")
else:
    summary = (
        conflicts.groupby("body_hash")
        .agg(
            records=("label", "size"),
            labels=("label", "nunique"),
            sources=("source", "nunique"),
            min_length=("body_length", "min"),
            max_length=("body_length", "max")
        )
        .reset_index(drop=True)
    )

    print(summary.to_string(index=False))

    print("\nLabel and source combinations:")
    print(
        conflicts.groupby(
            ["source", "label"], dropna=False
        ).size().to_string()
    )

print("\n2. EMPTY OR NEAR-EMPTY BODIES")
print("Empty normalized bodies:", (df["body_length"] == 0).sum())
print("Bodies shorter than 20 characters:",
      (df["body_length"] < 20).sum())

print("\n3. REPEATED BODY LENGTHS")

repeated = (
    nonempty.groupby("body_hash")
    .filter(lambda group: len(group) > 1)
)

print("Repeated nonempty body rows:", len(repeated))

print("\n4. CROSS-SOURCE DUPLICATE DETAILS")

cross_source = (
    nonempty.groupby("body_hash")
    .filter(lambda group: group["source"].nunique() > 1)
)

print("Cross-source repeated body rows:", len(cross_source))

if not cross_source.empty:
    print(
        cross_source.groupby(
            ["source", "label"], dropna=False
        ).size().to_string()
    )

print("\nInvestigation completed.")
