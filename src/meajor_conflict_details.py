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
df["word_count"] = df["body_norm"].str.split().str.len()

df["subject_norm"] = df["subject"].apply(normalize)

groups = []

for body_hash, group in df[df["body_length"] > 0].groupby("body_hash"):
    if group["label"].nunique() > 1:
        groups.append({
            "hash": body_hash[:12],
            "records": len(group),
            "body_length": group["body_length"].iloc[0],
            "word_count": group["word_count"].iloc[0],
            "unique_subjects": group["subject_norm"].nunique(),
            "unique_sender_domains": group["sender_domain"].nunique(),
            "sources": group["source"].nunique(),
            "labels": group["label"].nunique(),
            "source_label_counts": str(
                group.groupby(["source", "label"]).size().to_dict()
            )
        })

result = pd.DataFrame(groups)

print("\nCONFLICTING GROUP DETAILS")
print("=" * 75)

if result.empty:
    print("No conflicting nonempty groups found.")
else:
    print(result.to_string(index=False))

print("\nTotal conflicting groups:", len(result))
print("Total records in conflicting groups:",
      result["records"].sum() if not result.empty else 0)

print("\nNo email contents or individual addresses displayed.")
