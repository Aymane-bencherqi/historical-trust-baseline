import re
import hashlib
import pandas as pd
from pathlib import Path

def load_dataset(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    return df

def body_hash(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

nazario = load_dataset("data/raw/Nazario.csv")
nazario5 = load_dataset("data/raw/Nazario_5.csv")
ceas = load_dataset("data/raw/CEAS_08.csv")

for df in [nazario, nazario5, ceas]:
    df["body_hash"] = df["body"].apply(body_hash)

n5_phish = nazario5[nazario5["label"] == 1]
n5_legit = nazario5[nazario5["label"] == 0]

nazario_hashes = set(nazario["body_hash"])
ceas_legit_hashes = set(
    ceas.loc[ceas["label"] == 0, "body_hash"]
)
ceas_phish_hashes = set(
    ceas.loc[ceas["label"] == 1, "body_hash"]
)

print("\nDATASET OVERLAP AUDIT")
print("=" * 55)

print(
    "Nazario_5 phishing emails matching Nazario:",
    n5_phish["body_hash"].isin(nazario_hashes).sum(),
    "/", len(n5_phish)
)

print(
    "Nazario_5 legitimate emails matching CEAS legitimate:",
    n5_legit["body_hash"].isin(ceas_legit_hashes).sum(),
    "/", len(n5_legit)
)

print(
    "Nazario_5 legitimate emails matching CEAS phishing:",
    n5_legit["body_hash"].isin(ceas_phish_hashes).sum(),
    "/", len(n5_legit)
)

print(
    "Nazario_5 phishing emails matching CEAS legitimate:",
    n5_phish["body_hash"].isin(ceas_legit_hashes).sum(),
    "/", len(n5_phish)
)

print(
    "Nazario_5 phishing emails matching CEAS phishing:",
    n5_phish["body_hash"].isin(ceas_phish_hashes).sum(),
    "/", len(n5_phish)
)

print("\nAudit completed.")
