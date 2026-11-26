import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PATH = "data/processed/meajor_cleaned.parquet"

df = pd.read_parquet(PATH)

X = df
y = df["label"].astype(int)
groups = df["body_hash"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()

print("\nBASELINE SPLIT AUDIT")
print("=" * 60)

print("\n1. PARTITION SIZES")
print("Training:", len(train))
print("Testing:", len(test))

print("\n2. CLASS DISTRIBUTION")

for name, part in [("TRAIN", train), ("TEST", test)]:
    print(f"\n{name}")
    print(part["label"].value_counts().sort_index().to_string())
    print("Class proportions:")
    print(part["label"].value_counts(normalize=True).sort_index().round(4))

print("\n3. SOURCE DISTRIBUTION")

for name, part in [("TRAIN", train), ("TEST", test)]:
    print(f"\n{name}")
    print(
        pd.crosstab(
            part["source"],
            part["label"],
            normalize="index"
        ).round(4).to_string()
    )

print("\n4. GROUP LEAKAGE CHECK")

train_groups = set(train["body_hash"])
test_groups = set(test["body_hash"])

overlap = train_groups.intersection(test_groups)

print("Shared body hashes:", len(overlap))

assert len(overlap) == 0, "DATA LEAKAGE DETECTED!"

print("\n5. SOURCE COVERAGE")
print("Training sources:", sorted(train["source"].dropna().unique()))
print("Testing sources:", sorted(test["source"].dropna().unique()))

print("\nSplit completed successfully.")
