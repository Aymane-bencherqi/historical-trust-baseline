import sys
from pathlib import Path

import pandas as pd

def audit(path):
    path = Path(path)
    print(f"\nDATASET AUDIT: {path.name}")
    print("=" * 55)

    df = pd.read_csv(path, low_memory=False)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print(f"\nExact duplicate rows: {df.duplicated().sum():,}")

    for column in ["label", "Label", "class", "Class"]:
        if column in df.columns:
            print(f"\nLabel distribution ({column}):")
            print(df[column].value_counts(dropna=False).to_string())
            break

    for column in ["subject", "body", "text"]:
        if column in df.columns:
            lengths = df[column].fillna("").astype(str).str.len()
            print(f"\n{column} length statistics:")
            print(lengths.describe().round(1).to_string())

    print("\nAudit completed. No email contents displayed.")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/audit_dataset.py path_to_csv")
        sys.exit(1)

    audit(sys.argv[1])
