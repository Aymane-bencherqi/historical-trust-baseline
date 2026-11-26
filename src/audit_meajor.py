import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

PATH = Path("data/raw/meajor.parquet.gzip")

print("\n" + "=" * 65)
print("MEAJOR DATASET AUDIT")
print("=" * 65)

# Inspect Parquet metadata before loading
parquet_file = pq.ParquetFile(PATH)

print("\nPARQUET METADATA")
print("Rows:", f"{parquet_file.metadata.num_rows:,}")
print("Columns:", parquet_file.metadata.num_columns)
print("Row groups:", parquet_file.metadata.num_row_groups)

print("\nSCHEMA")
print(parquet_file.schema)

# Load dataset
df = pd.read_parquet(PATH)

print("\nDATASET OVERVIEW")
print("Rows:", f"{len(df):,}")
print("Columns:", len(df.columns))
print("\nColumn names:")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes.to_string())

print("\nMISSING VALUES")
print(df.isna().sum().to_string())

print("\nEXACT DUPLICATE ROWS")
print(f"{df.duplicated().sum():,}")

# Inspect likely categorical columns without printing email contents
keywords = ["label", "class", "source", "dataset", "category", "type"]

print("\nCANDIDATE LABEL AND SOURCE DISTRIBUTIONS")

for col in df.columns:
    if any(word in str(col).lower() for word in keywords):
        print(f"\nColumn: {col}")
        print("Unique values:", df[col].nunique(dropna=False))
        print(df[col].value_counts(dropna=False).head(30).to_string())

# Inspect text lengths without exposing content
print("\nTEXT LENGTH STATISTICS")

for col in df.columns:
    if any(word in str(col).lower() for word in
           ["body", "text", "content", "subject", "message"]):
        if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
            lengths = df[col].fillna("").astype(str).str.len()
            print(f"\nColumn: {col}")
            print(lengths.describe().round(1).to_string())

print("\nAUDIT COMPLETED")
print("No email contents or individual email addresses were displayed.")
