import os
from pathlib import Path
import pandas as pd

ROOT = Path("data/raw/enron/maildir").resolve()
EXTENDED_ROOT = "\\\\?\\" + str(ROOT)

files = sorted(Path("data/processed/enron_header_batches_v2").glob("part_*.parquet"))

for file in files:
    df = pd.read_parquet(file, columns=["message_id", "relative_path", "cc", "bcc"])
    affected = df[df["cc"].notna() & df["bcc"].notna()]

    if affected.empty:
        continue

    row = affected.iloc[0]
    relative = str(row["relative_path"])
    parent_rel, filename = os.path.split(relative)

    parent = EXTENDED_ROOT + "\\" + parent_rel.replace("/", "\\")
    candidate = parent + "\\" + filename

    print("Message-ID:", row["message_id"])
    print("Stored relative path:", repr(relative))
    print("Stored filename:", repr(filename))
    print("Candidate exists:", os.path.exists(candidate))
    print("Parent exists:", os.path.isdir(parent))

    if os.path.isdir(parent):
        print("\nActual directory entries:")
        for entry in os.scandir(parent):
            if entry.name.startswith(filename):
                print(" ", repr(entry.name))

    break
