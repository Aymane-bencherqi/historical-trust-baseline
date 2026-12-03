import os
from pathlib import Path
import pandas as pd
from email.parser import BytesHeaderParser
from email import policy

ROOT = Path("data/raw/enron/maildir").resolve()
EXTENDED_ROOT = "\\\\?\\" + str(ROOT)
files = sorted(Path("data/processed/enron_header_batches_v2").glob("part_*.parquet"))
parser = BytesHeaderParser(policy=policy.default)
checked = 0

for file in files:
    df = pd.read_parquet(file, columns=["message_id", "relative_path", "cc", "bcc"])
    affected = df[df["cc"].notna() & df["bcc"].notna()]

    for _, row in affected.head(3).iterrows():
        relative = str(row["relative_path"]).replace("/", "\\")
        original = EXTENDED_ROOT + "\\" + relative

        if not os.path.isfile(original):
            original += "."

        if not os.path.isfile(original):
            print("Could not locate:", repr(original))
            continue

        raw_headers = bytearray()
        with open(original, "rb") as f:
            while True:
                line = f.readline()
                if not line or line in (b"\n", b"\r\n", b"\r"):
                    break
                raw_headers.extend(line)

        msg = parser.parsebytes(bytes(raw_headers))

        print("\nMESSAGE:", row["message_id"])
        print("EXTRACTED Cc :", repr(row["cc"]))
        print("EXTRACTED Bcc:", repr(row["bcc"]))
        print("RAW Cc       :", msg.get_all("Cc", []))
        print("RAW Bcc      :", msg.get_all("Bcc", []))

        checked += 1

    if checked >= 3:
        break

print("\nMessages inspected:", checked)
