import os
import time
from pathlib import Path
from email.parser import BytesHeaderParser
from email import policy

import pandas as pd

ROOT = Path("data/raw/enron/maildir").resolve()
EXTENDED_ROOT = "\\\\?\\" + str(ROOT)
OUT = Path("data/processed/enron_header_batches_v2")
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "Message-ID", "Date", "From", "To", "Cc", "Bcc",
    "Reply-To", "In-Reply-To", "References", "Received",
    "X-From", "X-To", "X-cc", "X-bcc",
    "X-Folder", "X-Origin", "X-FileName"
]

parser = BytesHeaderParser(policy=policy.default)
rows = []
scanned = parsed = errors = batch_number = 0
start = time.time()

def save_batch():
    global rows, batch_number
    if not rows:
        return
    output = OUT / f"part_{batch_number:05d}.parquet"
    pd.DataFrame(rows).to_parquet(output, index=False)
    print(f"Saved {len(rows):,} records -> {output.name}", flush=True)
    rows = []
    batch_number += 1

for folder, dirs, files in os.walk(ROOT):
    dirs.sort()
    files.sort()

    # Build the extended folder path separately.
    relative_folder = os.path.relpath(folder, str(ROOT))
    extended_folder = (
        EXTENDED_ROOT if relative_folder == "."
        else os.path.join(EXTENDED_ROOT, relative_folder)
    )

    for filename in files:
        scanned += 1
        try:
            # Do not normalize the filename: it may end in a period.
            path = os.path.join(extended_folder, filename)

            header_bytes = bytearray()
            with open(path, "rb") as f:
                while True:
                    line = f.readline()
                    if not line or line in (b"\n", b"\r\n", b"\r"):
                        break
                    header_bytes.extend(line)
                    if len(header_bytes) > 1_000_000:
                        raise ValueError("Header exceeded 1 MB")

            msg = parser.parsebytes(bytes(header_bytes))
            row = {"relative_path": os.path.relpath(
                os.path.join(folder, filename), str(ROOT)
            )}

            for field in FIELDS:
                values = msg.get_all(field, [])
                row[field.lower().replace("-", "_")] = (
                    "\n---\n".join(str(v) for v in values) if values else None
                )

            rows.append(row)
            parsed += 1

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"ERROR {filename!r}: {type(e).__name__}: {e}", flush=True)

        if len(rows) >= 10000:
            save_batch()

        if scanned % 5000 == 0:
            elapsed = (time.time() - start) / 60
            print(
                f"Scanned {scanned:,} | Parsed {parsed:,} | "
                f"Errors {errors:,} | {elapsed:.1f} min",
                flush=True
            )

save_batch()

print("\nEXTRACTION COMPLETE")
print(f"Scanned: {scanned:,}")
print(f"Parsed: {parsed:,}")
print(f"Errors: {errors:,}")
print(f"Output folder: {OUT}")
