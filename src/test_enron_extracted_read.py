from pathlib import Path
import os

p = Path("data/raw/enron/maildir/blair-l/deleted_items/35.")
resolved = str(p.resolve())
extended = "\\\\?\\" + resolved

print("Normal path exists:", p.exists())
print("Extended path exists:", os.path.exists(extended))

try:
    with open(extended, "rb") as f:
        print("\nFILE CONTENT:")
        print(f.read(500).decode("latin-1", errors="replace"))
except Exception as e:
    print("READ ERROR:", repr(e))
