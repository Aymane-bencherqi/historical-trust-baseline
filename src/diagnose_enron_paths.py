import os
from pathlib import Path

root = Path("data/raw/enron/maildir")

print("Root exists:", root.exists())
print("Root is directory:", root.is_dir())

try:
    entries = list(os.scandir(root))
    print("Top-level entries:", len(entries))

    for entry in entries[:10]:
        print(
            "Name:", repr(entry.name),
            "| Directory:", entry.is_dir(follow_symlinks=False)
        )

except Exception as e:
    print("SCANDIR ERROR:", repr(e))

print("\nRecursive discovery test:")

count = 0

for current, dirs, files in os.walk(root):
    if files:
        print("Directory:", current)
        print("Files found:", len(files))
        print("First filenames:", [repr(x) for x in files[:5]])
        count += len(files)
        break

print("Files found in first populated directory:", count)
