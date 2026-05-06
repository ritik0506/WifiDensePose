#!/usr/bin/env python3
"""Remove all .md files except README.md"""

import os
from pathlib import Path

# List of markdown files to remove
files_to_remove = [
    "START_HERE.md",
    "QUICKSTART_WINDOWS.md",
    "COMPLETE_SUMMARY.md",
    "FINAL_SUMMARY.md",
    "PROJECT_STATUS.md",
    "INDEX.md",
    "DELIVERY_CHECKLIST.md"
]

base_path = Path("d:/Project/WifiDensePose")

for filename in files_to_remove:
    filepath = base_path / filename
    if filepath.exists():
        filepath.unlink()
        print(f"✓ Deleted: {filename}")
    else:
        print(f"- Already gone: {filename}")

print("\n✅ Cleanup complete. Only README.md remains.")
