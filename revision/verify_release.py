"""Check release file sizes and SHA256 values using only Python's standard library."""
from pathlib import Path
from hashlib import sha256
import csv
import json

HERE = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader((HERE / "release_manifest.csv").open(encoding="utf-8", newline="")))
    failures = []
    for row in rows:
        target = (HERE / row["path"]).resolve()
        if not target.is_relative_to(HERE):
            raise ValueError("Manifest path escapes the revision directory")
        if not target.is_file():
            failures.append({"path": row["path"], "reason": "missing"})
            continue
        data = target.read_bytes()
        if len(data) != int(row["bytes"]) or sha256(data).hexdigest() != row["sha256"]:
            failures.append({"path": row["path"], "reason": "size_or_sha256"})
    result = {"checked_files": len(rows), "failures": failures,
              "scope": "Integrity of released bytes, not scientific validity or independent biological validation."}
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
