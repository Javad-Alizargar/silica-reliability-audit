"""Verify immutable baseline inputs without Git or machine-specific paths."""
from pathlib import Path
from hashlib import sha256
import argparse
import json

HERE = Path(__file__).resolve().parent


def manifest():
    return json.loads((HERE / "baseline_manifest.json").read_text(encoding="utf-8"))


def checked_bytes(root, relative_path):
    root = Path(root).resolve()
    relative_path = Path(relative_path).as_posix()
    records = {item["path"]: item for item in manifest()["files"]}
    if relative_path not in records:
        raise ValueError(f"Input is not in the pinned baseline manifest: {relative_path}")
    target = (root / relative_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Input path escapes the repository root")
    data = target.read_bytes()
    expected = records[relative_path]
    if len(data) != expected["bytes"] or sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Baseline input differs from the pinned release: {relative_path}")
    return data


def verify_baseline(root=None):
    root = Path(root) if root is not None else HERE.parent
    info = manifest()
    for record in info["files"]:
        checked_bytes(root, record["path"])
    return {"baseline_commit": info["commit"], "verified_files": len(info["files"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    args = parser.parse_args()
    print(json.dumps(verify_baseline(args.root), indent=2))
