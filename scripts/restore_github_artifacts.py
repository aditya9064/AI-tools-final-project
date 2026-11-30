"""Verify, join and restore the NeuroDrive GitHub release artifacts."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--destination", default=Path.cwd(), type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.assets / "NeuroDrive-artifacts-manifest.json").read_text())
    for asset in manifest["assets"]:
        path = args.assets / asset["name"]
        if path.stat().st_size != asset["bytes"] or digest(path) != asset["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {asset['name']}")
        print(f"Verified {path.name}", flush=True)
    if args.verify_only:
        return
    for record in manifest["archives"]:
        path = args.assets / record["name"]
        pieces = record.get("pieces", [record["name"]])
        if pieces != [record["name"]]:
            temporary = path.with_suffix(path.suffix + ".assembling")
            with temporary.open("wb") as target:
                for piece in pieces:
                    with (args.assets / piece).open("rb") as source:
                        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
            if temporary.stat().st_size != record["bytes"] or digest(temporary) != record["sha256"]:
                raise ValueError(f"Reassembled archive checksum mismatch: {record['name']}")
            temporary.replace(path)
        if path.name.endswith(".tar.gz"):
            with tarfile.open(path) as archive:
                archive.extractall(args.destination, filter="data")
            print(f"Restored {path.name}", flush=True)


if __name__ == "__main__":
    main()
