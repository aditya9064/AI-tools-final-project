"""Split missing release archives into short, independently verified uploads."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "build/github-upload"
PARTS = ROOT / "build/github-upload-parts"
CHUNK = 200 * 1024 * 1024


def main():
    PARTS.mkdir(exist_ok=True)
    original = json.loads((FOLDER / "NeuroDrive-artifacts-manifest.json").read_text())
    remote = json.loads((FOLDER / "remote-assets.json").read_text())["assets"]
    remote = {a["name"]: a for a in remote if a["state"] == "uploaded"}
    original["format"] = 2
    original["assets"] = []
    for record in original["archives"]:
        path = ROOT / record["source_path"] if "source_path" in record else FOLDER / record["name"]
        present = remote.get(record["name"], {})
        if present.get("digest") == "sha256:" + record["sha256"] or record["bytes"] <= CHUNK:
            record["pieces"] = [record["name"]]
            original["assets"].append(
                {
                    "name": record["name"],
                    "bytes": record["bytes"],
                    "sha256": record["sha256"],
                    "local_path": str(path.relative_to(ROOT)),
                }
            )
            continue
        record["pieces"] = []
        with path.open("rb") as source:
            index = 0
            while block := source.read(CHUNK):
                index += 1
                name = record["name"] + f".part{index:03d}"
                target = PARTS / name
                target.write_bytes(block)
                record["pieces"].append(name)
                original["assets"].append(
                    {
                        "name": name,
                        "bytes": len(block),
                        "sha256": hashlib.sha256(block).hexdigest(),
                        "local_path": str(target.relative_to(ROOT)),
                    }
                )
        print(f"Prepared {record['name']} as {len(record['pieces'])} pieces", flush=True)
    manifest_path = PARTS / "NeuroDrive-artifacts-manifest.json"
    manifest_path.write_text(json.dumps(original, indent=2) + "\n")
    (ROOT / "docs/github-artifacts-manifest.json").write_bytes(manifest_path.read_bytes())
    checksums = [f"{a['sha256']}  {a['name']}" for a in original["assets"]]
    checksums.append(
        f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  {manifest_path.name}"
    )
    (PARTS / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n")
    print(
        json.dumps(
            {
                "upload_assets": len(original["assets"]),
                "archives": len(original["archives"]),
                "archive_bytes": sum(a["bytes"] for a in original["archives"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
