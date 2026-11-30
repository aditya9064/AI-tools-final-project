"""Package all local data and results into portable GitHub release assets.

Git tracks source and presentation deliverables. Release assets retain every
recorded data/result file, including rejected models and attempted outcomes.
Only Python bytecode and operating-system metadata are omitted.
"""

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 1500 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.hash.update(block)
        return block


def entries(folder):
    found = []
    for parent, dirs, files in os.walk(ROOT / folder, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".ipynb_checkpoints"})
        directory = Path(parent)
        found.append(directory)
        for name in dirs:
            path = directory / name
            if path.is_symlink():
                found.append(path)
        for name in sorted(files):
            if name == ".DS_Store" or name.endswith((".pyc", ".pyo")):
                continue
            found.append(directory / name)
    return sorted(set(found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": 1,
        "release_tag": "neurodrive-week14-2026-11-30",
        "excluded": ["Python bytecode", "OS metadata", "virtual environments", "build caches"],
        "archives": [],
        "files": [],
        "symlinks": [],
    }
    for folder in ("data", "results"):
        groups, group, count = [], [], 0
        for path in entries(folder):
            size = path.lstat().st_size if path.is_file() and not path.is_symlink() else 0
            if group and count + size > LIMIT:
                groups.append(group)
                group, count = [], 0
            group.append(path)
            count += size
        if group:
            groups.append(group)
        for index, group in enumerate(groups, 1):
            destination = args.output / f"NeuroDrive-{folder}-{index:02d}.tar.gz"
            if destination.exists():
                raise FileExistsError(destination)
            files_before = len(manifest["files"])
            with tarfile.open(destination, "w:gz", compresslevel=1, dereference=False) as archive:
                for path in group:
                    relative = str(path.relative_to(ROOT))
                    info = archive.gettarinfo(str(path), arcname=relative)
                    if info.issym():
                        target = Path(os.readlink(path))
                        resolved = (
                            (path.parent / target).resolve()
                            if not target.is_absolute()
                            else target.resolve()
                        )
                        if not resolved.is_relative_to(ROOT):
                            raise ValueError(f"Link target outside project: {relative}")
                        # Preserve link semantics while making local absolute paths portable.
                        info.linkname = os.path.relpath(resolved, path.parent)
                        manifest["symlinks"].append({"path": relative, "target": info.linkname})
                        archive.addfile(info)
                    elif info.isfile():
                        before = path.stat()
                        with path.open("rb") as source:
                            reader = HashReader(source)
                            archive.addfile(info, reader)
                        after = path.stat()
                        if (before.st_size, before.st_mtime_ns) != (
                            after.st_size,
                            after.st_mtime_ns,
                        ):
                            raise RuntimeError(f"File changed while archiving: {relative}")
                        manifest["files"].append(
                            {
                                "path": relative,
                                "bytes": info.size,
                                "sha256": reader.hash.hexdigest(),
                                "archive": destination.name,
                            }
                        )
                    else:
                        archive.addfile(info)
            record = {
                "name": destination.name,
                "bytes": destination.stat().st_size,
                "sha256": digest(destination),
                "files": len(manifest["files"]) - files_before,
            }
            manifest["archives"].append(record)
            print(json.dumps(record), flush=True)
    for path in sorted((ROOT / "deliverables").glob("*.zip")):
        manifest["archives"].append(
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "source_path": str(path.relative_to(ROOT)),
            }
        )
    path = args.output / "NeuroDrive-artifacts-manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    checksums = [f"{record['sha256']}  {record['name']}" for record in manifest["archives"]]
    checksums.append(f"{digest(path)}  {path.name}")
    (args.output / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n")
    print(
        json.dumps(
            {
                "complete": True,
                "files": len(manifest["files"]),
                "links": len(manifest["symlinks"]),
                "assets": len(manifest["archives"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
