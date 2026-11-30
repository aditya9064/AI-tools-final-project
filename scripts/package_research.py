"""Bundle source, recorded evidence and trained checkpoints without environments or Git."""

import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "deliverables"
    output.mkdir(exist_ok=True)
    archive = output / "NeuroDrive-Research-v1.zip"
    if archive.exists():
        raise FileExistsError(archive)
    files = []
    for name in [
        "src",
        "scripts",
        "tests",
        "docs",
        "config",
        "notebooks",
        "data",
        "results/model-v1",
        "results/closed-loop-v1",
        "results/collection-v1",
        "results/collection-v2",
    ]:
        folder = root / name
        if folder.exists():
            files.extend(
                p
                for p in folder.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
            )
    files.extend(p for p in root.glob("requirements*.txt"))
    files.extend([root / "README.md", root / "pyproject.toml", root / ".gitignore"])
    checksums = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(files))
    }
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(set(files)):
            bundle.write(path, "NeuroDrive/" + str(path.relative_to(root)))
        bundle.writestr("NeuroDrive/ARTIFACT-CHECKSUMS.json", json.dumps(checksums, indent=2))
    summary = {
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": len(checksums),
    }
    (output / "bundle.json").write_text(json.dumps(summary, indent=2) + "\n")
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise RuntimeError(f"Invalid archived file: {bad}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
