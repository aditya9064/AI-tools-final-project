"""Package the separate city CNN experiment; leave the original research ZIP untouched."""

import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    base = root / "results/city-learning"
    selection = json.loads((base / "selection.json").read_text())
    assert selection["verification_passed"]
    assert (base / "index.html").exists()
    destination = root / "deliverables/NeuroDrive-City-CNN.zip"
    files = {}
    for folder in ["src", "tests", "scripts", "config", "results/city-learning"]:
        for path in (root / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files[path.relative_to(root).as_posix()] = path
    # Materialize the final corpus's episode links as real files for portable extraction.
    for folder in ["data/city-learning/v4", "data/city-learning/supplement"]:
        for episode in (root / folder).iterdir():
            if episode.is_dir():
                for path in episode.iterdir():
                    if path.is_file():
                        files[path.relative_to(root).as_posix()] = path
            elif episode.is_file():
                files[episode.relative_to(root).as_posix()] = episode
    for name in [
        "README.md",
        "pyproject.toml",
        "requirements-ml-lock.txt",
        "requirements-metadrive.txt",
        "requirements.txt",
        "docs/city_learning.md",
        "docs/city_scenario.md",
        "docs/metadrive_setup.md",
    ]:
        files[name] = root / name
    with zipfile.ZipFile(
        destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4
    ) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, "NeuroDrive-City-CNN/" + name)
        archive.writestr(
            "NeuroDrive-City-CNN/CITY-CNN-HANDOFF.txt",
            (
                "Separate city extension. Simulation only; "
                "known Meridian route and traffic seed 30.\n"
                "Start with results/city-learning/index.html and docs/city_learning.md.\n"
                "Frozen checkpoint: " + selection["checkpoint"] + "\n"
                "SHA256: " + selection["sha256"] + "\n"
                "CNN selects steering and desired speed; "
                "proportional speed tracking applies throttle/brake.\n"
                "No ego expert or emergency override during evaluation. "
                "Training interventions are separate.\n"
                "Includes the final training corpus, prior model weights, "
                "all city-learning driving attempts, and source snapshots.\n"
                "Original road benchmark and its research ZIP are separate, preserved artifacts.\n"
                "The original-artifact integrity audit requires the full original checkout; "
                "its recorded result is included.\n"
                "Create the pinned ML/MetaDrive environment before running commands "
                "from this extracted directory.\n"
            ),
        )
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        member = "NeuroDrive-City-CNN/" + selection["checkpoint"]
        assert hashlib.sha256(archive.read(member)).hexdigest() == selection["sha256"]
    result = {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "source_files": len(files),
        "zip_crc_verified": True,
        "checkpoint_hash_verified": True,
    }
    (base / "bundle.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
