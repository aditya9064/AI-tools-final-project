"""Package audited results, the released CNN and fresh-run videos for offline review."""

import hashlib
import json
import posixpath
import zipfile
from html.parser import HTMLParser
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parents[1]
    base = root / "results/city-learning/generalization-v1"
    acceptance = read(base / "acceptance.json")
    summary = read(base / "summary.json")
    assert summary["acceptance"] == acceptance
    assert summary["heldout"]["sha256"] == acceptance["sha256"]
    assert summary["heldout"]["passed"]
    assert summary["source_and_dataset_hashes_verified"]
    assert summary["selected_controls_equal_applied_controls"]
    assert not summary["protected_files_changed"]
    checkpoint = root / acceptance["checkpoint"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == acceptance["sha256"]
    entries = {}

    def include(path):
        path = Path(path)
        assert path.is_file(), path
        entries[path.relative_to(root).as_posix()] = path.read_bytes()

    for name in ("index.html", "model-inputs.svg", "summary.json", "acceptance.json"):
        include(base / name)
    include(root / "docs/city_generalization.md")
    for path in base.glob("*/report.json"):
        include(path)
    for path in base.glob("*/interruption.json"):
        include(path)
    for pattern in ("*-summary.json", "*-frozen.json", "*.summary.json"):
        for path in base.glob(pattern):
            include(path)
    for name in ("raw-reset63-audit/audit.json", "valid-reset63-audit/audit.json"):
        include(base / name)
    if acceptance.get("repeat_audit"):
        include(root / acceptance["repeat_audit"])
    for path in checkpoint.parent.rglob("*"):
        if path.is_file():
            include(path)
    protocol = read(checkpoint.parent / "protocol.json")
    camera = (root / protocol["camera_checkpoint"]).parent
    for name in ("protocol.json", "training.json", "history.json"):
        if (camera / name).exists():
            include(camera / name)
    for path in (camera / "source").glob("*.py"):
        include(path)
    selected = set(summary["selected_control_audit"]["runs"])
    for run in selected:
        include(base / run / "trajectory.jsonl")
    for item in summary["heldout"]["cases"]:
        folder = base / item["run"]
        include(folder / "run.mp4")
        include(
            folder / ("view-0100.png" if (folder / "view-0100.png").exists() else "view-0000.png")
        )
        include(folder / "final.png")
    entries["OPEN_REPORT.html"] = (
        b'<!doctype html><meta charset="utf-8"><title>NeuroDrive city evidence</title>'
        b'<meta http-equiv="refresh" '
        b'content="0;url=results/city-learning/generalization-v1/index.html">'
        b'<p><a href="results/city-learning/generalization-v1/index.html">'
        b'Open the audited city evidence report</a></p>'
    )
    entries["README.txt"] = (
        "NEURODRIVE - CITY GENERALIZATION REVIEW\n\n"
        "Extract this ZIP, then open OPEN_REPORT.html. The report and three actual fresh-run "
        "videos work offline. All measured driving-attempt reports are included, "
        "including failures.\n\n"
        "This is a review bundle: the released combined CNN, its archived source, protocols, "
        "selected action traces, and three fresh-test videos. Full training image archives, "
        "ancestor checkpoints, the Python environment, and earlier experiment videos remain "
        "in the original project checkout. Re-running training or the full audit "
        "requires that checkout.\n\n"
        "Driving was tested on the existing Mac environment with pinned MetaDrive. "
        "Use the reproduction command in the report from the project checkout. "
        "The model is navigation-aided and simulation-only; "
        "results cover finite recorded trials.\n\n"
        "Released checkpoint SHA-256: " + acceptance["sha256"] + "\n"
    ).encode()
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.targets = []

        def handle_starttag(self, tag, attrs):
            self.targets.extend(value for key, value in attrs if key in {"href", "src", "poster"})

    links = Links()
    links.feed(entries["results/city-learning/generalization-v1/index.html"].decode())
    for target in links.targets:
        if target and not target.startswith(("http:", "https:", "#")):
            resolved = posixpath.normpath("results/city-learning/generalization-v1/" + target)
            assert resolved in entries, "Missing offline report asset: " + target
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(entries.items())}
    entries["MANIFEST.sha256.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output = base / "NeuroDrive-City-Generalization-Review.zip"
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr("NeuroDrive-City-Review/" + name, data)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert (
                hashlib.sha256(archive.read("NeuroDrive-City-Review/" + name)).hexdigest()
                == expected
            )
    result = {
        "zip": str(output.relative_to(root)),
        "bytes": output.stat().st_size,
        "files": len(entries),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "checkpoint_sha256": acceptance["sha256"],
        "scope": "Offline review bundle; full training data and environment remain in checkout",
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
