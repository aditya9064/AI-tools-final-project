"""Prepare constant-command future labels without changing the recorded observations."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    inputs = Path("data/city-learning/generalization-context1-label-source")
    output = Path("data/city-learning/generalization-context1-labels")
    inputs.mkdir(exist_ok=False)
    protocol = json.loads((base / "camera-pixel2/protocol.json").read_text())
    selected = []
    for index, entry in enumerate(protocol["episodes"]):
        if "replay-" in Path(entry["episode"]).name:
            continue
        source = Path(entry["episode"]).resolve()
        if entry["manifest"].get("derived_training_prefix"):
            # Hindsight labels can use the complete original record. Its failure
            # remains a failure; the loader excludes its final four seconds.
            source = Path(entry["manifest"]["source_episode"]).resolve()
        alias = inputs / (entry["split"] + f"-correction-{index:03d}-" + source.name)
        alias.symlink_to(source, target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "split": entry["split"]})
    assert len(selected) == 12
    (base / "context1-label-source-selection.json").write_text(
        json.dumps(selected, indent=2) + "\n"
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/label_city_future_traffic.py",
            "--source",
            str(inputs),
            "--output",
            str(output),
            "--plan",
            "config/city_generalization_navigation_v3_context1.json",
        ],
        check=True,
    )
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for episode in sorted(output.iterdir()):
        if not (episode / "episode.json").exists():
            continue
        path = episode / "episode.json"
        manifest = json.loads(path.read_text())
        manifest["expert_labels_require_safe_recorded_future"] = episode.name.startswith("train")
        manifest["CNN_qualification"] = False
        manifest["source_sha256"][str(Path(__file__))] = source_hash
        shutil.copyfile(__file__, episode / "source" / Path(__file__).name)
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    with (base / "context1-labels-ready.json").open("x") as stream:
        json.dump(
            {
                "episodes": len(selected),
                "output": str(output),
                "constant_commands": True,
                "recorded_observations_unchanged": True,
                "source_outcomes_retained": True,
                "futures_are_training_labels_only": True,
            },
            stream,
            indent=2,
        )


if __name__ == "__main__":
    main()
