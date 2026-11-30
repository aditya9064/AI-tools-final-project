"""Preserve a failed rollout and derive an explicitly bounded training-only prefix."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    source = Path("data/city-learning/generalization-pixel-recovery3/train-opened72-prefix800")
    output = Path(
        "data/city-learning/generalization-pixel-recovery3-prefixes/train-opened72-early-recovery"
    )
    manifest = json.loads((source / "episode.json").read_text())
    assert manifest["status"] == "complete" and manifest["outcome"] == "crash"
    original_data_sha = hashlib.sha256((source / "frames.npz").read_bytes()).hexdigest()
    original_samples_sha = hashlib.sha256((source / "samples.jsonl").read_bytes()).hexdigest()
    assert original_data_sha == manifest["data_sha256"]
    assert original_samples_sha == manifest["samples_sha256"]
    rows = [json.loads(line) for line in (source / "samples.jsonl").read_text().splitlines()]
    keep = len(rows) - 100
    assert keep == 1061 and not any(row["next_crash"] for row in rows[:keep])
    output.mkdir(parents=True, exist_ok=False)
    with np.load(source / "frames.npz", allow_pickle=False) as archive:
        arrays = {
            key: value[:keep] if value.ndim and len(value) == len(rows) else value
            for key in archive.files
            for value in [archive[key]]
        }
        np.savez_compressed(output / "frames.npz", **arrays)
    (output / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows[:keep])
    )
    shutil.copytree(source / "source", output / "source")
    shutil.copyfile(__file__, output / "source" / Path(__file__).name)
    manifest.update(
        frames=keep,
        source_episode=str(source),
        source_data_sha256=original_data_sha,
        source_samples_sha256=original_samples_sha,
        source_original_frames=len(rows),
        source_outcome="crash",
        derived_training_prefix=True,
        CNN_qualification=False,
        expert_labels_require_safe_forecast=True,
        source_terminal_decisions_excluded_total=140,
        note=(
            "Outcome describes the original failed rollout. Archive ends 100 decisions "
            "before its collision; the standard failed-prefix loader excludes another 40. "
            "Only forecast-safe states receive expert targets; others retain ancestor CNN targets. "
            "No validation or native acceptance criterion changes."
        ),
        data_sha256=hashlib.sha256((output / "frames.npz").read_bytes()).hexdigest(),
        samples_sha256=hashlib.sha256((output / "samples.jsonl").read_bytes()).hexdigest(),
        training_interventions=sum(row["training_intervention"] for row in rows[:keep]),
    )
    manifest["source_sha256"][str(Path(__file__))] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    (output / "episode.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "retained_by_loader": keep - 40}), flush=True)


if __name__ == "__main__":
    main()
