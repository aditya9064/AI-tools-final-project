"""Route-grouped, checksum-verified data with shared training/inference preprocessing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from neurodrive.data.validation import validate_episode

PREPROCESSING = {
    "crop_top": 30,
    "width": 96,
    "height": 48,
    "channels": "RGB",
    "normalization": "uint8 / 255 - 0.5",
    "speed_divisor": 30.0,
}


def preprocess(image: Image.Image | np.ndarray) -> np.ndarray:
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    if image.mode != "RGB" or image.size != (160, 90):
        raise ValueError("Expected a 160x90 RGB camera observation.")
    image = image.crop((0, 30, 160, 90)).resize((96, 48), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0 - 0.5


def auxiliary(speed: float, command: str) -> np.ndarray:
    if command not in {"forward", "left", "right"} or not np.isfinite(speed) or speed < 0:
        raise ValueError("Invalid speed or navigation command.")
    return np.array(
        [speed / 30, command == "forward", command == "left", command == "right"], dtype=np.float32
    )


def forest_features(images: np.ndarray, aux: np.ndarray) -> np.ndarray:
    # Spatial RGB cell means and horizontal/vertical gradients; no learned encoder.
    cells = images.reshape(-1, 3, 8, 6, 16, 6).mean(axis=(3, 5))
    gray = cells.mean(axis=1)
    return np.concatenate(
        [
            cells.reshape(len(images), -1),
            np.diff(gray, axis=1).reshape(len(images), -1),
            np.diff(gray, axis=2).reshape(len(images), -1),
            aux,
        ],
        axis=1,
    )


def freeze_dataset(root: Path, destination: Path, seed: int = 1729) -> dict:
    """Prefer full recordings per route, then freeze groups before any model fitting."""
    if destination.exists():
        raise FileExistsError(destination)
    groups = defaultdict(list)
    rejected = []
    for episode in sorted(root.iterdir()):
        if not episode.is_dir() or not (episode / "episode.json").exists():
            continue
        try:
            quality = validate_episode(episode)
            if quality["failed_expert_episode"]:
                rejected.append({"episode": episode.name, "reason": quality["outcome"]})
                continue
            groups[quality["route_id"]].append((episode, quality))
        except (ValueError, OSError, KeyError) as exc:
            rejected.append({"episode": episode.name, "reason": str(exc)})
    route_ids = sorted(groups)
    if len(route_ids) < 8:
        raise ValueError("Need at least eight validated route identities before freezing a split.")
    random.Random(seed).shuffle(route_ids)
    held_count = max(2, math.ceil(len(route_ids) / 5))
    assignments = {
        route: "test" if i < held_count else "validation" if i < 2 * held_count else "train"
        for i, route in enumerate(route_ids)
    }
    episodes = []
    omitted = []
    records = []
    for route in route_ids:
        candidates = sorted(
            groups[route],
            key=lambda item: (item[1]["outcome"] == "arrived", item[1]["frames"]),
            reverse=True,
        )
        episode, quality = candidates[0]
        omitted.extend(p.name for p, _ in candidates[1:])
        episodes.append(
            {
                "episode": episode.name,
                "route_id": route,
                "split": assignments[route],
                "quality": quality,
                "manifest_sha256": hashlib.sha256(
                    (episode / "episode.json").read_bytes()
                ).hexdigest(),
                "samples_sha256": hashlib.sha256(
                    (episode / "samples.jsonl").read_bytes()
                ).hexdigest(),
            }
        )
        for index, line in enumerate((episode / "samples.jsonl").read_text().splitlines()):
            row = json.loads(line)
            row.update(
                episode=episode.name,
                index=index,
                split=assignments[route],
                image_path=str(episode / row["image"]),
            )
            records.append(row)
    # Protect test, then validation. Exclude collisions from less-protected partitions.
    # Hash postprocessed tensors too: resizing/cropping can collapse different PNGs.
    seen_raw, seen_processed = set(), set()
    exclusions = Counter()
    retained = []
    for split in ("test", "validation", "train"):
        split_raw, split_processed = set(), set()
        for row in records:
            if row["split"] != split:
                continue
            with Image.open(row["image_path"]) as im:
                tensor_hash = hashlib.sha256(preprocess(im).tobytes()).hexdigest()
            row["preprocessed_sha256"] = tensor_hash
            if row["image_sha256"] in seen_raw or tensor_hash in seen_processed:
                exclusions[split] += 1
                continue
            retained.append(row)
            split_raw.add(row["image_sha256"])
            split_processed.add(tensor_hash)
        seen_raw |= split_raw
        seen_processed |= split_processed
    summary = {
        s: {
            "frames": sum(r["split"] == s for r in retained),
            "routes": sum(e["split"] == s for e in episodes),
            "turning_frames": sum(r["split"] == s and abs(r["steer"]) >= 0.05 for r in retained),
        }
        for s in ("train", "validation", "test")
    }
    if any(v["frames"] < 30 or v["turning_frames"] < 5 for v in summary.values()):
        raise ValueError(f"Insufficient coverage after grouped split: {summary}")
    payload = {
        "schema_version": 1,
        "seed": seed,
        "preprocessing": PREPROCESSING,
        "episodes": episodes,
        "rejected_episodes": rejected,
        "omitted_overlapping_episodes": omitted,
        "summary": summary,
        "cross_split_exact_duplicates_removed": dict(exclusions),
        "records": retained,
        "limitations": (
            "Procedural routes can share road geometry. Exact-hash exclusion is not a proof "
            "of semantic independence. Development corpus; single simulator and fixed weather."
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def load_dataset(manifest: Path) -> tuple[dict, dict]:
    payload = json.loads(manifest.read_text())
    for episode in payload["episodes"]:
        folder = Path(payload["records"][0]["image_path"]).parents[2] / episode["episode"]
        for name, key in (("episode.json", "manifest_sha256"), ("samples.jsonl", "samples_sha256")):
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != episode[key]:
                raise ValueError("Frozen source changed; create a new dataset version.")
    output = {}
    for split in ("train", "validation", "test"):
        rows = [r for r in payload["records"] if r["split"] == split]
        images = []
        for row in rows:
            path = Path(row["image_path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
                raise ValueError(f"Image changed: {path}")
            with Image.open(path) as im:
                images.append(preprocess(im))
        output[split] = {
            "images": np.stack(images),
            "aux": np.stack([auxiliary(r["speed_kmh"], r["navigation_command"]) for r in rows]),
            "targets": np.asarray([r["steer"] for r in rows], dtype=np.float32),
            "rows": rows,
        }
    return payload, output


def sequence_indices(rows: list[dict], length: int = 5) -> np.ndarray:
    """Only consecutive histories in one episode; no padding or bridging exclusions."""
    lookup = {(row["episode"], row["observation_step"]): i for i, row in enumerate(rows)}
    windows = []
    for row in rows:
        keys = [
            (row["episode"], step)
            for step in range(row["observation_step"] - length + 1, row["observation_step"] + 1)
        ]
        if all(key in lookup for key in keys):
            windows.append([lookup[key] for key in keys])
    return np.asarray(windows, dtype=np.int64).reshape(-1, length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/research-v1.json"))
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    payload = freeze_dataset(args.raw, args.output, args.seed)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
