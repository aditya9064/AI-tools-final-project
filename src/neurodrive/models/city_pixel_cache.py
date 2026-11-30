"""Stream synchronized RGB histories without loading the complete city corpus into RAM."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from neurodrive.models.city_navigation import FRAME_OFFSETS


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def resized_rgb(image):
    if image.shape != (90, 160, 3) or image.dtype != np.uint8:
        raise ValueError("Expected the original synchronized 160x90 RGB observation")
    return np.asarray(
        Image.fromarray(image).crop((0, 22, 160, 90)).resize((128, 64), Image.Resampling.BILINEAR)
    ).transpose(2, 0, 1)


def prepare_pixel_cache(entries, output):
    output.mkdir(exist_ok=False)
    records = []
    for index, entry in enumerate(entries):
        if entry["split"] not in {"train", "validation"}:
            raise ValueError("Unexpected split in pixel fitting corpus")
        count = entry["retained_frames"]
        source = Path(entry["episode"]) / "frames.npz"
        assert digest(source) == entry["manifest"]["data_sha256"]
        assert entry["manifest"]["camera_views"] == ["front", "left", "right"]
        key = hashlib.sha256((str(source.resolve()) + str(count)).encode()).hexdigest()[:20]
        path = output / (key + ".npy")
        pixels = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.uint8, shape=(count, 9, 64, 128)
        )
        with np.load(source, allow_pickle=False) as raw:
            for view, name in enumerate(("images", "left_images", "right_images")):
                images = raw[name]
                assert len(images) >= count
                for frame in range(count):
                    pixels[frame, 3 * view : 3 * view + 3] = resized_rgb(images[frame])
                del images
        pixels.flush()
        del pixels
        record = {
            "episode": entry["episode"],
            "split": entry["split"],
            "retained_frames": count,
            "source_sha256": digest(source),
            "pixel_file": str(path),
            "pixel_sha256": digest(path),
        }
        records.append(record)
        (output / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
        print("PIXEL CACHE", index + 1, "/", len(entries), entry["episode"], flush=True)
    return records


class StreamedLeftSamples(Dataset):
    def __init__(self, records, split, commands, selected_command=1):
        self.records = [record for record in records if record["split"] == split]
        self.ends = np.cumsum([record["retained_frames"] for record in self.records])
        assert self.ends[-1] == len(commands)
        self.indices = (
            np.arange(len(commands))
            if selected_command is None
            else np.flatnonzero(np.asarray(commands) == selected_command)
        )
        self.images = [
            np.load(record["pixel_file"], mmap_mode="r", allow_pickle=False)
            for record in self.records
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        global_index = int(self.indices[index])
        episode = int(np.searchsorted(self.ends, global_index, side="right"))
        start = int(self.ends[episode - 1]) if episode else 0
        local = global_index - start
        history = [max(0, local + offset) for offset in FRAME_OFFSETS]
        frames = self.images[episode][history]
        views = np.concatenate(
            [frames[:, 3 * view : 3 * view + 3].reshape(15, 64, 128) for view in range(3)], axis=0
        )
        # Exactly the same normalization/roundtrip as the native CityPolicy.
        normalized = (views.astype(np.float32) / 255 - 0.5).astype(np.float16).astype(np.float32)
        return torch.from_numpy(normalized), global_index
