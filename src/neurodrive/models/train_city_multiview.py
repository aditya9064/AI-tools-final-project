"""Synchronized past-only mounted-camera inputs for the opt-in city CNN."""

from pathlib import Path

import numpy as np
import torch

from neurodrive.models.city_navigation import FRAME_OFFSETS
from neurodrive.models.city_policy import city_preprocess
from neurodrive.models.train_city_navigation import NavigationSamples


def prepare_multiview(data, manifests):
    for split, values in data.items():
        count = len(values["images"])
        values["images"] = values["images"].astype(np.float16)
        for view in ["left", "right"]:
            values[view + "_images"] = np.empty((count, 3, 64, 128), np.float16)
        offset = 0
        for entry in manifests:
            if entry["split"] != split:
                continue
            manifest = entry["manifest"]
            if manifest.get("camera_views") != ["front", "left", "right"]:
                raise ValueError("Three-view fitting requires synchronized mounted camera episodes")
            calibration = manifest["camera_calibration"]
            if calibration["front_alignment"] < 0.98:
                raise ValueError("Front camera is not aligned to the vehicle")
            for name, bearing in [("left", 60), ("right", -60)]:
                if abs(calibration["views"][name]["bearing_degrees_from_front"] - bearing) > 1:
                    raise ValueError("Side-view calibration differs from the declared model input")
            retained = entry["retained_frames"]
            with np.load(Path(entry["episode"]) / "frames.npz", allow_pickle=False) as saved:
                for view in ["left", "right"]:
                    pixels = saved[view + "_images"][:retained]
                    if pixels.shape != (retained, 90, 160, 3) or pixels.dtype != np.uint8:
                        raise ValueError("Invalid synchronized side-camera corpus")
                    for j, image in enumerate(pixels):
                        values[view + "_images"][offset + j] = city_preprocess(image)
            offset += retained
        if offset != count:
            raise ValueError("Mounted camera and action sample counts differ")


class MultiViewSamples(NavigationSamples):
    def __init__(self, data, augment=False, stop_margin=0, navigation_differences=True):
        if augment:
            raise ValueError("Use shared brightness augmentation; do not reflect mounted views")
        super().__init__(data, False, stop_margin, navigation_differences)

    def __getitem__(self, i):
        image, speed, command, navigation, action = super().__getitem__(i)
        first = i
        while (
            first > max(0, i + min(FRAME_OFFSETS))
            and self.data["episode"][first - 1] == self.data["episode"][i]
        ):
            first -= 1
        indices = [max(first, i + offset) for offset in FRAME_OFFSETS]
        views = [image]
        for view in ["left", "right"]:
            views.append(
                torch.from_numpy(
                    np.concatenate([self.data[view + "_images"][j] for j in indices], axis=0).copy()
                )
            )
        return torch.cat(views, dim=0).float(), speed, command, navigation, action
