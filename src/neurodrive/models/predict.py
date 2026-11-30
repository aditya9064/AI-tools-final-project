"""Reload saved models using the exact training preprocessing."""

import argparse
import json
import pickle
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from neurodrive.models.dataset import auxiliary, forest_features, preprocess
from neurodrive.models.networks import make_model


class Predictor:
    def __init__(self, directory: Path, kind: str):
        self.kind = kind
        self.history = deque(maxlen=5 if kind == "cnn_lstm" else 1)
        if kind == "always_straight":
            self.model = None
        elif kind == "random_forest":
            # Only load locally generated checkpoints from this experiment.
            with (directory / "random_forest.pkl").open("rb") as file:
                self.model = pickle.load(file)
        else:
            saved = torch.load(directory / f"{kind}.pt", map_location="cpu", weights_only=True)
            self.model = make_model(kind)
            self.model.load_state_dict(saved["state_dict"])
            self.model.eval()

    def reset(self):
        self.history.clear()

    def __call__(self, image, speed, command):
        current = preprocess(image)
        aux = auxiliary(speed, command)
        self.history.append(current)
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(current.copy())
        if self.kind == "always_straight":
            return 0.0
        if self.kind == "random_forest":
            value = self.model.predict(forest_features(current[None], aux[None]))[0]
        else:
            images = torch.from_numpy(np.stack(self.history)[None])
            with torch.inference_mode():
                value = self.model(images, torch.from_numpy(aux[None])).item() / 5
        return float(np.clip(value, -1, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/model-v1"))
    parser.add_argument("--kind", default="cnn_augmented")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--command", choices=["forward", "left", "right"], default="forward")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with Image.open(args.image) as image:
        steering = Predictor(args.models, args.kind)(image, args.speed, args.command)
    print(
        json.dumps(
            {
                "model": args.kind,
                "image": str(args.image),
                "steering_command": steering,
                "units": "normalized [-1,1], not degrees",
                "history": "single image; LSTM repeats it at startup",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
