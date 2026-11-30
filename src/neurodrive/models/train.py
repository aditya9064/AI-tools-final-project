"""Frozen grouped experiment: trivial references, Random Forest, CNN and CNN-LSTM."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import pickle
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader, Dataset

from neurodrive.models.dataset import PREPROCESSING, forest_features, load_dataset, sequence_indices
from neurodrive.models.networks import make_model


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def metrics(targets, predictions, rows):
    errors = np.asarray(predictions, dtype=float) - targets
    turning = np.abs(targets) >= 0.05
    straight = ~turning
    per_route = []
    for route in sorted({r["route_id"] for r in rows}):
        selected = np.array([r["route_id"] == route for r in rows])
        per_route.append(
            {
                "route_id": route,
                "frames": int(selected.sum()),
                "mae": float(np.abs(errors[selected]).mean()),
            }
        )
    return {
        "frames": len(targets),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "p95_absolute_error": float(np.percentile(np.abs(errors), 95)),
        "turn_mae": float(np.abs(errors[turning]).mean()) if turning.any() else None,
        "straight_mae": float(np.abs(errors[straight]).mean()) if straight.any() else None,
        "turn_direction_accuracy": float(
            np.mean(np.sign(predictions[turning]) == np.sign(targets[turning]))
        )
        if turning.any()
        else None,
        "route_macro_mae": float(np.mean([r["mae"] for r in per_route])),
        "per_route": per_route,
    }


class Windows(Dataset):
    def __init__(self, data, windows, augment=False):
        self.images = torch.from_numpy(data["images"])
        self.aux = torch.from_numpy(data["aux"])
        self.targets = torch.from_numpy(data["targets"])
        self.windows = windows
        self.augment = augment

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        window = self.windows[index]
        image = self.images[window].clone()
        aux = self.aux[window[-1]].clone()
        target = self.targets[window[-1]].clone()
        if self.augment and torch.rand(()) < 0.5:
            image = image.flip(-1)
            target = -target
            aux[[2, 3]] = aux[[3, 2]]
        return image, aux, target * 5.0


def infer(model, data, windows):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for images, aux, _ in DataLoader(Windows(data, windows), batch_size=128):
            predictions.extend((model(images, aux) / 5).clamp(-1, 1).numpy())
    return np.asarray(predictions)


def fit_neural(kind, data, windows, output, epochs, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = make_model(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(
        Windows(data["train"], windows["train"], kind == "cnn_augmented"),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best, stale = float("inf"), 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for images, aux, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(images, aux) - targets) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item() * len(targets)
            count += len(targets)
        predictions = infer(model, data["validation"], windows["validation"])
        ends = windows["validation"][:, -1]
        score = metrics(
            data["validation"]["targets"][ends],
            predictions,
            [data["validation"]["rows"][i] for i in ends],
        )
        entry = {
            "epoch": epoch,
            "train_mse": total / count / 25,
            "validation_mae": score["mae"],
            "validation_route_macro_mae": score["route_macro_mae"],
        }
        history.append(entry)
        print(kind, json.dumps(entry), flush=True)
        if score["route_macro_mae"] < best - 1e-6:
            best, stale = score["route_macro_mae"], 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "kind": kind,
                    "seed": seed,
                    "preprocessing": PREPROCESSING,
                    "target_scale": 5.0,
                    "epoch": epoch,
                    "sequence_length": 5 if kind == "cnn_lstm" else 1,
                },
                output / f"{kind}.pt",
            )
        else:
            stale += 1
        if stale >= 7:
            break
    saved = torch.load(output / f"{kind}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return model, {
        "history": history,
        "best_epoch": saved["epoch"],
        "training_seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def run(manifest, output, epochs=30, seed=42):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    payload, data = load_dataset(manifest)
    common = {split: sequence_indices(value["rows"], 5) for split, value in data.items()}
    if any(len(w) < 20 for w in common.values()):
        raise ValueError("Insufficient consecutive sequence endpoints in a partition.")
    # Every method is scored/trained on identical endpoints. CNN-LSTM alone gets history.
    single = {split: windows[:, -1:] for split, windows in common.items()}
    write_json(
        output / "protocol.json",
        {
            "dataset": str(manifest),
            "dataset_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "seed": seed,
            "epochs_limit": epochs,
            "checkpoint_selection": "validation route-macro MAE",
            "primary_metric": "route_macro_mae",
            "units": "normalized steering command [-1,1], not degrees",
            "preprocessing": PREPROCESSING,
            "common_endpoints": {s: len(w) for s, w in common.items()},
            "temporal_history": "CNN-LSTM: 5 images at 10Hz (0.4s span); others: current image",
            "augmentation_experiment": (
                "CNN architecture, seed, optimizer and endpoints fixed; "
                "horizontal reflection only, "
                "flipping steering sign and navigation left/right"
            ),
            "test_policy": (
                "All hyperparameters fixed and all checkpoints selected before test scoring. "
                "Test labels are not used for fitting, checkpoint selection or tuning."
            ),
            "dependencies": {
                p: importlib.metadata.version(p)
                for p in ("torch", "scikit-learn", "numpy", "pillow")
            },
            "platform": platform.platform(),
            "device": "cpu",
            "threads": 4,
            "source_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("dataset.py"),
                    Path(__file__).with_name("networks.py"),
                    Path("config/model_experiment.json"),
                )
            },
        },
    )
    models = {}
    training = {}
    train_ends = common["train"][:, -1]
    train_targets = data["train"]["targets"][train_ends]
    train_mean = float(train_targets.mean())
    features = {s: forest_features(value["images"], value["aux"]) for s, value in data.items()}
    started = time.perf_counter()
    forest = RandomForestRegressor(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=3,
        max_features=0.5,
        random_state=seed,
        n_jobs=4,
    )
    forest.fit(features["train"][train_ends], train_targets)
    models["random_forest"] = forest
    with (output / "random_forest.pkl").open("xb") as file:
        pickle.dump(forest, file)
    training["random_forest"] = {
        "training_seconds": time.perf_counter() - started,
        "trees": 160,
        "max_depth": 18,
        "min_samples_leaf": 3,
    }
    for kind in ("cnn_baseline", "cnn_augmented", "cnn_lstm"):
        windows = common if kind == "cnn_lstm" else single
        models[kind], training[kind] = fit_neural(kind, data, windows, output, epochs, seed)
        write_json(output / "training.json", training)
    # Validation chooses deployment candidate without consulting test scores.
    validation = {}
    for kind, model in models.items():
        ends = common["validation"][:, -1]
        predictions = (
            model.predict(features["validation"][ends])
            if kind == "random_forest"
            else infer(
                model,
                data["validation"],
                common["validation"] if kind == "cnn_lstm" else single["validation"],
            )
        )
        validation[kind] = metrics(
            data["validation"]["targets"][ends],
            predictions,
            [data["validation"]["rows"][i] for i in ends],
        )
    selected = min(validation, key=lambda name: validation[name]["route_macro_mae"])
    write_json(
        output / "selection.json",
        {
            "selected_model": selected,
            "selection_basis": "validation route-macro MAE only",
            "validation": validation,
        },
    )
    scores = {}
    for split in ("validation", "test"):
        ends = common[split][:, -1]
        truth = data[split]["targets"][ends]
        rows = [data[split]["rows"][i] for i in ends]
        predicted = {
            "always_straight": np.zeros(len(truth)),
            "train_mean": np.full(len(truth), train_mean),
        }
        for kind, model in models.items():
            predicted[kind] = (
                model.predict(features[split][ends])
                if kind == "random_forest"
                else infer(
                    model, data[split], common[split] if kind == "cnn_lstm" else single[split]
                )
            )
        scores[split] = {
            kind: metrics(truth, prediction, rows) for kind, prediction in predicted.items()
        }
        with (output / f"{split}_predictions.jsonl").open("x") as file:
            for i, row in enumerate(rows):
                record = {
                    "episode": row["episode"],
                    "route_id": row["route_id"],
                    "step": row["observation_step"],
                    "image_path": row["image_path"],
                    "target": float(truth[i]),
                    "predictions": {k: float(v[i]) for k, v in predicted.items()},
                }
                file.write(json.dumps(record) + "\n")
    write_json(
        output / "metrics.json",
        {
            "selected_model": selected,
            "scores": scores,
            "training": training,
            "dataset_summary": payload["summary"],
            "limitations": [
                "Offline expert-image prediction is not closed-loop driving.",
                "Single training seed; small procedural route sample.",
                "No camera-based obstacle training, weather variation or real-world validation.",
            ],
        },
    )
    print("EXPERIMENT COMPLETE", selected, json.dumps(scores["test"]), flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/research-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("results/model-v1"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.dataset, args.output, args.epochs, args.seed)


if __name__ == "__main__":
    main()
