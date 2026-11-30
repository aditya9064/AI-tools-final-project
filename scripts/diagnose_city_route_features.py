"""Route-only MLP diagnostic, not a CNN release or driving qualification."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from neurodrive.models.city_navigation import FRAME_OFFSETS, encode_navigation_history
from neurodrive.models.city_policy import COMMANDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    a = parser.parse_args()
    a.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(97)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads(a.protocol.read_text())
    parts = {"train": [], "validation": []}
    for e, entry in enumerate(protocol["episodes"]):
        split = entry["split"]
        if split not in parts:
            continue
        folder = Path(entry["episode"])
        keep = entry["retained_frames"]
        with np.load(folder / "frames.npz", allow_pickle=False) as d:
            nav = d["navigation_features"][:keep]
            speed = d["speeds"][:keep]
            steer = d["actions"][:keep, 0]
            command = np.array([COMMANDS[str(c)] for c in d["commands"][:keep]])
        rows = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()][
            :keep
        ]
        x = []
        weight = []
        for i in range(keep):
            history = 2 * nav[[max(0, i + o) for o in FRAME_OFFSETS]] - 1
            x.append(
                np.concatenate(
                    [encode_navigation_history(history), [speed[i] / 30], np.eye(3)[command[i]]]
                )
            )
            error = (
                abs(rows[i]["learner_action"][0] - steer[i]) if rows[i].get("learner_action") else 0
            )
            weight.append(1 + 2 * (abs(steer[i]) > 0.12) + 8 * (error > 0.04))
        parts[split].append(
            (
                np.asarray(x, np.float32),
                steer.astype(np.float32) * 4,
                np.full(keep, e),
                np.array(weight),
            )
        )
    data = {s: tuple(np.concatenate([p[k] for p in v]) for k in range(4)) for s, v in parts.items()}
    model = nn.Sequential(
        nn.Linear(54, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.00001)
    x, y, _, weights = data["train"]
    vx, vy, ve, _ = data["validation"]
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=512,
        sampler=WeightedRandomSampler(
            torch.from_numpy(weights),
            len(x),
            replacement=True,
            generator=torch.Generator().manual_seed(97),
        ),
    )
    history = []
    best = float("inf")
    for epoch in range(1, a.epochs + 1):
        model.train()
        for xx, yy in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(model(xx).flatten(), yy, beta=0.15)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            pred = model(torch.from_numpy(vx)).flatten().numpy()
        error = np.abs(pred - vy) / 4
        macro = float(np.mean([error[ve == e].mean() for e in np.unique(ve)]))
        row = {
            "epoch": epoch,
            "validation_steer_mae": float(error.mean()),
            "episode_macro_steer_mae": macro,
        }
        history.append(row)
        if macro < best:
            best = macro
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "architecture": "RouteFeatureDiagnosticMLP",
                    "not_a_cnn_release": True,
                    "input": "difference-encoded route history, speed, command",
                    "epoch": epoch,
                },
                a.output / "best.pt",
            )
        (a.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if epoch % 10 == 0:
            print(json.dumps(row), flush=True)
    (a.output / "summary.json").write_text(
        json.dumps(
            {
                "not_a_driving_qualification": True,
                "not_a_cnn_release": True,
                "best_validation_route_macro_mae": best,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_protocol": str(a.protocol),
                "train_frames": len(x),
                "validation_frames": len(vx),
            },
            indent=2,
        )
        + "\n"
    )
    print("ROUTE FEATURE DIAGNOSTIC COMPLETE", best, flush=True)


if __name__ == "__main__":
    main()
