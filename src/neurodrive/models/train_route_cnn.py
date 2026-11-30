"""Distill a smooth steering teacher into a route CNN using synthetic local path observations."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from neurodrive.models.city_dual import RouteSteeringCNN


def curve(k, s):
    k = np.broadcast_to(k, s.shape)
    x = np.array(s, copy=True)
    y = np.zeros_like(s)
    np.divide(np.sin(k * s), k, out=x, where=abs(k) > 1e-7)
    np.divide(1 - np.cos(k * s), k, out=y, where=abs(k) > 1e-7)
    return x, y


def synthetic(n, seed, lateral_range=2.0):
    rng = np.random.default_rng(seed)
    k = (rng.choice([-1, 1], n) / rng.uniform(8, 40, n))[:, None]
    mode = rng.integers(0, 4, n)[:, None]
    k1 = np.where(mode == 0, 0, k)
    k2 = np.where(mode == 1, 0, k)
    k1 = np.where(mode == 3, 0, k1)
    k2 = np.where(mode == 3, 0, k2)
    transition = rng.uniform(0, 20, (n, 1))
    s = np.broadcast_to(np.array([3.0, 5.0, 8.0, 12.0, 20.0]), (n, 5))
    a = np.minimum(s, transition)
    b = s - a
    x1, y1 = curve(k1, a)
    x2, y2 = curve(k2, b)
    theta = k1 * a
    x = x1 + np.cos(theta) * x2 - np.sin(theta) * y2
    y = y1 + np.sin(theta) * x2 + np.cos(theta) * y2
    heading = rng.uniform(-0.6, 0.6, (n, 1))
    lateral = rng.uniform(-lateral_range, lateral_range, (n, 1))
    y -= lateral
    xx = x * np.cos(heading) + y * np.sin(heading)
    yy = -x * np.sin(heading) + y * np.cos(heading)
    points = np.stack([xx, yy], axis=2).reshape(n, 10).astype(np.float32)
    goal = points.reshape(n, 5, 2)[:, 1]
    target = np.clip(
        np.arctan2(2 * 2.46894 * goal[:, 1], np.maximum((goal**2).sum(1), 0.001)) / np.deg2rad(40),
        -1,
        1,
    )
    return points / 5, target.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lateral-range", type=float, default=2.0)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(331)
    torch.use_deterministic_algorithms(True)
    x, y = synthetic(50000, 331, a.lateral_range)
    vx, vy = synthetic(10000, 332, a.lateral_range)
    np.savez_compressed(
        a.output / "synthetic.npz",
        train_points=x,
        train_steering=y,
        validation_points=vx,
        validation_steering=vy,
    )
    model = RouteSteeringCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.00001)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=512,
        shuffle=True,
        generator=torch.Generator().manual_seed(331),
    )
    history = []
    best = float("inf")
    started = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        for xx, yy in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xx)
            loss = (pred - yy).square().mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat(
                [
                    model(batch)
                    for (batch,) in DataLoader(TensorDataset(torch.from_numpy(vx)), batch_size=512)
                ]
            ).numpy()
        error = abs(predictions - vy)
        row = {
            "epoch": epoch,
            "validation_mae": float(error.mean()),
            "p99_error": float(np.quantile(error, 0.99)),
            "max_error": float(error.max()),
        }
        history.append(row)
        if row["validation_mae"] < best:
            best = row["validation_mae"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "architecture": "RouteSteeringCNN",
                    "epoch": epoch,
                    "validation": row,
                },
                a.output / "best.pt",
            )
        (a.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if epoch % 5 == 0:
            print(json.dumps(row), flush=True)
    sources = [Path(__file__), Path(__file__).with_name("city_dual.py")]
    (a.output / "protocol.json").write_text(
        json.dumps(
            {
                "task": "Learned local-route steering distillation",
                "no_city_layouts_or_traffic_seeds_used": True,
                "teacher": "pure pursuit labels; training only",
                "wheelbase_m": 2.46894,
                "max_steering_degrees": 40,
                "lookahead_m": 5,
                "train_samples": len(x),
                "validation_samples": len(vx),
                "seed": 331,
                "validation_seed": 332,
                "synthetic_curvature_radius_m": [8, 40],
                "ego_heading_error_rad": [-0.6, 0.6],
                "ego_lateral_error_m": [-a.lateral_range, a.lateral_range],
                "seconds": time.perf_counter() - started,
                "source_sha256": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
                },
            },
            indent=2,
        )
        + "\n"
    )
    print("ROUTE CNN TRAINED", best, flush=True)


if __name__ == "__main__":
    main()
