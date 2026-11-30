"""Export measured NeuroDrive evidence for the offline HTML presentation. No fitting."""

import base64
import hashlib
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from neurodrive.models.city_dual import RouteSteeringCNN
from neurodrive.models.city_navigation import encode_navigation_history
from neurodrive.models.city_policy import city_preprocess
from neurodrive.models.dataset import auxiliary, forest_features, preprocess
from neurodrive.models.networks import make_model
from neurodrive.models.train_city_context_retention import traffic_model_from_saved

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables/NeuroDrive-Visual-Presentation"
B = ROOT / "results/city-learning/generalization-v1"
USED = {}


def track(path):
    path = ROOT / path
    USED[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read(path):
    return json.loads(track(path).read_text())


def lines(path):
    return [json.loads(s) for s in track(path).read_text().splitlines()]


def save_image(source, name, size=None):
    if isinstance(source, (str, Path)):
        image = Image.open(track(source)).convert("RGB")
    else:
        image = Image.fromarray(source).convert("RGB")
    if size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    image.save(OUT / "assets" / name, quality=90)
    return "assets/" + name


def floats(x):
    return np.asarray(x).round(6).tolist()


def activation(tensor):
    x = tensor.detach().cpu()
    x = F.adaptive_avg_pool2d(x, (min(16, x.shape[-2]), min(24, x.shape[-1])))
    selected = x[0, :8].numpy()
    maps = []
    for plane in selected:
        low, high = np.quantile(plane, [0.01, 0.99])
        norm = np.clip((plane - low) / max(high - low, 1e-8), 0, 1)
        maps.append(base64.b64encode((norm * 255).astype(np.uint8).tobytes()).decode())
    return {"w": x.shape[-1], "h": x.shape[-2], "maps": maps}


def feature_name(index):
    if index < 384:
        channel, cell = divmod(index, 128)
        return f"{'RGB'[channel]} mean · row {cell // 16 + 1} col {cell % 16 + 1}"
    if index < 496:
        cell = index - 384
        return f"Vertical gradient · row {cell // 16 + 1} col {cell % 16 + 1}"
    if index < 616:
        cell = index - 496
        return f"Horizontal gradient · row {cell // 15 + 1} col {cell % 15 + 1}"
    return ["Speed / 30", "Forward instruction", "Left instruction", "Right instruction"][
        index - 616
    ]


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets").mkdir(exist_ok=True)
    (OUT / "evidence").mkdir(exist_ok=True)
    metrics = read("results/model-v1/metrics.json")
    manifest = read("data/processed/research-v1.json")
    predictions = lines("results/model-v1/test_predictions.jsonl")
    lookup = {(r["episode"], r["observation_step"]): r for r in manifest["records"]}
    groups = {}
    for row in predictions:
        groups.setdefault(row["episode"], []).append(row)
    # Uniform route samples retain temporal order. Curated examples are explicitly exploratory.
    replay = []
    for episode, rows in groups.items():
        for index in range(0, len(rows), 3):
            row = rows[index]
            raw = lookup[(episode, row["step"])]
            replay.append(
                {
                    **row,
                    "speed": raw["speed_kmh"],
                    "image": save_image(row["image_path"], f"replay-{len(replay):04d}.jpg"),
                }
            )
    candidates = sorted(predictions, key=lambda r: r["target"])
    example_rows = [
        candidates[int(q * (len(candidates) - 1))] for q in (0.03, 0.1, 0.22, 0.4, 0.6, 0.8, 0.92)
    ]
    example_rows.append(
        max(predictions, key=lambda r: abs(r["target"] - r["predictions"]["cnn_augmented"]))
    )
    models = {}
    for kind in ("cnn_baseline", "cnn_augmented", "cnn_lstm"):
        saved = torch.load(
            track(f"results/model-v1/{kind}.pt"), map_location="cpu", weights_only=True
        )
        models[kind] = make_model(kind).eval()
        models[kind].load_state_dict(saved["state_dict"])
    with track("results/model-v1/random_forest.pkl").open("rb") as file:
        forest = pickle.load(file)  # Locally produced and hashed experiment checkpoint.
    examples, max_diff = [], 0.0
    with torch.inference_mode():
        for i, row in enumerate(example_rows):
            raw = lookup[(row["episode"], row["step"])]
            history_rows = [
                lookup[(row["episode"], step)] for step in range(row["step"] - 4, row["step"] + 1)
            ]
            images = np.stack(
                [preprocess(Image.open(track(r["image_path"]))) for r in history_rows]
            )
            x = torch.from_numpy(images[None])
            aux = torch.from_numpy(auxiliary(raw["speed_kmh"], raw["navigation_command"])[None])
            features = forest_features(images[-1:], aux.numpy())
            output = {"random_forest": float(forest.predict(features)[0])}
            maps, vectors = {}, {}
            for kind, model in models.items():
                output[kind] = float(
                    (model(x if kind == "cnn_lstm" else x[:, -1:], aux) / 5).clamp(-1, 1)[0]
                )
                if kind != "cnn_lstm":
                    encoded_vector = model.encoder(x[:, -1])
                    hidden_vector = model.head[1](
                        model.head[0](torch.cat([encoded_vector, aux], 1))
                    )
                    vectors[kind] = {
                        "encoded": floats(encoded_vector[0]),
                        "hidden": floats(hidden_vector[0]),
                    }
                    z = x[:, -1]
                    maps[kind] = []
                    for layer_index, layer in enumerate(model.encoder.layers):
                        z = layer(z)
                        if layer_index in (1, 3, 5):
                            maps[kind].append(activation(z))
            for kind, value in output.items():
                max_diff = max(max_diff, abs(value - row["predictions"][kind]))
                assert abs(value - row["predictions"][kind]) < 1e-5
            tree = forest.estimators_[0].tree_
            node, path = 0, []
            while tree.children_left[node] >= 0:
                feature = int(tree.feature[node])
                threshold = float(tree.threshold[node])
                value = float(features[0, feature])
                left = value <= threshold
                path.append(
                    {
                        "node": node,
                        "feature": feature_name(feature),
                        "index": feature,
                        "threshold": threshold,
                        "value": value,
                        "left": bool(left),
                    }
                )
                node = int(tree.children_left[node] if left else tree.children_right[node])
            votes = [float(estimator.predict(features)[0]) for estimator in forest.estimators_]
            assert abs(np.mean(votes) - output["random_forest"]) < 1e-8
            selected_nodes = {p["node"] for p in path}
            preview = []
            frontier = [(0, 0, 0)]
            while frontier:
                nid, depth, slot = frontier.pop(0)
                feature = int(tree.feature[nid])
                preview.append(
                    {
                        "node": nid,
                        "depth": depth,
                        "slot": slot,
                        "selected": nid in selected_nodes,
                        "feature": feature_name(feature) if feature >= 0 else "Leaf prediction",
                        "value": float(features[0, feature])
                        if feature >= 0
                        else float(tree.value[nid, 0, 0]),
                        "threshold": float(tree.threshold[nid]),
                        "left": int(tree.children_left[nid]),
                        "right": int(tree.children_right[nid]),
                    }
                )
                if depth < 2 and feature >= 0:
                    frontier.extend(
                        [
                            (int(tree.children_left[nid]), depth + 1, slot * 2),
                            (int(tree.children_right[nid]), depth + 1, slot * 2 + 1),
                        ]
                    )
            lstm = models["cnn_lstm"]
            encoded = lstm.encoder(x.reshape(5, 3, 48, 96))
            h = torch.zeros(1, 48)
            c = torch.zeros(1, 48)
            memory = []
            for step in range(5):
                gates = F.linear(
                    encoded[step : step + 1], lstm.memory.weight_ih_l0, lstm.memory.bias_ih_l0
                )
                gates += F.linear(h, lstm.memory.weight_hh_l0, lstm.memory.bias_hh_l0)
                ing, forget, cell, out = gates.chunk(4, 1)
                ing, forget, out = ing.sigmoid(), forget.sigmoid(), out.sigmoid()
                c = forget * c + ing * cell.tanh()
                h = out * c.tanh()
                memory.append(
                    {
                        "hidden": floats(h[0]),
                        "cell": floats(c[0]),
                        "input_gate": floats(ing[0]),
                        "forget_gate": floats(forget[0]),
                        "output_gate": floats(out[0]),
                    }
                )
            manual = float(lstm.head(torch.cat([h, aux], 1))[0, 0] / 5)
            assert abs(manual - output["cnn_lstm"]) < 1e-6
            image = save_image(row["image_path"], f"example-{i}.jpg")
            processed = ((images[-1].transpose(1, 2, 0) + 0.5) * 255).clip(0, 255).astype(np.uint8)
            processed_image = save_image(processed, f"processed-{i}.png")
            history = [
                save_image(r["image_path"], f"history-{i}-{j}.jpg")
                for j, r in enumerate(history_rows)
            ]
            examples.append(
                {
                    "episode": row["episode"],
                    "step": row["step"],
                    "image": image,
                    "processed": processed_image,
                    "history": history,
                    "target": row["target"],
                    "speed": raw["speed_kmh"],
                    "predictions": output,
                    "activations": maps,
                    "vectors": vectors,
                    "memory": memory,
                    "tree_path": path,
                    "tree_leaf": float(tree.value[node, 0, 0]),
                    "tree_votes": votes,
                    "tree_preview": preview,
                    "forest_cells": floats(images[-1].reshape(3, 8, 6, 16, 6).mean((2, 4))),
                    "pixels": floats(images[-1, :, 24, :16]),
                }
            )
    routes = []
    for index, episode in enumerate(manifest["episodes"]):
        rows = [r for r in manifest["records"] if r["episode"] == episode["episode"]]
        row = rows[len(rows) // 2]
        routes.append(
            {
                "name": episode["episode"].replace("research-v2-", ""),
                "split": episode["split"],
                "frames": len(rows),
                "image": save_image(row["image_path"], f"route-{index}.jpg"),
                "path": [floats(r["position"]) for r in rows[::4]],
            }
        )
    histogram, edges = np.histogram(
        [r["steer"] for r in manifest["records"]], bins=40, range=(-1, 1)
    )
    train_turns = [
        r
        for r in manifest["records"]
        if r["split"] == "train"
        and abs(r["steer"]) > 0.05
        and all((r["episode"], r["observation_step"] - j) in lookup for j in range(5))
    ]
    augmentation_row = train_turns[len(train_turns) // 2]
    augmentation = {
        "image": save_image(augmentation_row["image_path"], "augmentation-train.jpg"),
        "target": augmentation_row["steer"],
        "episode": augmentation_row["episode"],
        "step": augmentation_row["observation_step"],
        "split": "train",
    }
    closed = read("results/closed-loop-v1/summary.json")
    for run in closed["runs"]:
        folder = Path(
            f"results/closed-loop-v1/research-v2-{run['map'].lower()}-{run['seed']:03d}-{run['model']}"
        )
        trace = lines(folder / "trajectory.jsonl")
        run["path"] = [r["position"] for r in trace[::3]]
        run["image"] = save_image(folder / "final.png", f"closed-{run['map']}-{run['model']}.jpg")
    city_runs = {}
    for name, folder in [
        ("success", B / "dual-independent7-dev-market"),
        ("failure", B / "dual-allpixel12-epoch6-dev-regression-meridian-known30"),
    ]:
        report = read(folder / "report.json")
        trace = lines(folder / "trajectory.jsonl")
        shutil.copyfile(track(folder / "run.mp4"), OUT / "assets" / (name + ".mp4"))
        city_runs[name] = {
            "report": report,
            "trace": trace,
            "video": f"assets/{name}.mp4",
            "poster": save_image(
                folder / ("view-0500.png" if name == "success" else "final.png"), name + ".jpg"
            ),
        }
    # Recompute route steering on native recorded inputs from the combined candidate.
    combined = torch.load(
        track(B / "model-dual-allpixel12-epoch6/best.pt"), map_location="cpu", weights_only=True
    )
    route_model = RouteSteeringCNN().eval()
    route_model.load_state_dict(
        {
            k.removeprefix("route."): v
            for k, v in combined["state_dict"].items()
            if k.startswith("route.")
        }
    )
    route_frames = []
    with torch.inference_mode():
        for r in city_runs["failure"]["trace"][::5]:
            points = torch.tensor(r["local_planned_route_points"]).reshape(1, 10) / 5
            prediction = float(route_model(points)[0])
            assert abs(prediction - r["selected_action"][0]) < 1e-5
            route_frames.append(
                {
                    "time": r["sim_time_s"],
                    "points": r["local_planned_route_points"],
                    "steering": prediction,
                    "command": r["navigation_command"],
                }
            )
    # AllPixel12 traffic inference on recorded speed-assisted reference states, not new drives.
    episode = Path("data/city-learning/generalization-leftresidual9-new/train-known30-immediate")
    raw = lines(episode / "samples.jsonl")
    camera_path = B / "camera-allpixel12/epoch-6.pt"
    camera = traffic_model_from_saved(
        torch.load(track(camera_path), map_location="cpu", weights_only=True)
    ).eval()
    for k, v in camera.state_dict().items():
        assert torch.equal(v, combined["state_dict"]["traffic." + k])
    traffic = []
    with (
        np.load(track(episode / "frames.npz"), allow_pickle=False) as frames,
        torch.inference_mode(),
    ):
        for i in np.linspace(20, len(raw) - 1, 18).astype(int):
            ids = [max(0, int(i) + offset) for offset in [-20, -10, -4, -2, 0]]
            views = [
                np.concatenate(
                    [
                        city_preprocess(frames[field][j]).astype(np.float16).astype(np.float32)
                        for j in ids
                    ]
                )
                for field in ("images", "left_images", "right_images")
            ]
            navigation = encode_navigation_history(2 * frames["navigation_features"][ids] - 1)
            cmd = str(frames["commands"][i])
            command = ["forward", "left", "right"].index(cmd)
            result = camera(
                torch.from_numpy(np.concatenate(views)[None]),
                torch.tensor([frames["speeds"][i]]),
                torch.tensor([command]),
                torch.from_numpy(navigation[None]),
            )[0]
            stop = float(result[2].sigmoid())
            speed = float(result[1].clamp(0, 1) * 18)
            desired = 0 if stop >= 0.5 else speed
            traffic.append(
                {
                    "time": round(int(i) * 0.1, 1),
                    "command": cmd,
                    "speed": float(frames["speeds"][i]),
                    "target": desired,
                    "speed_head": speed,
                    "stop_probability": stop,
                    "throttle": float(np.clip(0.2 * (desired - frames["speeds"][i]), -1, 1)),
                    "images": [
                        save_image(frames[field][i], f"traffic-{i}-{v}.jpg")
                        for v, field in enumerate(("images", "left_images", "right_images"))
                    ],
                }
            )
    development = read(B / "dual-independent7-development-summary.json")
    attempts = []
    for path in sorted(B.glob("*-development-summary.json")):
        d = read(path)
        if "cases" not in d:
            continue
        attempts.append(
            {
                "name": path.name.removesuffix("-development-summary.json"),
                "passed": d.get("passed", False),
                "arrivals": sum(bool(c.get("passed")) for c in d["cases"]),
                "recorded": len(d["cases"]),
                "expected": d.get("expected_cases"),
                "last": (d["cases"][-1].get("report", {}).get("outcome") if d["cases"] else None),
            }
        )
    data = {
        "metrics": metrics,
        "training": read("results/model-v1/training.json"),
        "dataset_summary": manifest["summary"],
        "histogram": histogram.tolist(),
        "histogram_edges": floats(edges),
        "routes": routes,
        "examples": examples,
        "replay": replay,
        "augmentation": augmentation,
        "closed": closed,
        "city": city_runs,
        "route_frames": route_frames,
        "traffic": traffic,
        "attempts": attempts,
        "development7": [
            {
                "name": c["case"]["id"],
                "passed": c["passed"],
                "time": c["report"]["simulation_seconds"],
                "progress": c["report"]["final_route_completion"],
            }
            for c in development["cases"]
        ],
        "latest_history": read(B / "camera-allpixel12/history.json"),
        "latest_training": read(B / "camera-allpixel12/training.json"),
        "error_analysis": read("results/model-v1/error-analysis.json"),
        "model_parameters": {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
        "inference_verification": {
            "examples": len(examples),
            "max_prediction_difference": max_diff,
            "manual_lstm_matches_native": True,
            "route_cnn_matches_native_trace": True,
        },
    }
    # Data stays local and loads with file:// as well as HTTP; there are no network dependencies.
    (OUT / "evidence.js").write_text(
        "window.NEURODRIVE=" + json.dumps(data, separators=(",", ":")) + ";\n"
    )
    for source, name in [
        ("results/model-v1/metrics.json", "offline-metrics.json"),
        ("results/model-v1/protocol.json", "offline-protocol.json"),
        (B / "dual-independent7-development-summary.json", "development7.json"),
        (B / "dual-allpixel12-epoch6-development-summary.json", "latest-development.json"),
        (B / "camera-allpixel12/protocol.json", "latest-training-protocol.json"),
    ]:
        shutil.copyfile(track(source), OUT / "evidence" / name)
    track(Path(__file__))
    (OUT / "evidence/provenance.json").write_text(
        json.dumps(
            {
                "build": "recorded inference and existing results; no fitting",
                "sources_sha256": USED,
                "checks": data["inference_verification"],
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(OUT),
                "sampled_replay_frames": len(replay),
                "examples": len(examples),
                "traffic_reference_states": len(traffic),
                "native_route_frames": len(route_frames),
                "checks": data["inference_verification"],
                "hashed_sources": len(USED),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
