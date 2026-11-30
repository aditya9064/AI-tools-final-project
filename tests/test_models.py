"""Research validity checks: time boundaries, route-weighted metrics and reloaded inference."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from neurodrive.models.dataset import auxiliary, forest_features, preprocess, sequence_indices


@pytest.fixture
def frozen_corpus(tmp_path, monkeypatch):
    from neurodrive.models import dataset

    root = tmp_path / "raw"
    root.mkdir()
    qualities = {}
    for route in range(8):
        episode = root / f"episode-{route}"
        (episode / "images").mkdir(parents=True)
        (episode / "episode.json").write_text(json.dumps({"route_id": f"route-{route}"}))
        rows = []
        for step in range(40):
            pixels = np.zeros((90, 160, 3), dtype=np.uint8)
            # Shared first four observations intentionally test cross-partition collisions.
            pixels[:, :, 0] = step * 4
            pixels[30:, :, 1] = route * 25 if step >= 4 else 0
            pixels[:, :, 2] = np.arange(160)[None, :]
            path = episode / "images" / f"{step:06d}.png"
            Image.fromarray(pixels).save(path)
            rows.append(
                {
                    "image": f"images/{step:06d}.png",
                    "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "route_id": f"route-{route}",
                    "observation_step": step,
                    "speed_kmh": 20,
                    "navigation_command": "forward",
                    "steer": 0.1,
                }
            )
        (episode / "samples.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
        qualities[episode.name] = {
            "route_id": f"route-{route}",
            "frames": 40,
            "outcome": "arrived",
            "failed_expert_episode": False,
        }
    monkeypatch.setattr(dataset, "validate_episode", lambda p: qualities[p.name])
    manifest = tmp_path / "split.json"
    payload = dataset.freeze_dataset(root, manifest)
    return payload, manifest


def test_frozen_routes_and_processed_images_never_overlap_partitions(frozen_corpus):
    payload, _ = frozen_corpus
    for field in ("route_id", "image_sha256", "preprocessed_sha256"):
        sets = [
            {r[field] for r in payload["records"] if r["split"] == split}
            for split in ("train", "validation", "test")
        ]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert payload["cross_split_exact_duplicates_removed"]["train"] > 0


def test_frozen_image_tampering_is_rejected_before_training(frozen_corpus):
    from pathlib import Path

    from neurodrive.models.dataset import load_dataset

    payload, manifest = frozen_corpus
    Path(payload["records"][0]["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Image changed"):
        load_dataset(manifest)


def test_history_never_bridges_episode_boundary_or_excluded_frame():
    rows = [
        {"episode": episode, "observation_step": step}
        for episode, steps in [("a", [5, 6, 7, 9, 10]), ("b", [11, 12, 13])]
        for step in steps
    ]
    windows = sequence_indices(rows, 3)
    assert windows.tolist() == [[0, 1, 2], [5, 6, 7]]


def test_shared_preprocessing_crops_sky_and_keeps_rgb_channels():
    pixels = np.zeros((90, 160, 3), dtype=np.uint8)
    pixels[:30] = 255
    pixels[30:, :, 0] = 255
    image = preprocess(Image.fromarray(pixels))
    assert image.shape == (3, 48, 96)
    assert np.all(image[0] == 0.5)
    assert np.all(image[1:] == -0.5)
    features = forest_features(image[None], auxiliary(20, "forward")[None])
    assert np.isfinite(features).all()
    assert features[0, -4] == pytest.approx(2 / 3)


def test_preprocessing_rejects_unexpected_camera_resolution():
    with pytest.raises(ValueError, match="160x90"):
        preprocess(np.zeros((90, 159, 3), dtype=np.uint8))


def test_macro_metric_weights_routes_equally_despite_frame_imbalance():
    pytest.importorskip("torch")
    from neurodrive.models.train import metrics

    truth = np.zeros(11)
    prediction = np.array([0.0] * 10 + [1.0])
    rows = [{"route_id": "long"}] * 10 + [{"route_id": "short"}]
    score = metrics(truth, prediction, rows)
    assert score["mae"] == pytest.approx(1 / 11)
    assert score["route_macro_mae"] == 0.5
    assert score["turn_mae"] is None


@pytest.mark.parametrize("kind", ["cnn_baseline", "cnn_lstm"])
def test_saved_model_prediction_matches_reload(tmp_path, kind):
    torch = pytest.importorskip("torch")
    from neurodrive.models.networks import make_model
    from neurodrive.models.predict import Predictor

    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = make_model(kind).eval()
    torch.save({"state_dict": model.state_dict()}, tmp_path / f"{kind}.pt")
    pixels = np.zeros((90, 160, 3), dtype=np.uint8)
    image = preprocess(pixels)
    aux = auxiliary(20, "forward")
    count = 5 if kind == "cnn_lstm" else 1
    with torch.inference_mode():
        expected = (
            model(
                torch.from_numpy(np.stack([image] * count)[None]), torch.from_numpy(aux[None])
            ).item()
            / 5
        )
    predictor = Predictor(tmp_path, kind)
    assert predictor(pixels, 20, "forward") == pytest.approx(expected, abs=1e-7)
    predictor.reset()
    assert len(predictor.history) == 0


def test_horizontal_reflection_keeps_whole_history_and_flips_labels():
    torch = pytest.importorskip("torch")
    from neurodrive.models.train import Windows

    images = np.zeros((2, 3, 48, 96), dtype=np.float32)
    images[:, :, :, 0] = 1
    data = {
        "images": images,
        "aux": np.stack([auxiliary(20, "left")] * 2),
        "targets": np.array([0.1, 0.2], dtype=np.float32),
    }
    samples = Windows(data, np.array([[0, 1]]), augment=True)
    torch.manual_seed(0)  # First draw is below 0.5.
    image, aux, label = samples[0]
    assert image[:, :, :, -1].eq(1).all()
    assert image[:, :, :, 0].eq(0).all()
    assert aux[2:].tolist() == [0, 1]
    assert float(label) == pytest.approx(-1)


def test_speed_controller_is_bounded_and_independent_of_expert():
    pytest.importorskip("torch")
    from neurodrive.evaluation.learned_drive import speed_action

    assert speed_action(0) == 1
    assert speed_action(20) == 0
    assert speed_action(40) == -1
    with pytest.raises(ValueError):
        speed_action(float("nan"))
