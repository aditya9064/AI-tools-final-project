import numpy as np
import torch

from neurodrive.models.city_pixel_cache import StreamedLeftSamples, resized_rgb
from neurodrive.models.city_policy import city_preprocess
from neurodrive.models.city_residual_left import ResidualLeftManeuverVisionTrafficCNN
from neurodrive.models.train_city_left_pixels import left_outputs


def test_streamed_uint8_preprocessing_matches_native_float16_roundtrip():
    raw = np.random.default_rng(87).integers(0, 256, (90, 160, 3), dtype=np.uint8)
    expected = city_preprocess(raw).astype(np.float16).astype(np.float32)
    actual = (resized_rgb(raw).astype(np.float32) / 255 - 0.5).astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)


def test_pixel_histories_keep_view_order_and_never_cross_episode_boundary(tmp_path):
    records = []
    for episode, count in enumerate([25, 2]):
        values = np.empty((count, 9, 64, 128), dtype=np.uint8)
        for frame in range(count):
            for view in range(3):
                values[frame, 3 * view : 3 * view + 3] = 100 * episode + frame + 30 * view
        path = tmp_path / f"{episode}.npy"
        np.save(path, values)
        records.append({"split": "train", "retained_frames": count, "pixel_file": str(path)})
    dataset = StreamedLeftSamples(records, "train", np.ones(27, dtype=np.int64))
    image, row = dataset[24]
    assert row == 24
    def normalize(value):
        return np.float32(np.float16(np.float32(value) / 255 - 0.5))
    for channel, value in [(0, 4), (3, 14), (12, 24), (15, 34), (30, 64)]:
        assert image[channel, 0, 0] == normalize(value)
    image, row = dataset[25]
    assert row == 25 and torch.all(image[:15] == normalize(100))


def test_left_visual_training_has_gradients_without_updating_other_perception_or_heads():
    torch.set_num_threads(4)
    model = ResidualLeftManeuverVisionTrafficCNN()
    model.requires_grad_(False)
    model.left_vision.requires_grad_(True)
    model.left_gate.requires_grad_(True)
    _, _, logits = left_outputs(model, torch.randn(2, 45, 64, 128), torch.randn(2, 51))
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 3])).backward()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0 for p in model.left_vision.parameters()
    )
    assert all(p.grad is None for p in model.vision.parameters())
    assert all(p.grad is None for p in model.branches.parameters())
