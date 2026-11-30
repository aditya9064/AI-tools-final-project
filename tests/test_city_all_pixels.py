import numpy as np
import torch

from neurodrive.models.city_maneuver_vision import WideAllManeuverVisionTrafficCNN
from neurodrive.models.city_pixel_cache import StreamedLeftSamples
from neurodrive.models.train_city_all_pixels import all_outputs


def test_full_stream_keeps_forward_left_and_right_samples(tmp_path):
    path = tmp_path / "pixels.npy"
    np.save(path, np.zeros((3, 9, 64, 128), dtype=np.uint8))
    records = [{"split": "train", "retained_frames": 3, "pixel_file": str(path)}]
    samples = StreamedLeftSamples(records, "train", np.array([0, 1, 2]), selected_command=None)
    assert len(samples) == 3 and [samples[i][1] for i in range(3)] == [0, 1, 2]


def test_grouped_encoder_training_matches_native_forward_and_trains_both_encoders():
    torch.set_num_threads(4)
    model = WideAllManeuverVisionTrafficCNN().eval()
    images = torch.randn(3, 45, 64, 128)
    commands = torch.tensor([0, 1, 2])
    speeds = torch.tensor([4.0, 8.0, 12.0])
    navigation = torch.randn(3, 50)
    masked = torch.where((commands != 2)[:, None], navigation, 0.0)
    context = torch.cat([speeds[:, None] / 30, masked], 1)
    _, grouped = all_outputs(model, images, context, commands)
    expected = model(images, speeds, commands, navigation)
    torch.testing.assert_close(grouped, expected, atol=1e-5, rtol=1e-5)
    (grouped[:, 1].square().mean() + grouped[:, 2].square().mean()).backward()
    for encoder in (model.vision, model.left_vision):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in encoder.parameters())
    for head in model.branches:
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head.parameters())
