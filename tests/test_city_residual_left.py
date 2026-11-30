import torch

from neurodrive.models.city_maneuver_vision import WideContextManeuverVisionTrafficCNN
from neurodrive.models.city_residual_left import (
    ResidualLeftManeuverVisionTrafficCNN,
    initialize_residual_left,
)
from neurodrive.models.train_city_left_residual import intervention_targets


def test_initial_gate_exactly_preserves_all_original_functions():
    source = WideContextManeuverVisionTrafficCNN().eval()
    model = ResidualLeftManeuverVisionTrafficCNN().eval()
    initialize_residual_left(model, source)
    features = torch.randn(12, 435)
    commands = torch.arange(12) % 3
    expected = torch.stack([branch(features) for branch in source.branches], dim=1)
    expected = expected[torch.arange(len(features)), commands]
    assert torch.equal(expected, model.heads_from_features(features, commands))
    for key, value in source.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])


def test_gate_can_stop_and_resume_even_when_original_stop_decision_disagrees():
    model = ResidualLeftManeuverVisionTrafficCNN()
    source = torch.tensor([[0.2, 0.7, -4.0], [0.2, 0.0, 4.0], [0.2, 0.3, -3.0]])
    logits = torch.full((3, 6), -4.0)
    logits[0, 1] = 4
    logits[1, 4] = 4
    logits[2, 0] = 4
    result = model.decode_left(source, logits)
    assert result[0, 1] == 0 and result[0, 2] > 0
    assert result[1, 1] == 14 / 18 and result[1, 2] < 0
    assert torch.equal(result[2], source[2])


def test_only_executed_changed_interventions_become_correction_labels(tmp_path):
    import hashlib
    import json

    episode = tmp_path / 'generalization-leftcategories6-new' / 'train-example'
    episode.mkdir(parents=True)
    rows = [
        {'target_speed_label_kmh': 0, 'learner_target_speed_kmh': 10,
         'training_intervention': False},
        {'target_speed_label_kmh': 6, 'learner_target_speed_kmh': 6.1,
         'training_intervention': True},
        {'target_speed_label_kmh': 14, 'learner_target_speed_kmh': 0,
         'training_intervention': True},
    ]
    path = episode / 'samples.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    entry = {'episode': str(episode), 'split': 'train', 'retained_frames': 3,
             'manifest': {'outcome': 'arrived',
                          'samples_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
    labels, sources = intervention_targets([entry], 'train')
    assert labels.tolist() == [0, 0, 4]
    assert str(path) in sources
