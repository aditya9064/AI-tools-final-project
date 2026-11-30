"""Hypothetical labels cannot silently use raw accelerations or altered JSON targets."""

import json

import pytest

from neurodrive.models.train_city import load_corpus


@pytest.mark.parametrize(
    "mode,error", [("direct", "desired-speed supervision"), ("target-speed", "label hash")]
)
def test_relabelled_corpus_rejects_wrong_mode_or_changed_target_file(tmp_path, mode, error):
    root = tmp_path / "corpus"
    episode = root / "train-source"
    episode.mkdir(parents=True)
    (episode / "episode.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "outcome": "arrived",
                "required_training_control_mode": "target-speed",
                "samples_sha256": "not-the-current-target-hash",
            }
        )
    )
    (episode / "samples.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match=error):
        load_corpus(root, mode, include_supplement=False)
