"""Audit a passing multi-route CNN release and preserve the complete driving ledger."""

# ruff: noqa: E501
import hashlib
import html
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from test_city_holdout import development_cases_match

from neurodrive.models.city_dual import RouteSteeringCNN
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import traffic_model_from_saved
from neurodrive.models.train_city_left_categories import class_targets
from neurodrive.models.train_city_policy_distillation import source_predictions
from neurodrive.models.train_city_risk_auxiliary import constant_command_risk_targets
from neurodrive.simulator.city_spawn import valid_initial_scene_report


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def passed(report, sha):
    return (
        report.get("arrived")
        and not report.get("collision")
        and not report.get("off_road")
        and report.get("max_moving_traffic", 0) > 0
        and report.get("checkpoint_sha256") == sha
        and report.get("expert_controls_at_runtime") is False
        and report.get("external_emergency_brake") is False
        and valid_initial_scene_report(report)
    )


def main():
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[1]
    base = root / "results/city-learning/generalization-v1"
    acceptance = read(base / "acceptance.json")
    checkpoint = root / acceptance["checkpoint"]
    sha = digest(checkpoint)
    assert sha == acceptance["sha256"]
    final = read(root / acceptance["heldout_summary"])
    assert final["passed"] and final["sha256"] == sha and len(final["cases"]) >= 3
    frozen = read(root / acceptance["heldout_frozen"])
    if frozen.get("runner_source"):
        assert digest(root / frozen["runner_source"]) == frozen["runner_sha256"]
    assert frozen["sha256"] == sha
    frozen_development_path = root / frozen["development_summary"]
    assert digest(frozen_development_path) == frozen["development_summary_sha256"]
    frozen_development = read(frozen_development_path)
    assert frozen_development["passed"] and frozen_development["sha256"] == sha
    assert development_cases_match(frozen_development, frozen["plan"])
    assert len(final["cases"]) == len(frozen["plan"]["reserved_final"])
    assert [item["case"] for item in final["cases"]] == frozen["plan"]["reserved_final"]
    assert all(item["layout_geometry_seen_in_collection"] is False for item in final["cases"])
    additional_checks = frozen.get("additional_development_checks", [])
    for check in additional_checks:
        assert digest(root / check["plan"]) == check["plan_sha256"]
        assert digest(root / check["summary"]) == check["summary_sha256"]
        record = read(root / check["summary"])
        assert record["passed"] is True and record["report"] == check["report"]
        assert read(base / check["run"] / "report.json") == check["report"]
        assert passed(check["report"], sha)
    repeat_audit = None
    if acceptance.get("repeat_audit"):
        repeat_path = root / acceptance["repeat_audit"]
        assert digest(repeat_path) == acceptance["repeat_audit_sha256"]
        repeat_audit = read(repeat_path)
        assert repeat_audit["checkpoint_sha256"] == sha and repeat_audit["both_arrived"]
        for run, expected in repeat_audit["trajectory_sha256"].items():
            assert digest(base / run / "trajectory.jsonl") == expected
            assert passed(read(base / run / "report.json"), sha)
    protocol = read(checkpoint.parent / "protocol.json")
    audited_protocols = set()
    used_episodes = set()
    used_manifests = []
    audited_geometry = set()
    audited_distillation_targets = set()
    audited_left_class_targets = set()
    audited_pixel_snapshots = set()
    audited_continuous_snapshots = set()
    audited_all_pixel_snapshots = set()
    protocol_path = checkpoint.parent / "protocol.json"
    active_checkpoint = checkpoint
    while protocol_path not in audited_protocols:
        audited_protocols.add(protocol_path)
        ancestor = read(protocol_path)
        verify_holdout(ancestor["episodes"], frozen["plan"])
        if ancestor.get("route_checkpoint"):
            route_checkpoint = root / ancestor["route_checkpoint"]
            assert digest(route_checkpoint) == ancestor["route_checkpoint_sha256"]
            assert (
                digest(root / ancestor["camera_checkpoint"]) == ancestor["camera_checkpoint_sha256"]
            )
            assert (
                digest(route_checkpoint.parent / "synthetic.npz")
                == ancestor["synthetic_path_data_sha256"]
            )
            for source, expected in ancestor["route_training_protocol"]["source_sha256"].items():
                assert digest(route_checkpoint.parent / "source" / Path(source).name) == expected
        if ancestor.get("trainable_maneuvers") and (ancestor.get("camera_checkpoint") or active_checkpoint):
            # The combined protocol identifies the exact selected camera snapshot.
            camera_state = torch.load(root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else active_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
            initial_state = torch.load(root / ancestor["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
            frozen_prefixes = [
                name + "." for name in ancestor.get("visual_encoders_frozen", ["vision"])
            ] if ancestor.get("vision_frozen") else []
            frozen_prefixes += [
                f"branches.{index}."
                for index, name in enumerate(("forward", "left", "right"))
                if ancestor.get("all_original_maneuver_heads_frozen") or name not in ancestor["trainable_maneuvers"]
            ]
            frozen_keys = [key for key in camera_state if key.startswith(tuple(frozen_prefixes))]
            if frozen_prefixes:
                assert frozen_keys and all(torch.equal(camera_state[key], initial_state[key]) for key in frozen_keys)
        auxiliary = ancestor.get("training_only_occupancy_auxiliary", {})
        risk_auxiliary = ancestor.get("training_only_risk_auxiliary", {})
        retention = ancestor.get("retention", {})
        transfer = ancestor.get("maneuver_transfer", {})
        independent = ancestor.get("independent_visual_branches", {})
        if independent:
            assert digest(root / independent["retained_forward_right"]) == independent["retained_sha256"]
            assert digest(root / independent["left"]) == independent["left_sha256"]
            assert independent["all_parameters_equal_declared_sources"] is True
            assert independent["functional_maneuver_equivalence_verified"] is True
            assert independent["max_function_probe_error"] < 1e-6
            assert independent["new_gradient_updates"] == 0
            assert digest(base / independent["baseline_current_runtime_report"]) == independent["baseline_report_sha256"]
            independent_camera = (
                root / ancestor["camera_checkpoint"]
                if ancestor.get("camera_checkpoint") else protocol_path.parent / "best.pt"
            )
            if independent_camera.exists():
                actual_camera = torch.load(independent_camera, map_location="cpu", weights_only=True)["state_dict"]
                retained_camera = torch.load(root / independent["retained_forward_right"], map_location="cpu", weights_only=True)["state_dict"]
                left_camera = torch.load(root / independent["left"], map_location="cpu", weights_only=True)["state_dict"]
                expected_camera = {
                    **{key: value for key, value in retained_camera.items() if key.startswith(("vision.", "branches.0.", "branches.2."))},
                    **{key: value for key, value in left_camera.items() if key.startswith("branches.1.")},
                    **{"left_" + key: value for key, value in left_camera.items() if key.startswith("vision.")},
                }
                assert set(actual_camera) == set(expected_camera)
                assert all(torch.equal(value, expected_camera[key]) for key, value in actual_camera.items())
        restored = ancestor.get("frozen_forward_restore", {})
        if restored:
            assert digest(root / restored["base"]) == restored["base_sha256"]
            assert digest(root / restored["forward_donor"]) == restored["forward_donor_sha256"]
            assert restored["restored_parameter_prefix"] == "branches.0."
            assert restored["new_gradient_updates"] == 0
            assert restored["max_function_probe_error"] < 1e-6
            source_state = torch.load(root / restored["base"], map_location="cpu", weights_only=True)["state_dict"]
            donor_state = torch.load(root / restored["forward_donor"], map_location="cpu", weights_only=True)["state_dict"]
            restored_path = root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else protocol_path.parent / "best.pt"
            restored_state = torch.load(restored_path, map_location="cpu", weights_only=True)["state_dict"]
            expected_state = {key: donor_state[key] if key.startswith("branches.0.") else value for key, value in source_state.items()}
            assert set(restored_state) == set(expected_state)
            assert all(torch.equal(value, expected_state[key]) for key, value in restored_state.items())
            assert all(torch.equal(value, donor_state[key]) for key, value in source_state.items() if key.startswith(("vision.", "left_vision.", "branches.1.")))
        distillation = ancestor.get("policy_distillation", {})
        if distillation:
            cache_protocol_path = root / distillation["feature_cache_protocol"]
            assert digest(cache_protocol_path) == distillation["feature_cache_protocol_sha256"]
            cache_protocol = read(cache_protocol_path)
            assert cache_protocol["episodes"] == ancestor["episodes"]
            assert digest(root / cache_protocol["initial_checkpoint"]) == distillation["source_cache_initial_checkpoint_sha256"]
            assert distillation["all_visual_encoder_tensors_identical"] is True
            assert distillation["teacher_choices_are_training_only"] is True
            assert distillation["validation_targets_not_used_for_gradient_updates"] is True
            assert distillation["initial_widening_function_max_error"] < 1e-5
            assert distillation["source_cache_teacher_prediction_max_error"] < 1e-4
            assert digest(root / distillation["correction_teacher"]) == distillation["correction_teacher_sha256"]
            cache_directory = (root / ancestor["camera_checkpoint"]).parent if ancestor.get("camera_checkpoint") else protocol_path.parent
            targets_path = cache_directory / "replay-targets.npz"
            assert digest(cache_directory / "frozen-features.npz") == cache_protocol["retention"]["feature_cache_sha256"]
            if targets_path not in audited_distillation_targets:
                features_archive = np.load(cache_directory / "frozen-features.npz")
                target_archive = np.load(targets_path)
                default_teacher = traffic_model_from_saved(torch.load(root / distillation["default_teacher"], map_location="cpu", weights_only=True)).eval()
                correction_teacher = traffic_model_from_saved(torch.load(root / distillation["correction_teacher"], map_location="cpu", weights_only=True)).eval()
                cache_initial = torch.load(root / cache_protocol["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
                for key, value in default_teacher.state_dict().items():
                    if key.startswith(("vision.", "left_vision.")):
                        assert torch.equal(value, cache_initial[key])
                        assert torch.equal(value, correction_teacher.state_dict()[key])
                with torch.inference_mode():
                    for split in ("train", "validation"):
                        features = torch.from_numpy(features_archive[split + "_features"])
                        commands = torch.from_numpy(features_archive[split + "_commands"].astype(np.int64))
                        expected = source_predictions(default_teacher, features, commands)
                        corrected = source_predictions(correction_teacher, features, commands)
                        offset = 0
                        for episode in (e for e in ancestor["episodes"] if e["split"] == split):
                            count = episode["retained_frames"]
                            if episode["episode"] in distillation["correction_teacher_episodes"]:
                                expected[offset:offset + count] = corrected[offset:offset + count]
                            offset += count
                        assert offset == len(expected)
                        actual = torch.from_numpy(target_archive[split + "_previous"])
                        assert torch.allclose(expected, actual, atol=1e-5, rtol=1e-6)
                audited_distillation_targets.add(targets_path)
        if ancestor.get("residual_left_training"):
            from neurodrive.models.city_residual_audit import audit_residual_training

            residual_camera = root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else active_checkpoint
            audit_residual_training(root, ancestor, residual_camera)
        if ancestor.get("residual_left_retention_training"):
            from neurodrive.models.city_residual_audit import audit_residual_retention_training

            residual_camera = root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else active_checkpoint
            audit_residual_retention_training(root, ancestor, residual_camera)
        if ancestor.get("left_pixel_retention_training"):
            from neurodrive.models.city_pixel_audit import audit_left_pixel_training

            pixel_camera = root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else active_checkpoint
            if pixel_camera not in audited_pixel_snapshots:
                audit_left_pixel_training(root, ancestor, pixel_camera)
                audited_pixel_snapshots.add(pixel_camera)
        if ancestor.get("all_continuous_training"):
            from neurodrive.models.city_continuous_audit import audit_all_continuous_training

            continuous_camera = root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else active_checkpoint
            if continuous_camera not in audited_continuous_snapshots:
                audit_all_continuous_training(root, ancestor, continuous_camera)
                audited_continuous_snapshots.add(continuous_camera)
        if ancestor.get("all_pixel_training"):
            from neurodrive.models.city_all_pixel_audit import audit_all_pixel_training

            all_pixel_camera = root / ancestor["camera_checkpoint"] if ancestor.get("camera_checkpoint") else active_checkpoint
            if all_pixel_camera not in audited_all_pixel_snapshots:
                audit_all_pixel_training(root, ancestor, all_pixel_camera)
                audited_all_pixel_snapshots.add(all_pixel_camera)
        categorical = ancestor.get("left_categorical_training", {})
        if categorical:
            old_protocol_path = root / categorical["feature_cache_protocol"]
            assert digest(old_protocol_path) == categorical["feature_cache_protocol_sha256"]
            old_protocol = read(old_protocol_path)
            old_cache_path = old_protocol_path.parent / "frozen-features.npz"
            assert digest(old_cache_path) == categorical["reused_feature_cache_sha256"]
            assert digest(root / old_protocol["initial_checkpoint"]) == categorical["source_cache_initial_checkpoint_sha256"]
            assert categorical["all_visual_encoder_tensors_identical"] is True
            assert categorical["forecast_inputs_at_runtime"] is False
            assert categorical["runtime_safe_set_projection"] is False
            assert categorical["validation_targets_not_used_for_gradient_updates"] is True
            assert categorical["candidate_speeds_kmh"] == [0, 6, 10, 14, 18]
            assert categorical["future_braking_contingencies"] is False
            cache_directory = (root / ancestor["camera_checkpoint"]).parent if ancestor.get("camera_checkpoint") else protocol_path.parent
            cache_path = cache_directory / "frozen-features.npz"
            assert digest(cache_directory / "risk-targets.npz") == categorical["risk_targets_sha256"]
            for source, expected in categorical["risk_source_samples_sha256"].items():
                assert digest(root / source) == expected
            if cache_path not in audited_left_class_targets:
                old = np.load(old_cache_path)
                current = np.load(cache_path)
                assert ancestor["episodes"][:len(old_protocol["episodes"])] == old_protocol["episodes"]
                new_entries = ancestor["episodes"][len(old_protocol["episodes"]):]
                teacher = traffic_model_from_saved(torch.load(root / ancestor["initial_checkpoint"], map_location="cpu", weights_only=True)).eval()
                cache_initial = torch.load(root / old_protocol["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
                assert all(torch.equal(value, cache_initial[key]) for key, value in teacher.state_dict().items() if key.startswith(("vision.", "left_vision.")))
                for split in ("train", "validation"):
                    count = len(old[split + "_features"])
                    assert np.array_equal(current[split + "_features"][:count], old[split + "_features"])
                    assert np.array_equal(current[split + "_commands"][:count], old[split + "_commands"])
                    risks, valid, _ = constant_command_risk_targets(new_entries, split)
                    assert np.array_equal(current[split + "_risks"][count:], risks)
                    assert np.array_equal(current[split + "_valid"][count:], valid)
                    assert not current[split + "_valid"][:count].any()
                    assert not current[split + "_risks"][:count].any()
                    expert = []
                    for entry in (e for e in new_entries if e["split"] == split):
                        rows = [json.loads(line) for line in (root / entry["episode"] / "samples.jsonl").read_text().splitlines()][:entry["retained_frames"]]
                        assert all(row.get("target_speed_label_kmh") is not None for row in rows)
                        expert.extend(row["target_speed_label_kmh"] / 18 for row in rows)
                    assert np.array_equal(current[split + "_expert_speed"][count:], np.asarray(expert, dtype=np.float32))
                    assert not current[split + "_expert_speed"][:count].any()
                    features = torch.from_numpy(current[split + "_features"])
                    commands = torch.from_numpy(current[split + "_commands"].astype(np.int64))
                    with torch.inference_mode():
                        previous = source_predictions(teacher, features, commands)
                    assert torch.allclose(previous, torch.from_numpy(current[split + "_previous"]), atol=1e-5, rtol=1e-6)
                    expected_new = torch.arange(len(features)) >= count
                    assert torch.equal(expected_new, torch.from_numpy(current[split + "_new"]))
                    classes, stop, corrected = class_targets(previous, torch.from_numpy(current[split + "_expert_speed"]), expected_new, torch.from_numpy(current[split + "_risks"]), torch.from_numpy(current[split + "_valid"]))
                    assert torch.equal(classes, torch.from_numpy(current[split + "_classes"]))
                    assert torch.allclose(stop, torch.from_numpy(current[split + "_stop"]), atol=1e-6)
                    assert torch.equal(corrected, torch.from_numpy(current[split + "_corrected"]))
                audited_left_class_targets.add(cache_path)
        if transfer:
            assert digest(root / transfer["base"]) == transfer["base_sha256"]
            assert (
                digest(root / transfer["forward_right_donor"])
                == transfer["forward_right_donor_sha256"]
            )
            assert transfer["identical_encoder_verified"] is True
            assert transfer["functional_head_equivalence_verified"] is True
        if retention.get("replay_teacher_checkpoint"):
            assert (
                digest(root / retention["replay_teacher_checkpoint"])
                == retention["replay_teacher_sha256"]
            )
        if retention.get("feature_cache_sha256"):
            cache_directory = (
                (root / ancestor["camera_checkpoint"]).parent
                if ancestor.get("camera_checkpoint")
                else protocol_path.parent
            )
            assert (
                digest(cache_directory / "frozen-features.npz")
                == retention["feature_cache_sha256"]
            )
        if retention.get("teacher_cache_sha256"):
            cache_directory = (
                (root / ancestor["camera_checkpoint"]).parent
                if ancestor.get("camera_checkpoint")
                else protocol_path.parent
            )
            assert digest(cache_directory / "replay-targets.npz") == retention["teacher_cache_sha256"]
        if auxiliary.get("weight", 0):
            auxiliary_directory = (
                (root / ancestor["camera_checkpoint"]).parent
                if ancestor.get("camera_checkpoint")
                else protocol_path.parent
            )
            assert (
                digest(auxiliary_directory / "occupancy-targets.npz") == auxiliary["targets_sha256"]
            )
            for source, expected in auxiliary["source_samples_sha256"].items():
                assert digest(root / source) == expected
        if risk_auxiliary.get("weight", 0):
            auxiliary_directory = (
                (root / ancestor["camera_checkpoint"]).parent
                if ancestor.get("camera_checkpoint") else protocol_path.parent
            )
            assert digest(auxiliary_directory / "risk-targets.npz") == risk_auxiliary["targets_sha256"]
            assert risk_auxiliary["navigation_input"] is False
            assert risk_auxiliary["candidate_speeds_kmh"] == [0, 6, 10, 14, 18]
            assert risk_auxiliary["validation_targets_not_used_for_gradient_updates"] is True
            for source, expected in risk_auxiliary["source_samples_sha256"].items():
                assert digest(root / source) == expected
        for source, expected in ancestor.get("source_sha256", {}).items():
            assert digest(protocol_path.parent / "source" / Path(source).name) == expected
        for episode in ancestor["episodes"]:
            if episode["split"] == "diagnostic_excluded":
                continue
            path = (root / episode["episode"]).resolve()
            if path in used_episodes:
                continue
            used_episodes.add(path)
            used_manifests.append(episode["manifest"])
            assert digest(path / "frames.npz") == episode["manifest"]["data_sha256"]
            if episode["manifest"].get("samples_sha256"):
                assert digest(path / "samples.jsonl") == episode["manifest"]["samples_sha256"]
            if episode["manifest"].get("source_samples_sha256"):
                original = root / episode["manifest"]["source_episode"]
                assert (
                    digest(original / "samples.jsonl")
                    == episode["manifest"]["source_samples_sha256"]
                )
                assert digest(original / "frames.npz") == episode["manifest"]["source_data_sha256"]
            geometry = path.parent / "geometry"
            if episode["manifest"].get("future_labeled_frames") and geometry.exists():
                for metadata in geometry.glob("*.json"):
                    if metadata in audited_geometry:
                        continue
                    record = read(metadata)
                    assert record["recorded_blocks_match"] is True
                    assert record["headless_episode_steps"] == 0
                    assert digest(metadata.with_suffix(".npz")) == record["geometry_sha256"]
                    audited_geometry.add(metadata)
            for source_name, expected in episode["manifest"].get("source_sha256", {}).items():
                assert digest(path / "source" / Path(source_name).name) == expected
        previous = ancestor.get("initial_checkpoint")
        if previous and ancestor.get("initial_checkpoint_sha256"):
            assert digest(root / previous) == ancestor["initial_checkpoint_sha256"]
        previous_protocol = ancestor.get("ancestor_protocol") or (
            str(Path(previous).parent / "protocol.json") if previous else None
        )
        if not previous_protocol:
            break
        active_checkpoint = (
            root / ancestor["camera_checkpoint"]
            if ancestor.get("route_checkpoint") and ancestor.get("camera_checkpoint")
            else root / previous if previous else None
        )
        protocol_path = root / previous_protocol
    development = read(root / acceptance["development_summary"])
    assert len(development) == len(frozen["plan"]["baseline_cases"]) + len(
        frozen["plan"]["regression_cases"]
    )
    assert development == frozen_development["cases"]
    for item in development + final["cases"]:
        assert read(base / item["run"] / "report.json") == item["report"]
    assert all(passed(item["report"], sha) for item in development)
    regression = read(base / acceptance["regression_run"] / "report.json")
    assert passed(regression, sha)
    assert (
        regression["navigation_commands"].get("left", 0) > 0
        and regression["navigation_commands"].get("right", 0) > 0
    )
    for item in final["cases"]:
        assert passed(item["report"], sha)
    protected = read(base / "protected-before.json")
    protected.update(read(root / "results/city-learning/protected-before.json"))
    changed = [name for name, old_sha in protected.items() if digest(root / name) != old_sha]
    assert not changed, changed
    rows = []
    for path in sorted(base.glob("*/report.json")):
        report = read(path)
        item = {"run": path.parent.name, "report": report}
        if path.with_name("interruption.json").exists():
            item["interruption"] = read(path.with_name("interruption.json"))
        video = path.with_name("run.mp4")
        if report["status"] == "complete" and video.exists():
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration:stream=codec_name,width,height,nb_frames",
                    "-of",
                    "json",
                    str(video),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], check=True
            )
            item.update(
                video_decoded=True,
                video_metadata=json.loads(probe.stdout),
                video_sha256=digest(video),
            )
        rows.append(item)
    selected = sorted(
        {item["run"] for item in final["cases"]}
        | {item["run"] for item in development}
        | {acceptance["regression_run"]}
        | {item["run"] for item in additional_checks}
    )
    decoded_runs = {item["run"] for item in rows if item.get("video_decoded")}
    assert set(selected) <= decoded_runs, "Every selected native drive needs a fully decoded MP4"
    torch.set_num_threads(4)
    route_model = RouteSteeringCNN().eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    camera_snapshot = torch.load(root / protocol["camera_checkpoint"], map_location="cpu", weights_only=True)
    camera_weights = camera_snapshot["state_dict"]
    route_weights = torch.load(root / protocol["route_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
    assert all(torch.equal(weights["traffic." + key], value) for key, value in camera_weights.items())
    assert not any("auxiliary" in key for key in camera_weights)
    assert all(torch.equal(weights["route." + key], value) for key, value in route_weights.items())
    selected_visual_delta = None
    if protocol.get("vision_frozen") is False:
        initial_camera = torch.load(root / protocol["initial_checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
        selected_visual_delta = max(
            float((value - initial_camera[key]).abs().max())
            for key, value in camera_weights.items()
            if key.startswith(("vision.", "left_vision."))
        )
        assert selected_visual_delta > 0
    route_model.load_state_dict(
        {key.removeprefix("route."): value for key, value in weights.items() if key.startswith("route.")}
    )
    control_audit = {"runs": selected, "steps": 0, "max_steering_error": 0.0, "max_tracker_error": 0.0}
    for run in selected:
        trajectory = [
            json.loads(line) for line in (base / run / "trajectory.jsonl").read_text().splitlines()
        ]
        points = torch.tensor(
            [row["local_planned_route_points"] for row in trajectory], dtype=torch.float32
        ) / 5
        with torch.inference_mode():
            steering = torch.cat([route_model(chunk) for chunk in points.split(512)]).tolist()
        for row, predicted_steering in zip(trajectory, steering, strict=True):
            assert row["raw_action"] == row["selected_action"]
            learned_target = (
                0.0
                if row["cnn_stop_probability"] >= 0.5
                else max(0.0, min(18.0, row["cnn_speed_head_kmh"]))
            )
            assert abs(learned_target - row["cnn_target_speed_kmh"]) < 1e-5
            expected = max(
                -1, min(1, 0.2 * (row["cnn_target_speed_kmh"] - row["speed_before_kmh"]))
            )
            tracker_error = abs(row["selected_action"][1] - expected)
            steering_error = abs(row["selected_action"][0] - predicted_steering)
            assert tracker_error < 1e-5
            assert steering_error < 1e-5
            control_audit["steps"] += 1
            control_audit["max_tracker_error"] = max(control_audit["max_tracker_error"], tracker_error)
            control_audit["max_steering_error"] = max(control_audit["max_steering_error"], steering_error)
    summary = {
        "selected_offline_validation": camera_snapshot.get("validation", {}),
        "acceptance": acceptance,
        "heldout": final,
        "additional_development_checks": additional_checks,
        "repeat_audit": repeat_audit,
        "attempts": rows,
        "protected_files_checked": len(protected),
        "protected_files_changed": changed,
        "source_and_dataset_hashes_verified": True,
        "audited_ancestor_protocols": [str(p.relative_to(root)) for p in sorted(audited_protocols)],
        "audited_left_class_target_caches": [str(p.relative_to(root)) for p in sorted(audited_left_class_targets)],
        "audited_distillation_target_caches": [str(p.relative_to(root)) for p in sorted(audited_distillation_targets)],
        "audited_recorded_future_geometry": [
            str(p.relative_to(root)) for p in sorted(audited_geometry)
        ],
        "selected_speed_trackers_recomputed": True,
        "selected_route_cnn_controls_recomputed": True,
        "selected_controls_equal_applied_controls": True,
        "selected_speed_targets_match_learned_heads": True,
        "exported_component_weights_verified": True,
        "selected_visual_max_weight_change": selected_visual_delta,
        "selected_control_audit": control_audit,
        "navigation_aided": True,
        "architecture": protocol["architecture"],
        "runtime_stop_classifier": protocol["preprocessing"].get("learned_stop_head", False),
        "scenario_generation": frozen["plan"].get(
            "scenario_generation", {"ensure_clear_spawn": False}
        ),
    }
    collections = []
    seen_episodes = set()
    for path in sorted((root / "data/city-learning").glob("generalization*/*/episode.json")):
        resolved = path.resolve()
        if resolved in seen_episodes:
            continue
        seen_episodes.add(resolved)
        manifest = read(path)
        collections.append(
            {
                "episode": str(path.parent.relative_to(root)),
                "manifest": manifest,
                "used_in_selected_model": path.parent.resolve() in used_episodes,
            }
        )
    summary["collection_attempts"] = collections
    (base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    baseline = read(base / "baseline.json")
    before = sum(bool(r["report"].get("arrived")) for r in baseline)
    cards = ""
    for i, item in enumerate(final["cases"], 1):
        run = item["run"]
        r = item["report"]
        case = item["case"]
        poster = "view-0100.png" if (base / run / "view-0100.png").exists() else "view-0000.png"
        cards += f'<section><div class="tag">UNTOUCHED CASE {i}</div><h2>{html.escape(r["config"]["name"])}</h2><p>{html.escape(case["map"])} · map seed {case["map_seed"]} · traffic seed {case["traffic_seed"]}. Neither layout nor traffic seed appears in fitting or validation.</p><p><strong>Arrived</strong> · {r["simulation_seconds"]:.1f} s simulated · {r["observed_path_distance_m"]:.1f} m · {r["max_moving_traffic"]} moving NPCs at peak · {r["braking_decisions"]} braking decisions · no collision or road departure.</p><video controls preload="metadata" poster="{run}/{poster}" src="{run}/run.mp4"></video><p><a href="{run}/report.json">Measurements</a> · <a href="{run}/trajectory.jsonl">Every applied action</a></p></section>'
    development_table = ""
    for item in development:
        r = item["report"]
        instructions = ", ".join(
            turn for turn in ("left", "right") if r["navigation_commands"].get(turn, 0)
        ) or "straight"
        development_table += f'<tr><td>{html.escape(r["config"]["name"])}</td><td>{html.escape(r["config"]["map"])}/{r["config"]["seed"]}</td><td>{r["traffic_seed"]}</td><td>Arrived · {r["simulation_seconds"]:.1f} s</td><td>{r["max_moving_traffic"]}</td><td>{instructions}</td><td><a href="{item["run"]}/report.json">Report</a></td></tr>'
    table = ""
    for item in rows:
        name = item["run"]
        r = item["report"]
        phase = (
            "Entry-point diagnostic with a shortened step cap"
            if "smoke" in name
            else "Teacher reference (not a CNN)"
            if r.get("controller") in {"expert", "pursuit-reference"}
            else "Frozen baseline"
            if name.startswith("baseline")
            else "Opened reserved-suite attempt"
            if "holdout" in name
            else "Development / verification"
        )
        progress = (
            f"{100 * r['final_route_completion']:.2f}%"
            if r.get("final_route_completion") is not None
            else "—"
        )
        outcome = "interrupted" if item.get("interruption") else r.get("outcome", r["status"])
        table += f'<tr><td><a href="{html.escape(name)}/report.json">{html.escape(name)}</a></td><td>{phase}</td><td>{html.escape(str(outcome))}</td><td>{progress}</td><td>{r.get("max_moving_traffic", "—")}</td></tr>'
    model_relative = checkpoint.relative_to(base).as_posix()
    training = read(checkpoint.parent / "training.json")
    route_protocol = protocol.get("route_training_protocol", {})
    multiview = protocol.get("camera_views") == ["front", "left", "right"]
    camera_description = (
        "synchronized front, left and right mounted RGB views, each at t−2 s, t−1 s, t−0.4 s, t−0.2 s and t; the side views face 60 degrees left and right with 90-degree horizontal fields of view"
        if multiview
        else "front RGB frames at t−2 s, t−1 s, t−0.4 s, t−0.2 s and t"
    )
    stop_description = (
        "A learned CNN stop probability can set the desired speed to zero. This is part of the network prediction, without a privileged braking override."
        if protocol["preprocessing"].get("learned_stop_head", False)
        else "The camera speed regressor can learn a zero-speed target."
    )
    route_description = html.escape(protocol.get("route_lane_preference", "initial lane"))
    traffic_context = (
        ", measured speed, a turn instruction, and navigation history"
        if protocol.get("traffic_navigation_used", True)
        else ", measured speed, and a turn instruction. Its navigation-history weights are fixed at zero"
    )
    label_description = (
        "This model’s training ancestry also uses recorded NPC positions up to four seconds after each training observation to label hypothetical desired-speed choices. These future values are supervision only: the CNN receives only the declared observation inputs, never future or NPC-state inputs. The hypothetical controls were not executed in those source recordings; NPC futures are fixed to recorded behavior. The last four seconds are not future-labeled; each stage records whether remaining targets come from the original reference or a fixed ancestor CNN. Failed-source terminal prefixes remain excluded."
        if any(
            manifest.get("training_mode") == "offline_future_traffic_labels"
            for manifest in used_manifests
        )
        else "Traffic forecasts and privileged simulator state supply training labels only."
    )
    if any(
        read(path).get("training_only_occupancy_auxiliary", {}).get("weight", 0)
        for path in audited_protocols
    ):
        label_description += " A training-only auxiliary visual task also predicts approximate nearby-vehicle angular occupancy from current recorded poses. These labels do not model full occlusion or vertical visibility. The auxiliary head is discarded from the exported driving checkpoint; no vehicle coordinates enter inference."
    if any(
        read(path).get("training_only_occupancy_auxiliary", {}).get("motion_supervision", False)
        for path in audited_protocols
    ):
        label_description += " Current relative radial/tangential velocity also supplies a training-only visual task, normalized by 15 m/s with ego velocity approximated from heading and speed. This is not exact optical flow or recorded future supervision. Both auxiliary outputs are discarded from the exported controller."
    if any(read(path).get("training_only_risk_auxiliary", {}).get("weight", 0) for path in audited_protocols):
        label_description += " A training-only auxiliary task also predicts forecast collision labels for constant commands of 0, 6, 10, 14 and 18 km/h. This auxiliary receives visual history features, speed and turn instruction, without navigation, world-state or future inputs. Its labels describe calibrated four-second source forecasts, not measured outcomes of unexecuted counterfactual controls. The auxiliary head is discarded from the exported checkpoint; it supplies no runtime forecast or braking override."
    if any(read(path).get("training_only_risk_auxiliary", {}).get("safe_choice_loss_weight", 0) for path in audited_protocols):
        label_description += " An additional training loss moves the actor's native desired-speed output toward the nearest command forecast safe when the five forecasts distinguish safe and unsafe choices. This can require acceleration when stopping is forecast unsafe. It does not project actions onto a safe set at runtime; evaluation still uses only the CNN's learned speed and stop outputs."
    if any(read(path).get("retention") for path in audited_protocols):
        label_description += " Earlier traffic-head adaptation froze its visual encoder. Older recordings use fixed outputs from the initial CNN for behavior retention, while new correction recordings use expert targets. Cached targets/features and the initial CNN are training resources only; the exported controller is one CNN and has no runtime teacher. Validation caches never supply gradient updates."
    if any(read(path).get("vision_frozen") is False for path in audited_protocols):
        label_description += " The training ancestry includes visual fine-tuning of the RGB encoder and traffic heads, and separate head adaptation with a fixed encoder. An earlier stage moderates replay turn-speed targets to 10 km/h; new correction references use a 10 km/h turn preference. This is training supervision: the runtime maximum remains 18 km/h, and no turn-speed rule overrides the CNN."
    if any(m.get("derived_training_prefix") for m in used_manifests):
        label_description += " An earlier stage used one explicitly bounded failed-rollout training prefix ending fourteen simulated seconds before the source collision. Its original crash outcome remains recorded; it is never a route pass. Within this prefix, expert targets are used only where the teacher forecasts a safe candidate. Other observations retain fixed ancestor-CNN targets, with every history timestep preserved. Images and sample rows were checked against the original prefix."
    if protocol.get("retention", {}).get("replay_teacher_checkpoint"):
        label_description += " The latest fit identifies its fixed replay teacher by checkpoint path and SHA-256 in the protocol. This teacher is a training resource only; the final controller contains one exported model."
    if acceptance.get("candidate_selection"):
        label_description += " " + html.escape(acceptance["candidate_selection"])
    if any(
        read(path).get("traffic_navigation_used") and read(path).get("retention")
        for path in audited_protocols
    ):
        label_description += " The contextual traffic head additionally receives the existing causal navigation history, encoded from current and past route observations. The latest correction labels compare constant speed commands rather than assuming a later brake. In recorded-future training sets, states without a forecast-safe candidate, including unlabeled terminal states, use fixed ancestor-CNN targets. Recorded NPC futures remain fixed to the source behavior; hypothetical controls were not executed in those recordings."
    if protocol.get("maneuver_transfer"):
        label_description += " The exported model retains the newly fitted left-turn head and the earlier fitted straight/right heads, all within one byte-identical visual feature space. The existing turn instruction selects its maneuver head. This preparation adds no gradient updates; both encoder identity and per-head output equivalence were checked. Every reported qualifying drive uses the same resulting checkpoint."
    if protocol.get("trainable_maneuvers") == ["left"]:
        label_description += " The latest fit updates only the left-turn traffic head using declared corrections and fixed source-CNN replay targets. Both visual encoders and forward/right heads remain unchanged. Any replay sampling exclusions are recorded in the protocol and remove no native driving case. The same exported checkpoint must pass every development and reserved case."
    if protocol.get("trainable_maneuvers") == ["forward"]:
        label_description += " The latest fit updates only the forward traffic head using completed constant-command corrections and a declared fixed ancestor for replay targets, while preserving the visual encoders and left/right heads exactly. Teacher outputs are training targets only. All thirteen development cases and the fresh reserved suite must pass with the same exported checkpoint."
    if protocol.get("retention", {}).get("excluded_replay_routes"):
        label_description += " The latest fit excludes explicitly declared failed-policy replay routes from training sampling while retaining their new expert corrections. Source recordings and outcomes remain intact, and no required native driving test is removed."
    if protocol.get("independent_visual_branches"):
        label_description += " The final architecture gives left instructions a separate trained visual encoder and head, while retaining the earlier trained encoder and forward/right heads. Each encoder shares its weights across the three mounted views. The existing turn instruction selects the learned function; no route ID, traffic seed or external donor checkpoint is used at runtime. Navigation channels are ignored by forward/right and used by left. This assembly performs zero new gradient updates. Exact source-tensor identity and functional output equivalence were checked before every required driving case was rerun with this single checkpoint."
    if protocol.get("architecture") == "ManeuverVisionCityCNN" and not (protocol.get("independent_visual_branches") or protocol.get("frozen_forward_restore")):
        label_description += " The model retains separate learned visual encoders for left versus forward/right instructions. The latest adaptation trains only the forward/right heads on new Canal constant-command corrections with fixed initial-CNN replay targets; both visual encoders and the complete left branch remain unchanged. Navigation is ignored by forward/right and used by left. One exported checkpoint controls every qualifying drive."
    if protocol.get("architecture") in {"ContextManeuverVisionCityCNN", "WideContextManeuverVisionCityCNN"}:
        label_description += " The forward head now also learns from the existing causal navigation context, alongside its retained RGB encoder. Its navigation weights started at zero, preserving the source function before fitting. Completed corrections from both opened layout62 and Canal train this head; the independent left visual function and trained right head remain fixed. Right ignores navigation history, while forward and left use it. There is no route ID, traffic seed or new sensor modality in this input."
    if protocol.get("frozen_forward_restore"):
        label_description += " The latest source fit trained forward/right heads for 80 epochs on new Canal constant-command references and fixed initial-CNN replay. After a measured forward-driving regression, the final preparation restored the exact earlier forward head while retaining the newly trained right head and the unchanged visual encoders/left branch. It adds zero gradient updates. Source-tensor identity and per-command functional equivalence were verified; every qualifying drive then used this single exported checkpoint. Only the existing turn instruction selects a branch. Forward/right ignore navigation history; left uses its causal navigation input."
    if protocol.get("policy_distillation"):
        label_description += " The latest fit distills two fixed CNN functions whose source checkpoints have recorded unassisted arrivals on opened city62 and Canal. Default source-CNN targets preserve earlier forward behavior; explicitly declared Canal recording sets use the correction CNN's outputs. A 128-unit contextual forward head adds capacity and starts with exactly the retained source function, before learning from both target sets. Both visual encoders and left/right heads remain fixed. Existing RGB feature caches are reused only after every encoder tensor matches; target caches are independently recomputed from the declared source CNNs. This fit uses no raw expert action labels and adds no camera observations. The teacher assignment exists only in fitting metadata: runtime loads one CNN, without route ID, traffic seed or donor checkpoint selection. Source arrivals never count as this candidate's qualifying drives."
    if protocol.get("left_categorical_training"):
        label_description += " The left actor predicts five learned speed categories: 0, 6, 10, 14 and 18 km/h, plus a learned stop logit. Its 128-unit head is initialized from the source CNN's speed/stop functions and then trained with classification labels. Completed city71 corrections supply calibrated four-second constant-command forecast labels; a training-only safe-set objective discourages forecast-unsafe categorical choices, including an unsafe stop. Rows with no forecast-safe choice retain fixed source-CNN targets. Other observations distill the initial CNN's nearest desired-speed class and soft stop target. Runtime uses the CNN's categorical argmax and learned stop gate, without forecasts, world-state inputs or safe-set projection. Forward/right keep their trained continuous heads; both RGB encoders stay fixed. Both encoders were checked before old feature caches were reused; only the new recordings required feature extraction. All required drives are retested with the new exported checkpoint."
    if protocol.get("residual_left_training"):
        label_description += " The latest fit freezes both RGB encoders and every continuous maneuver head. A small learned left correction gate chooses either the original continuous prediction or a learned target of 0, 6, 10, 14 or 18 km/h. Its inputs are the existing camera/navigation features and original CNN outputs. Only recorded, executed training interventions with a desired-speed change over 0.5 km/h supply new correction labels; other observations train retention of the original actor. Forecasts are not used in this fit or at runtime. The initial complete function and every final frozen source tensor were checked, and correction targets were recomputed from the hashed raw records. The source CNN's earlier passes do not qualify this candidate: every required drive is retested with its exported checkpoint."
    if protocol.get("residual_left_retention_training"):
        label_description += " The latest fit continues only the learned left correction gate from a source candidate that completed twelve development cases but failed the original-route regression. Both RGB encoders and all continuous maneuver heads remain frozen. The gate chooses either the original continuous prediction or 0, 6, 10, 14 or 18 km/h from existing features and original CNN outputs. Soft source-gate probabilities supply replay targets; new executed crossing interventions with a desired-speed change over 0.5 km/h override those targets. No forecasts enter this loss or runtime. Replay logits and raw intervention labels were independently recomputed. The failed regression is tested first from this round onward; all thirteen unchanged development cases and the three untouched final cases must pass with this exported checkpoint. Source-model arrivals never qualify it."
        method = protocol["residual_left_retention_training"]
        if method.get("new_references_keep_CNN_steering"):
            label_description += " New references keep CNN steering active at every step and permit training assistance only for speed. Replay-source assignment is declared per recording group during fitting, with no donor selection at runtime. The teacher uses privileged forecasts to choose collection commands; forecast tensors are absent from the learned controller and optimization inputs. Corrected stops receive threefold extra loss weight, and checkpoint selection explicitly counts missed stops."
        offline = camera_snapshot.get("validation", {})
        if "missed_stop_rate" in offline:
            count = offline["validation_stop_corrections"]
            missed = round(count * offline["missed_stop_rate"])
            label_description += f" The selected snapshot still missed {missed} of {count} stop labels on recorded traffic-validation observations. This is disagreement with the training reference on its recorded states, separate from the closed-loop driving trials. It remains a material limitation; the finite native passes do not establish general traffic reliability."
    if protocol.get("left_pixel_retention_training"):
        label_description += " The latest fit updates the left-turn RGB encoder and learned correction gate from actual synchronized image histories. The forward/right RGB encoder, all original maneuver-head weights, and the steering CNN stay fixed. Replay preserves earlier gate probabilities and continuous source predictions while executed correction labels supply the new targets. A training-only stop classifier receives RGB features and measured speed without navigation; it shapes visual features and is absent from the exported controller. Uint8 camera caches stream the full histories, with the native crop, resize, channel order and float16 normalization roundtrip. Cache hashes, resized raw-image samples and initial-encoder input probes were verified. Every required native drive is rerun with the resulting checkpoint."
        offline = camera_snapshot.get("validation", {})
        if "missed_stop_rate" in offline:
            count = offline["validation_stop_corrections"]
            missed = round(count * offline["missed_stop_rate"])
            label_description += f" The selected snapshot missed {missed} of {count} stop labels on recorded traffic-validation states. These reference-disagreement measurements remain a limitation; the finite native trials do not establish general traffic reliability."
    if protocol.get("all_continuous_training") or protocol.get("all_pixel_training"):
        label_description += " The traffic actor has continuous speed/stop heads for forward, left and right instructions, without a categorical correction gate. Complete source-controller outputs supply replay targets for the matching maneuver, and executed corrections override those targets across all three maneuvers. Source assignment exists only in fitting metadata. Validation supplies no gradients; selection scores every maneuver and all recorded stop targets. The route steering CNN stays fixed."
        if protocol.get("all_pixel_training"):
            label_description += " The latest fit updates both RGB encoders and all three traffic heads from synchronized camera histories. A class-balanced auxiliary stop classifier receives RGB, measured speed and turn, without navigation. It shapes visual features during fitting and is discarded from the exported driver. The full uint8 image cache is streamed using the native crop, resize, view/history order and float16 normalization roundtrip. Every cache hash, sampled resized image and initial-encoder input contract was independently checked."
        else:
            label_description += " The latest fit updates all three traffic heads while both RGB encoders remain fixed. Cached embeddings were reused only after encoder identity and recording provenance were checked."
        label_description += f" All {len(development)} development cases and the three reserved final cases require native arrivals with this same exported checkpoint. No source-model arrival counts toward qualification."
        offline = camera_snapshot.get("validation", {})
        if "missed_stop_rate" in offline:
            count = offline["validation_stop_targets"]
            missed = round(count * offline["missed_stop_rate"])
            label_description += f" On recorded traffic-validation states, the selected snapshot missed {missed} of {count} stop targets. This is reference disagreement on recorded observations, separate from the native drive outcomes, and limits any claim of general traffic reliability."
    camera_training_summary = (
        f'{protocol["sample_counts"]["train"]:,} training frames · {protocol["sample_counts"]["validation"]:,} validation frames'
    )
    if protocol.get("independent_visual_branches"):
        counts = protocol["source_fit_sample_counts"]
        camera_training_summary = (
            f'Latest left-source fit: {counts["left"]["train"]:,} training / {counts["left"]["validation"]:,} validation frames. '
            f'Retained forward/right-source fit: {counts["retained_forward_right"]["train"]:,} training / {counts["retained_forward_right"]["validation"]:,} validation frames. '
            'The assembly adds no training observations or optimizer updates'
        )
    if protocol.get("frozen_forward_restore"):
        camera_training_summary = "Source head fit: " + camera_training_summary + ". Latest assembly: zero new observations or gradient updates"
    scenario_description = (
        'These results use the declared valid-start generation rule. Before the first controller observation only, an NPC physically touching or penetrating the ego body is moved to the nearest free 10-metre slot on the same lane. Every NPC, vehicle type, normal policy and speed is retained; the ego is unchanged. No safety halo or later driving intervention is applied. The native gate checks that the initial population is unchanged and ego overlap is clear. The original raw suite remains recorded separately: one arrival, one genuine intersection miss and one overlapping-reset collision. Zero throttle and maximum braking both collided on that raw reset. <a href="raw-reset63-audit/audit.json">Raw reset audit</a> · <a href="valid-reset63-audit/audit.json">Corrected reset audit</a>.'
        if frozen["plan"].get("scenario_generation", {}).get("ensure_clear_spawn")
        else "This suite uses the original raw simulator spawn protocol."
    )
    if frozen["plan"].get("previous_final_suite_v2"):
        scenario_description += ' A later reserved suite produced two arrivals and one crossing collision. All three cases were then moved to development, and the new final suite was declared before further fitting. <a href="holdout-retention2-epoch60-summary.json">Preserved earlier final outcomes</a>.'
    reproduce_config = final["cases"][0].get("config") or frozen["plan"]["reserved_final"][0].get(
        "config"
    )
    if not reproduce_config:
        reproduce_config = "config/city-generalization/reserved-1.json"
    collection_table = "".join(
        f"<tr><td>{html.escape(c['episode'])}</td><td>{'Recorded-future labels; hypothetical controls not executed' if c['manifest'].get('training_mode') == 'offline_future_traffic_labels' else 'Recorded reference annotations'}</td><td>{html.escape(c['manifest'].get('outcome', c['manifest']['status']))}</td><td>{c['manifest'].get('frames', 0)}</td><td>{'Yes (eligible prefix or complete episode)' if c['used_in_selected_model'] else 'No'}</td></tr>"
        for c in collections
    )
    additional_note = ""
    if additional_checks:
        additional_note = "<p>Additional opened-case repeat checks also passed with this checkpoint: " + ", ".join(
            f'<a href="{item["run"]}/report.json">{html.escape(item["report"]["config"]["name"])}</a>'
            for item in additional_checks
        ) + ". These repeats are separate from the untouched suite.</p>"
    if repeat_audit:
        times = " and ".join(f"{seconds:.1f}" for seconds in repeat_audit["simulation_seconds"])
        additional_note += f'<p>Two seeded case72 runs arrived in {times} simulated seconds with different trajectories. <a href="{html.escape(Path(acceptance["repeat_audit"]).name)}">Measured repeat audit</a>. Seeded reruns can follow different trajectories.</p>'
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroDrive / New city routes</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#091320;color:#e7eef8;font:17px/1.65 system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:50px 26px}}h1{{font-size:clamp(42px,7vw,72px);line-height:1.08;letter-spacing:-.04em}}h2{{font-size:28px;margin:8px 0}}p{{color:#b7c7dc}}a,strong,.tag{{color:#55e0bd}}a{{text-underline-offset:4px}}.tag{{font-size:13px;letter-spacing:.13em}}section,.note,.metric{{background:#102034;border:1px solid #2a4059;border-radius:14px;padding:24px}}section{{margin-top:30px}}.note{{border-left:4px solid #dfb863}}.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:30px 0}}.metric b{{display:block;color:#55e0bd;font-size:36px}}video{{width:100%;border-radius:10px}}table{{width:100%;border-collapse:collapse;font-size:13px}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #2a4059}}.scroll,pre{{overflow:auto}}details>summary{{cursor:pointer;color:#55e0bd;font-weight:650}}pre{{background:#06101c;padding:18px;border-radius:10px;font-size:13px;color:#e7c983}}@media(max-width:650px){{main{{padding:25px 15px}}.metrics{{grid-template-columns:1fr}}}}</style>
<main><div class="tag">NEURODRIVE / GENERALIZATION EXPERIMENT</div><h1>New streets.<br>New traffic.<br>A tested CNN.</h1><p>The frozen known-route CNN completed {before}/{len(baseline)} first raw-scene generalization tests. Two learned CNN branches now control the car: a route CNN for steering and a temporal camera CNN for traffic speed. Their fitting includes diverse layouts, traffic, recovery states and training-only yield labels. The planned-lane input uses the simulator map and ego pose; this is not camera-only generalization. The cases below were declared before this model’s latest preparation and excluded from every fitting ancestor; they opened only after the candidate was frozen.</p>
<div class="metrics"><div class="metric"><b>{len(development)}/{len(development)}</b>Opened development arrivals with one frozen checkpoint</div><div class="metric"><b>{len(final["cases"])}/{len(final["cases"])}</b>Arrivals on the new untouched route/traffic suite</div><div class="metric"><b>0</b>Ego expert interventions during evaluation</div></div>
<p class="note">These are finite simulation results on the declared suite. They do not establish universal city-driving reliability or real-vehicle performance. Every attempted outcome remains visible. Moving NPCs use their normal simulator drivers.</p><p class="note">{scenario_description}</p>{cards}
<section><h2>What the CNN sees and controls</h2><img style="width:100%;height:auto;border-radius:12px" src="model-inputs.svg" alt="Learned controller architecture with training-only teachers separated from inference"><p>The Conv1D route CNN sees five planned lane-center points at 3, 5, 8, 12 and 20 metres in ego coordinates. It learns steering from synthetic smooth-path examples. Its route-lane preference is {route_description}. The Conv2D traffic CNN sees {camera_description}{traffic_context}. It selects desired speed; the proportional tracker applies throttle/brake. No NPC state, lidar, geometric steering formula, expert action, collision forecast or emergency override enters the learned driving controller. Reset scene generation is described separately above. {stop_description}</p><p>{camera_training_summary} · {training["parameters"]:,} total parameters. The route branch used {route_protocol.get("train_samples", 0):,} synthetic training paths and {route_protocol.get("validation_samples", 0):,} separate validation paths on CPU; camera checkpoint preparation used {html.escape(protocol.get("training_device", "mps"))}. These are overlapping camera fine-tuning counts, not a sum of unique frames across ancestors.</p><p>{label_description}</p><p>The privileged yield teacher supplies training labels only. Teacher completions are not CNN passes. Failed training episodes retain their outcomes; earlier labeled prefixes may be used with the terminal four seconds excluded. Camera checkpoint selection also measures stopped-target error on valid traffic-validation episodes. The route branch uses separately generated validation geometry. Final capability is judged by driving, not those offline scores.</p><p>The original known-city traffic route also passed a fresh regression run: <a href="{acceptance["regression_run"]}/report.json">recorded measurements</a>.</p></section>
<section><h2>Every required development drive</h2><p>These {len(development)} opened cases may contribute training data. They are separate from the fresh reserved suite above. Every row uses frozen checkpoint <code>{sha[:12]}</code>, with zero collision, road departure, ego expert or emergency override.</p><div class="scroll"><table><tr><th>Route</th><th>Layout/seed</th><th>Traffic seed</th><th>Native outcome</th><th>Moving NPCs</th><th>Instructions</th><th>Evidence</th></tr>{development_table}</table></div></section>
<section><h2>Every driving attempt</h2><details><summary>All {len(rows)} recorded driving attempts, including failures</summary><div class="scroll"><table><tr><th>Run</th><th>Phase</th><th>Outcome</th><th>Native progress</th><th>Moving NPCs</th></tr>{table}</table></div></details><p>Native arrival occurs near 98% route progress at the destination boundary. Development successes are separate from untouched-suite results.</p>{additional_note}</section>
<section><h2>Training references and unused diagnostics</h2><p>Reference completions are never CNN passes. Failed references, interrupted fits and discarded stop-classifier experiments are retained. Listed membership means a recording appears in the selected checkpoint’s fitting ancestry; per-stage target masks and zero sampling weights are recorded in those protocols. Relabeled sets reuse source observations, and frame counts are not additive.</p><details><summary>All {len(collections)} recorded teaching attempts</summary><div class="scroll"><table><tr><th>Episode</th><th>Supervision</th><th>Recorded behavior outcome</th><th>Frames</th><th>In selected fitting ancestry</th></tr>{collection_table}</table></div></details></section>
<section><h2>Reproduce a drive</h2><pre>cd "{html.escape(str(root))}"

.venv-ml/bin/python -m neurodrive.simulator.city \\
  --config {html.escape(reproduce_config)} \\
  --controller city-cnn --checkpoint {acceptance["checkpoint"]} \\
  --traffic-seed {final["cases"][0]["case"]["traffic_seed"]} --light-traffic \\
  --output results/city-learning/generalization-v1/my-city-run</pre><p><a href="{model_relative}">Trained checkpoint</a> · <a href="summary.json">Full evidence and video audit</a> · <a href="../../../docs/city_generalization.md">Method and limits</a></p><p>{len(protected)} prior files verified unchanged. Model source and corpus hashes checked. Every completed experiment video fully decoded; selected CNN steering and speed-tracking controls independently recomputed.</p><p>Actual simulator rendering at 2× simulation playback, plus a two-second final hold. Fictional procedural cities, unsignalized intersections, visual-only buildings, no pedestrians.</p></section></main></html>'''
    (base / "index.html").write_text(content)
    print(
        json.dumps(
            {
                "attempts": len(rows),
                "protected": len(protected),
                "heldout_passes": len(final["cases"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
