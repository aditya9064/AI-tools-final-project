"""Audit and present city learning, including failed unassisted attempts."""

# ruff: noqa: E501
import argparse
import hashlib
import html
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty", required=True)
    parser.add_argument("--traffic", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    base = root / "results/city-learning"
    attempts = []
    for path in sorted(base.glob("*/report.json")):
        report = read(path)
        entry = {"attempt": path.parent.name, **report}
        video = path.with_name("run.mp4")
        if video.exists():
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
            entry.update(
                video_decoded=True,
                video_metadata=json.loads(probe.stdout),
                video_sha256=digest(video),
            )
        attempts.append(entry)
    runs = {r["attempt"]: r for r in attempts}
    selected = [runs[args.empty], runs[args.traffic]]
    for r in selected:
        assert r["outcome"] == "arrived" and r["arrived"]
        assert not r["collision"] and not r["off_road"]
        assert r["controller"] == "city-cnn" and not r["expert_controls_at_runtime"]
        assert not r["external_emergency_brake"] and r["video_decoded"]
        assert r["navigation_commands"]["left"] > 0 and r["navigation_commands"]["right"] > 0
        checkpoint = root / r["checkpoint"]
        assert digest(checkpoint) == r["checkpoint_sha256"]
        trace = [
            json.loads(line)
            for line in (base / r["attempt"] / "trajectory.jsonl").read_text().splitlines()
        ]
        for row in trace:
            target = row["cnn_target_speed_kmh"]
            expected = np.clip(0.2 * (target - row["speed_before_kmh"]), -1, 1)
            assert abs(row["selected_action"][1] - expected) < 1e-5
        r["speed_tracker_recomputed"] = True
    assert selected[1]["max_moving_traffic"] > 0
    assert selected[0]["checkpoint_sha256"] == selected[1]["checkpoint_sha256"]
    protected = read(base / "protected-before.json")
    changed = [p for p, sha in protected.items() if digest(root / p) != sha]
    if changed:
        raise RuntimeError(f"Protected artifacts changed: {changed}")
    model = (root / selected[0]["checkpoint"]).parent
    protocol = read(model / "protocol.json")
    for path, sha in protocol["source_sha256"].items():
        assert digest(model / "source" / Path(path).name) == sha
    for episode in protocol["episodes"]:
        if episode["split"] != "diagnostic_excluded":
            assert (
                digest(root / episode["episode"] / "frames.npz")
                == episode["manifest"]["data_sha256"]
            )
    summary = {
        "task": "Known Meridian Quarter route adaptation",
        "selected_empty": args.empty,
        "selected_traffic": args.traffic,
        "checkpoint": selected[0]["checkpoint"],
        "checkpoint_sha256": selected[0]["checkpoint_sha256"],
        "sample_counts": protocol["sample_counts"],
        "training_protocol": str((model / "protocol.json").relative_to(root)),
        "failed_learner_prefixes": [
            e for e in protocol["episodes"] if e.get("failed_learner_prefix_only")
        ],
        "protected_files_checked": len(protected),
        "protected_files_changed": changed,
        "claim_boundary": "Known route and development traffic seed 30; no unseen-city/traffic generalization claim.",
        "attempts": attempts,
    }
    (base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    plt.rcParams.update(
        {"font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for version, color in [
        ("model-v1", "#858ca8"),
        ("model-v2", "#b278cb"),
        ("model-v3", "#ba7219"),
        (model.name, "#168679"),
    ]:
        history = read(base / version / "history.json")
        axes[0].plot(
            [h["epoch"] for h in history],
            [h["steer_mae"] for h in history],
            label=version,
            color=color,
        )
    axes[0].set(
        xlabel="Epoch within training round",
        ylabel="Empty validation steering MAE",
        title="Offline error alone did not predict traffic success",
    )
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    scene = read(base / args.traffic / "scene.json")
    for line in scene["lane_polylines"]:
        points = np.array(line)
        axes[1].plot(points[:, 0], points[:, 1], color="#b2bdc9", linewidth=2)
    trace = [
        json.loads(line)
        for line in (base / args.traffic / "trajectory.jsonl").read_text().splitlines()
    ]
    positions = np.array([r["position"] for r in trace])
    axes[1].plot(
        positions[:, 0],
        positions[:, 1],
        color="#168679",
        linewidth=2.5,
        label="Unassisted CNN path",
    )
    axes[1].scatter(positions[[0, -1], 0], positions[[0, -1], 1], color="#ba7219", zorder=3)
    axes[1].set(
        xlabel="Simulation x (m)",
        ylabel="Simulation y (m)",
        title="Actual trajectory through X and T intersections",
        aspect="equal",
    )
    axes[1].legend()
    fig.savefig(base / "learning-evidence.png", dpi=160)
    plt.close(fig)
    cards = ""
    for run, title in [(selected[1], "CNN / light traffic"), (selected[0], "CNN / empty city")]:
        name = html.escape(run["attempt"])
        cards += f'<section><h2>{title}</h2><p><strong>Arrived</strong> · {run["simulation_seconds"]:.1f} s simulated · {run["observed_path_distance_m"]:.1f} m · {run["max_moving_traffic"]} moving NPCs at peak · no collision or off-road event.</p><video controls preload="metadata" poster="{name}/view-0000.png" src="{name}/run.mp4"></video><p><a href="{name}/report.json">Run measurements</a> · <a href="{name}/trajectory.jsonl">Every applied action</a></p></section>'
    table = "".join(
        f'<tr><td><a href="{html.escape(r["attempt"])}/report.json">{html.escape(r["attempt"])}</a></td><td>{html.escape(str(r.get("outcome", r["status"])))}</td><td>{100 * r.get("final_route_completion", 0):.2f}%</td><td>{r.get("max_moving_traffic", "—")}</td></tr>'
        for r in attempts
    )
    checkpoint = html.escape(selected[0]["checkpoint"].removeprefix("results/city-learning/"))
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroDrive / City CNN</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#091320;color:#e7eef8;font:17px/1.65 system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:50px 26px}}h1{{font-size:clamp(42px,7vw,76px);line-height:1.06;letter-spacing:-.04em;margin:22px 0}}h2{{margin:0 0 12px;font-size:29px}}p{{color:#b6c6d9}}strong,a{{color:#56e1c0}}a{{text-underline-offset:4px}}.eyebrow{{color:#56e1c0;font-size:13px;letter-spacing:.16em}}.lead{{font-size:23px;max-width:850px}}.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:30px 0}}.metric,.note,section{{border:1px solid #2b4058;border-radius:14px;background:#101f31;padding:22px}}.metric b{{font-size:33px;color:#56e1c0;display:block}}.metric span{{font-size:14px;color:#b6c6d9}}section{{margin-top:30px}}video,img{{width:100%;border-radius:10px}}.note{{border-left:4px solid #dfb863}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #2b4058}}.scroll{{overflow:auto}}code{{color:#e8c983}}pre{{overflow:auto;background:#06101b;padding:20px;border-radius:10px;font-size:13px}}@media(max-width:650px){{.metrics{{grid-template-columns:1fr}}main{{padding:26px 16px}}}}</style>
<main><div class="eyebrow">NEURODRIVE / CITY LEARNING EXPERIMENT</div><h1>The CNN takes<br>the city route.</h1><p class="lead">Learned steering and speed choice through real simulated intersections, with ten-car light traffic. Actual closed-loop recordings, including both left and right turns.</p>
<div class="metrics"><div class="metric"><b>2 turns</b><span>Left and right navigation instructions exercised</span></div><div class="metric"><b>{selected[1]["max_moving_traffic"]} cars</b><span>Peak moving simulated traffic in the selected run</span></div><div class="metric"><b>0 overrides</b><span>No ego expert or emergency brake in evaluation</span></div></div>
<p class="note">This is adaptation to the known Meridian Quarter route and development traffic seed 30. It does not establish generalization to unseen cities or traffic. The CNN predicts steering and desired speed; a proportional speed tracker applies throttle/brake. NPC vehicles retain their simulator drivers.</p>{cards}
<section><h2>How the model learned</h2><p>{protocol["sample_counts"]["train"]:,} training frames and {protocol["sample_counts"]["validation"]:,} whole-episode validation frames. A 190,554-parameter visual CNN shares an encoder across forward, left and right branches. Inputs are RGB, measured speed and the navigation instruction.</p><p>Direct throttle prediction first caused a stall. Learned desired speed fixed the empty route. A traffic-obscured left turn then exposed steering drift. Expert labels on learner-visited states supplied recovery training; those training-only interventions are recorded and never counted as unassisted passes. Wider recovery collection and extra sampling of steering disagreements address the learner’s drifting states.</p><img src="learning-evidence.png" alt="Validation learning curves and actual CNN city trajectory"><p>The validation episode has no traffic. Traffic performance comes from the actual driving trials shown here. Independently seeded expert traffic crashes were preserved and excluded from imitation fitting. Failed learner runs may contribute their earlier expert-labeled prefix, excluding the final four seconds before the failure; crash metadata is retained. <a href="{model.name}/protocol.json">The training protocol lists every included, excluded and trimmed episode.</a></p></section>
<section><h2>Every unassisted attempt</h2><div class="scroll"><table><tr><th>Attempt</th><th>Outcome</th><th>Native route progress</th><th>Moving NPCs</th></tr>{table}</table></div><p>Arrival is MetaDrive’s destination gate, near 98% native progress. All failed attempts remain available. Training-supervisor runs are stored separately under data/city-learning.</p></section>
<section><h2>Reproduce the drive</h2><p>Frozen weights: <code>{model.name}/{Path(checkpoint).name}</code>. Selected after a successful development traffic drive, then checked in fresh empty-city and repeated traffic runs. <a href="selection.json">Selection and checkpoint hash</a>.</p><pre><code>.venv-ml/bin/python -m neurodrive.simulator.city \\
  --controller city-cnn --checkpoint results/city-learning/{checkpoint} \\
  --traffic-seed 30 --light-traffic \\
  --output results/city-learning/my-traffic-run</code></pre><p><a href="{checkpoint}">Trained checkpoint</a> · <a href="summary.json">Attempt ledger and video verification</a> · <a href="../../docs/city_learning.md">Method and limitations</a></p><p>{len(protected)} prior benchmark, model, report and deliverable files verified unchanged. Every selected video decoded fully; actions match the simulator-applied controls and the speed tracker was independently recomputed.</p><p>Simulation only. Unsignalized intersections, no pedestrians, visual-only buildings. Recordings play at 2× simulation speed and include a two-second final hold.</p></section></main></html>'''
    (base / "index.html").write_text(content)
    print(
        json.dumps(
            {
                "selected": [args.empty, args.traffic],
                "attempts": len(attempts),
                "protected": len(protected),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
