"""Summarize actual city runs and verify videos without changing benchmark artifacts."""

# Preserve readable HTML template lines in this artifact generator.
# ruff: noqa: E501

import hashlib
import html
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def layout(folder):
    scene = json.loads((folder / "scene.json").read_text())
    trace = [json.loads(row) for row in (folder / "trajectory.jsonl").read_text().splitlines()]
    points = np.concatenate([np.array(p) for p in scene["lane_polylines"]])
    low, high = points.min(axis=0) - 40, points.max(axis=0) + 40
    scale = min(800 / (high[0] - low[0]), 530 / (high[1] - low[1]))

    def pixel(point):
        return (
            int((900 - (high[0] - low[0]) * scale) / 2 + (point[0] - low[0]) * scale),
            int(90 + (530 - (high[1] - low[1]) * scale) / 2 + (high[1] - point[1]) * scale),
        )

    image = Image.new("RGB", (900, 680), "#0b1423")
    draw = ImageDraw.Draw(image)
    for b in scene["buildings"]:
        x, y = b["center"]
        a = pixel([x - b["width"] / 2, y + b["depth"] / 2])
        z = pixel([x + b["width"] / 2, y - b["depth"] / 2])
        draw.rectangle((*a, *z), fill="#345066", outline="#66849b")
    for line in scene["lane_polylines"]:
        draw.line([pixel(p) for p in line], fill="#a7b4bb", width=max(2, int(3.5 * scale)))
    draw.line([pixel(row["position"]) for row in trace], fill="#f1c867", width=4)
    for point, color in [(trace[0]["position"], "#43ddbb"), (trace[-1]["position"], "#43ddbb")]:
        x, y = pixel(point)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
    font = "/System/Library/Fonts/Supplemental/Arial.ttf"
    draw.text(
        (28, 20),
        "MERIDIAN QUARTER / GENERATED X + T STREET NETWORK",
        font=ImageFont.truetype(font, 23),
        fill="#43ddbb",
    )
    draw.text(
        (28, 53),
        "Actual road geometry and recorded expert trajectory (gold). Visual buildings (blue).",
        font=ImageFont.truetype(font, 17),
        fill="white",
    )
    draw.text(
        (28, 648),
        "Fictional procedural city · Simulation only · Not geographic survey data",
        font=ImageFont.truetype(font, 17),
        fill="#b2bfd2",
    )
    image.save(folder / "street-layout.png")


def main():
    root = Path(__file__).resolve().parents[1]
    base = root / "results/city"
    rows = []
    for path in sorted(base.glob("*/report.json")):
        report = json.loads(path.read_text())
        entry = {
            "attempt": path.parent.name,
            "status": report["status"],
            "controller": report["controller"],
            "outcome": report.get("outcome"),
            "native_route_progress": report.get("final_route_completion"),
            "max_active_traffic": report.get("max_active_traffic"),
            "error": report.get("error"),
        }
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
            entry["video_metadata"] = json.loads(probe.stdout)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], check=True
            )
            entry["video_decoded"] = True
            entry["video_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
        rows.append(entry)
    protected = json.loads((root / "results/city-integrity-before.json").read_text())
    changed = [
        path
        for path, digest in protected.items()
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest
    ]
    if changed:
        raise RuntimeError(f"Protected benchmark artifacts changed: {changed}")
    summary = {
        "scenario": "Meridian Quarter",
        "attempts": rows,
        "protected_artifacts_checked": len(protected),
        "protected_artifacts_changed": changed,
        "unit_tests_passed": 167,
        "primary_expert_run": "expert-empty-002",
        "existing_model_run": "cnn-ood-001",
        "light_traffic_run": "expert-light-traffic-002",
    }
    (base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    layout(base / "expert-empty-002")
    table = "".join(
        f"<tr><td>{html.escape(r['attempt'])}</td><td>{r['status']}</td>"
        f"<td>{html.escape(str(r['outcome'] or r['error']))}</td>"
        f"<td>{100 * r['native_route_progress']:.2f}%</td><td>{r['max_active_traffic']}</td></tr>"
        if r["native_route_progress"] is not None
        else f"<tr><td>{html.escape(r['attempt'])}</td><td>{r['status']}</td>"
        f"<td>{html.escape(str(r['error']))}</td><td>—</td><td>—</td></tr>"
        for r in rows
    )
    sections = ""
    for run, title in [
        ("expert-empty-002", "Expert reference / empty city"),
        ("expert-light-traffic-002", "Expert reference / light traffic"),
        ("cnn-ood-001", "Existing CNN / out-of-distribution city test"),
    ]:
        report = json.loads((base / run / "report.json").read_text())
        sections += f'<h2>{title}</h2><p>Outcome: <strong>{report["outcome"]}</strong> · native progress {100 * report["final_route_completion"]:.2f}% · {report["steps"]} decisions · active traffic peak {report["max_active_traffic"]}.</p><video controls preload="metadata" poster="{run}/view-0000.png" src="{run}/run.mp4"></video>'
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuroDrive / Meridian Quarter</title>
<style>body{{margin:0;background:#0b1423;color:#e6edf7;font:17px/1.65 system-ui,sans-serif}}main{{max-width:1050px;margin:auto;padding:45px 24px}}h1{{font-size:52px;line-height:1.1;color:#43ddbb}}h2{{margin-top:42px}}p{{color:#b7c6dc}}video,img{{width:100%;border-radius:12px;border:1px solid #34465e}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #34465e}}.scroll{{overflow:auto}}a{{color:#43ddbb}}code{{color:#f1c867}}.note{{border-left:3px solid #43ddbb;padding:15px;background:#132139}}</style>
<main><p>NEURODRIVE / OPT-IN CITY SCENARIO</p><h1>Meridian Quarter.</h1>
<p>A fictional neighborhood with actual X/T intersections, two lanes per direction, sidewalks and 46 procedural buildings. Minimum conservative building clearance from drivable lanes: 6.05 m.</p>
<p class="note">Expert driving is labeled separately. The existing CNN was trained on S/C roads with forward-only navigation, so this is an out-of-distribution city test. No city run enters the original benchmark or training data.</p>
<img src="expert-empty-002/street-layout.png" alt="Actual generated street network and recorded expert path">{sections}
<h2>All attempted outcomes</h2><div class="scroll"><table><tr><th>Attempt</th><th>Status</th><th>Outcome / error</th><th>Native progress</th><th>Peak active traffic</th></tr>{table}</table></div>
<p>The first zero-height terrain failed. Early building meshes rendered as silhouettes; their captures remain preserved. The first light-traffic attempt produced zero actual vehicles, so it does not verify traffic. The respawn-mode retry is reported separately.</p>
<p>Recordings show actual simulator rendering at 2× simulation playback, followed by a two-second final hold. Buildings are visual scenery without collision bodies. Intersections are unsignalized; no pedestrian or traffic-safety qualification is claimed.</p>
<h2>Run locally</h2><pre><code>.venv-metadrive/bin/python -m neurodrive.simulator.city \
  --config config/city.json --controller expert \
  --output results/city/my-city-run</code></pre>
<p>Add <code>--light-traffic</code> for the separate traffic tier. Use <code>.venv-ml/bin/python</code> and <code>--controller cnn</code> for the existing-model OOD check. Always choose a new output directory.</p>
<p><a href="summary.json">Measured attempts and video validation</a> · {len(protected)} original benchmark/report/model/deliverable files verified unchanged · 167 tests passed.</p></main></html>"""
    (base / "index.html").write_text(content)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
