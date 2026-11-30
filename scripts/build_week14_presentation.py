"""Create a separate seven-slide, self-contained HTML baseline check-in deck."""

import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "presentation-src"
MEDIA = ROOT / "deliverables/NeuroDrive-Visual-Presentation"
BUILD = ROOT / "build/week14-qa"


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    raw = (MEDIA / "evidence.js").read_text()
    original = json.loads(raw[raw.index("=") + 1 :].strip().rstrip(";"))
    data = {
        k: original[k]
        for k in [
            "examples",
            "cnn_diagram",
            "metrics",
            "training",
            "dataset_summary",
            "routes",
            "replay",
        ]
    }
    # One example supplies the real CNN tensors. Full route playback stays available.
    data["examples"] = [original["examples"][2]]
    source = (SOURCE / "deck.js").read_text()
    primitives = source[
        source.index("  function canvas(id)") : source.index("  function pathTransform(")
    ]
    network = source[
        source.index("  const layers=[") : source.index("  function renderActivations()")
    ]
    network = network.replace("current===5", "current===2").replace("current!==5", "current!==2")
    css = (SOURCE / "deck.css").read_text() + "\n" + (SOURCE / "week14.css").read_text()
    html = (SOURCE / "week14.html").read_text()
    js = (
        (SOURCE / "week14.js")
        .read_text()
        .replace("/* CNN_PRIMITIVES */", primitives)
        .replace("/* CNN_MODULE */", network)
    )

    def image(match):
        name = match.group(0)
        file = MEDIA / name
        mime = "image/png" if file.suffix == ".png" else "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(file.read_bytes()).decode()

    pattern = r"assets/[A-Za-z0-9._-]+\.(?:jpg|png)"
    html = re.sub(pattern, image, html)
    evidence = re.sub(pattern, image, json.dumps(data, separators=(",", ":")))
    video = base64.b64encode((MEDIA / "assets/success.mp4").read_bytes()).decode()
    bootstrap = (
        "const raw=atob('"
        + video
        + (
            "');document.getElementById('drive-video').src=URL.createObjectURL(new "
            "Blob([Uint8Array.from(raw,c=>c.charCodeAt(0))],{type:'video/mp4'}));"
        )
    )
    html = html.replace("<!-- STYLES -->", "<style>" + css + "</style>")
    html = html.replace(
        "<!-- SCRIPTS -->",
        "<script>window.NEURODRIVE="
        + evidence.replace("</", "<\\/")
        + ";</script><script>"
        + bootstrap
        + "</script><script>"
        + js
        + "</script>",
    )
    destination = ROOT / "deliverables/NeuroDrive-Week14-CheckIn.html"
    destination.write_text(html)
    (MEDIA / destination.name).write_text(html)
    (BUILD / "week14-runtime.js").write_text(js)
    manifest = {
        "slides": 7,
        "baseline_default": True,
        "network_dependencies": 0,
        "embedded_videos": 1,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "bytes": destination.stat().st_size,
        "sources": [
            "presentation-src/week14.html",
            "presentation-src/week14.js",
            "presentation-src/week14.css",
            "presentation-src/deck.js",
            "deliverables/NeuroDrive-Visual-Presentation/evidence.js",
        ],
    }
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
