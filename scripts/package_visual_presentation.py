"""Make a single offline HTML file with all presentation media and evidence embedded."""

import base64
import hashlib
import json
import mimetypes
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "deliverables/NeuroDrive-Visual-Presentation"
DESTINATION = ROOT / "deliverables/NeuroDrive-Presentation.html"


def main():
    document = (FOLDER / "index.html").read_text()
    document = document.replace(
        '<link rel="stylesheet" href="deck.css">',
        "<style>\n" + (FOLDER / "deck.css").read_text() + "\n</style>",
    )
    evidence = (FOLDER / "evidence.js").read_text()
    images = {}
    for path in (FOLDER / "assets").iterdir():
        if path.suffix in {".jpg", ".png"}:
            mime = mimetypes.guess_type(path)[0]
            images["assets/" + path.name] = (
                f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
            )
    # Exact paths match both HTML attributes and JSON string values.
    paths = re.compile(r"assets/[a-zA-Z0-9._-]+\.(?:jpg|png)")
    document = paths.sub(lambda m: images[m[0]], document)
    evidence = paths.sub(lambda m: images[m[0]], evidence)
    videos = {
        key: base64.b64encode((FOLDER / "assets" / (key + ".mp4")).read_bytes()).decode()
        for key in ("success", "failure")
    }
    resources = {
        "evidence/" + path.name: json.loads(path.read_text())
        for path in (FOLDER / "evidence").glob("*.json")
    }
    for key in videos:
        document = document.replace(f'src="assets/{key}.mp4"', f'data-embedded-video="{key}"')
    bootstrap = (
        "(() => {\nconst videos="
        + json.dumps(videos, separators=(",", ":"))
        + ";\nconst resources="
        + json.dumps(resources, separators=(",", ":")).replace("</", "<\\/")
        + ";\n"
        + "const urls={};for(const [key,value] of Object.entries(videos)){"
        + "const raw=atob(value),bytes=Uint8Array.from(raw,c=>c.charCodeAt(0));"
        + "urls[key]=URL.createObjectURL(new Blob([bytes],{type:'video/mp4'}));}"
        + "document.querySelectorAll('[data-embedded-video]').forEach(source=>{"
        + "source.src=urls[source.dataset.embeddedVideo];source.parentElement.load();});"
        + "for(const link of document.querySelectorAll('a[href]')){"
        + "const value=resources[link.getAttribute('href')];if(value){"
        + "link.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],"
        + "{type:'application/json'}));}}\n})();"
    )
    document = document.replace(
        '<script src="evidence.js"></script>',
        "<script>\n" + evidence.replace("</", "<\\/") + "\n</script>",
    )
    document = document.replace(
        '<script src="deck.js"></script>',
        "<script>\n"
        + bootstrap
        + "\n</script>\n<script>\n"
        + (FOLDER / "deck.js").read_text()
        + "\n</script>",
    )
    assert "<script src=" not in document and '<link rel="stylesheet"' not in document
    assert 'src="assets/' not in document
    assert 'data-embedded-video="success"' in document
    DESTINATION.write_text(document)
    manifest = {
        "single_file": DESTINATION.name,
        "bytes": DESTINATION.stat().st_size,
        "sha256": hashlib.sha256(DESTINATION.read_bytes()).hexdigest(),
        "slides": len(re.findall(r'<section\b[^>]*class="[^\"]*\bslide\b', document)),
        "embedded_videos": len(videos),
        "embedded_image_assets": len(images),
        "embedded_evidence_files": len(resources),
        "network_dependencies": 0,
    }
    (ROOT / "deliverables/NeuroDrive-Presentation-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
