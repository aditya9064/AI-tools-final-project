"""Resume verified, bounded-concurrency uploads to the NeuroDrive draft release."""

import concurrent.futures
import hashlib
import json
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "build/github-upload-parts"
REPO = "aditya9064/AI-tools-final-project"
TAG = "neurodrive-week14-2026-11-30"
LOCK = threading.Lock()


def remote_assets():
    response = subprocess.check_output(
        ["gh", "release", "view", TAG, "--repo", REPO, "--json", "assets"]
    )
    return {a["name"]: a for a in json.loads(response)["assets"]}


def main():
    manifest_path = PARTS / "NeuroDrive-artifacts-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected = list(manifest["assets"])
    for path in (manifest_path, PARTS / "SHA256SUMS.txt"):
        expected.append(
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "local_path": str(path.relative_to(ROOT)),
            }
        )
    existing = remote_assets()
    pending = [
        a for a in expected if existing.get(a["name"], {}).get("digest") != "sha256:" + a["sha256"]
    ]
    print(
        json.dumps(
            {
                "already_verified": len(expected) - len(pending),
                "pending": len(pending),
                "pending_bytes": sum(a["bytes"] for a in pending),
            }
        ),
        flush=True,
    )
    completed = len(expected) - len(pending)

    def upload(asset):
        nonlocal completed
        for attempt in range(1, 4):
            command = [
                "gh",
                "release",
                "upload",
                TAG,
                str(ROOT / asset["local_path"]),
                "--repo",
                REPO,
            ]
            if attempt > 1 or asset["name"] in existing:
                command.append("--clobber")
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                with LOCK:
                    completed += 1
                    print(
                        json.dumps(
                            {
                                "uploaded": asset["name"],
                                "completed": completed,
                                "total": len(expected),
                            }
                        ),
                        flush=True,
                    )
                return
            with LOCK:
                print(
                    json.dumps(
                        {
                            "retry": asset["name"],
                            "attempt": attempt,
                            "error": result.stderr.strip()[:400],
                        }
                    ),
                    flush=True,
                )
        raise RuntimeError(f"Upload failed after three attempts: {asset['name']}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(upload, pending))
    actual = remote_assets()
    mismatches = []
    for asset in expected:
        remote = actual.get(asset["name"], {})
        if (
            remote.get("size") != asset["bytes"]
            or remote.get("digest") != "sha256:" + asset["sha256"]
            or remote.get("state") != "uploaded"
        ):
            mismatches.append(asset["name"])
    if mismatches:
        raise ValueError(f"Remote asset verification failed: {mismatches}")
    (PARTS / "remote-verification.json").write_text(
        json.dumps(
            {
                "all_verified": True,
                "assets": len(expected),
                "bytes": sum(a["bytes"] for a in expected),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"complete": True, "verified_assets": len(expected)}), flush=True)


if __name__ == "__main__":
    main()
