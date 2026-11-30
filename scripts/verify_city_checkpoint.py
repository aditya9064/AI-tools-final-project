"""Fresh traffic verification of the frozen city CNN, following the empty-city run."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning")
    selection = json.loads((base / "selection.json").read_text())
    checkpoint = Path(selection["checkpoint"])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == selection["sha256"]
    started = time.monotonic()
    empty = base / "verified-empty-001/report.json"
    while True:
        report = json.loads(empty.read_text()) if empty.exists() else {}
        if report.get("status") == "complete":
            assert report["outcome"] == "arrived", report
            break
        if report.get("status") == "failed" or time.monotonic() - started > 900:
            raise RuntimeError("Empty-city verification failed or timed out")
        time.sleep(5)
    output = base / "verified-light-traffic-001"
    with output.with_suffix(".log").open("x") as stream:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.simulator.city",
                "--controller",
                "city-cnn",
                "--checkpoint",
                str(checkpoint),
                "--traffic-seed",
                "30",
                "--light-traffic",
                "--output",
                str(output),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = json.loads((output / "report.json").read_text())
    assert report["outcome"] == "arrived" and not report["collision"] and not report["off_road"]
    assert report["max_moving_traffic"] > 0 and report["checkpoint_sha256"] == selection["sha256"]
    selection["verification_runs"] = ["verified-empty-001", "verified-light-traffic-001"]
    selection["verification_passed"] = True
    (base / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print("FROZEN CITY CNN VERIFICATION PASSED", flush=True)


if __name__ == "__main__":
    main()
