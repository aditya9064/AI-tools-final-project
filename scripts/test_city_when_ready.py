"""Open a declared final suite only after this immutable candidate passes development."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--development-summary", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    while True:
        try:
            development = json.loads(args.development_summary.read_text())
            break
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() - started > 5400:
                raise TimeoutError(
                    "Development did not complete; final suite stays closed"
                ) from None
            time.sleep(3)
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == sha
    if not development.get("passed"):
        print("DEVELOPMENT FAILED; FINAL SUITE REMAINS CLOSED", flush=True)
        return
    if development.get("sha256") != sha:
        raise ValueError("Development checkpoint differs; final suite stays closed")
    print("DEVELOPMENT PASSED; GUARDED FINAL TEST IS NEXT", flush=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/test_city_holdout.py",
            "--checkpoint",
            str(args.checkpoint),
            "--plan",
            str(args.plan),
            "--development-summary",
            str(args.development_summary),
            "--label",
            args.label,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
