"""Collect a declared development corpus; preserve every failure and original recording."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

PLAN = [
    ("C", 10),
    ("C", 11),
    ("SC", 12),
    ("SC", 13),
    ("CC", 14),
    ("CC", 15),
    ("SCC", 16),
    ("CSC", 17),
    ("SC", 18),
    ("C", 19),
    ("CC", 20),
    ("SCC", 21),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    output = Path(f"results/collection-{args.version}")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for road, seed in PLAN:
        name = f"research-{args.version}-{road.lower()}-{seed:03d}"
        episode = Path("data/raw") / name
        if episode.exists():
            print(f"PRESERVED {name}", flush=True)
            continue
        command = [
            sys.executable,
            "-m",
            "neurodrive.data.collector",
            "--output",
            str(episode),
            "--map",
            road,
            "--seed",
            str(seed),
            "--frames",
            "1200",
        ]
        print(f"COLLECTING {name}", flush=True)
        with (output / f"{name}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        manifest = json.loads((episode / "episode.json").read_text()) if episode.exists() else {}
        record = {
            "episode": name,
            "exit_code": result.returncode,
            "status": manifest.get("status"),
            "frames": manifest.get("frames"),
            "outcome": manifest.get("outcome"),
            "route_id": manifest.get("route_id"),
        }
        records.append(record)
        (output / "collection.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        if result.returncode < 0:
            raise RuntimeError(
                "Simulator process crashed; stop collection and inspect graphics access."
            )
    print("COLLECTION FINISHED", flush=True)


if __name__ == "__main__":
    main()
