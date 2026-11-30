"""Lightweight, read-only development environment report."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path


def environment_report() -> dict[str, object]:
    disk = shutil.disk_usage(Path.cwd())
    packages = {}
    for package in ("neurodrive", "carla", "torch", "pytest", "ruff"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    wheel_supported = (
        platform.system() in {"Windows", "Linux"}
        and platform.machine().lower() in {"amd64", "x86_64"}
        and (3, 10) <= sys.version_info[:2] <= (3, 12)
    )
    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "free_disk_gib": round(disk.free / 1024**3, 2),
        "official_carla_0_9_16_wheel_supported": wheel_supported,
        "hardware_readiness": "not established: verify GPU, dedicated VRAM, RAM, OS and drivers",
        "packages": packages,
    }


def main() -> int:
    print(json.dumps(environment_report(), indent=2))
    return 0
