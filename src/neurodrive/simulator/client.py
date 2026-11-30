"""Connection and release checks without importing CARLA at module import time."""

from __future__ import annotations

import importlib
import math
import platform
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import carla


class SimulatorError(RuntimeError):
    """An actionable simulator setup or runtime failure."""


@dataclass(frozen=True)
class ConnectionConfig:
    host: str = "127.0.0.1"
    port: int = 2000
    timeout: float = 10.0

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("Host must not be empty.")
        if not 1 <= self.port <= 65534:
            raise ValueError("RPC port must be 1..65534; CARLA also uses the next port.")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Timeout must be finite and positive.")


def load_carla() -> ModuleType:
    """Load the official API only on platforms with a published 0.9.16 wheel."""
    if (
        platform.system() not in {"Windows", "Linux"}
        or platform.machine().lower() not in {"amd64", "x86_64"}
        or not (3, 10) <= sys.version_info[:2] <= (3, 12)
    ):
        raise SimulatorError(
            "Official CARLA 0.9.16 wheels require x86-64 Windows/Linux and Python "
            "3.10-3.12. Run simulator commands on the supported simulator host; "
            "macOS/Apple Silicon is development-only."
        )
    try:
        return importlib.import_module("carla")
    except ImportError as exc:
        raise SimulatorError(
            "Cannot import CARLA. In the supported host's virtual environment run "
            'python -m pip install -e ".[simulator,dev]". '
            f"Original import error: {exc}"
        ) from exc


def connect(config: ConnectionConfig) -> tuple[carla.Client, carla.World]:
    """Connect without ticking, loading maps, or changing world settings."""
    api = load_carla()
    client = api.Client(config.host, config.port)
    client.set_timeout(config.timeout)
    try:
        client_version = client.get_client_version()
        server_version = client.get_server_version()
        if client_version != "0.9.16" or server_version != "0.9.16":
            raise SimulatorError(
                f"Expected client and server 0.9.16; got client={client_version}, "
                f"server={server_version}. Install matching official releases."
            )
        return client, client.get_world()
    except RuntimeError as exc:
        if isinstance(exc, SimulatorError):
            raise
        raise SimulatorError(
            f"CARLA connection to {config.host}:{config.port} failed: {exc}. "
            "Launch CarlaUE4 and check the RPC/streaming ports and firewall."
        ) from exc
