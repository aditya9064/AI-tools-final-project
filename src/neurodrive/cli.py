"""Command-line entry points for the initial CARLA verification milestone."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from neurodrive.simulator.client import ConnectionConfig, connect
from neurodrive.simulator.demo import DemoConfig, run_demo

LOGGER = logging.getLogger(__name__)


def connection_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=10.0)
    return parser


def smoke_main(argv: list[str] | None = None) -> int:
    parser = connection_parser("Read-only CARLA 0.9.16 connection smoke test.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        client, world = connect(ConnectionConfig(args.host, args.port, args.timeout))
        print(
            json.dumps(
                {
                    "status": "connected",
                    "client_version": client.get_client_version(),
                    "server_version": client.get_server_version(),
                    "map": world.get_map().name,
                    "frame": world.get_snapshot().frame,
                },
                indent=2,
            )
        )
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


def demo_main(argv: list[str] | None = None) -> int:
    parser = connection_parser("Scripted vehicle/camera smoke demo; NOT autonomous driving.")
    parser.add_argument("--config", type=Path, help="JSON demo configuration.")
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory; never overwritten."
    )
    parser.add_argument(
        "--exclusive-server",
        action="store_true",
        help="Acknowledge this is a dedicated server; changes global synchronous settings.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if not args.exclusive_server:
            raise ValueError("--exclusive-server is required; do not use a shared CARLA server.")
        config = DemoConfig.from_json(args.config) if args.config else DemoConfig()
        _, world = connect(ConnectionConfig(args.host, args.port, args.timeout))
        print(
            json.dumps(
                run_demo(world, config, args.output, exclusive_server=args.exclusive_server),
                indent=2,
            )
        )
    except KeyboardInterrupt:
        LOGGER.error(
            "Demo interrupted. Cleanup attempted; incomplete output is not a successful run."
        )
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.error(
            "Demo failed: %s. Partial output, if present, must not be used as a dataset.", exc
        )
        return 1
    return 0
