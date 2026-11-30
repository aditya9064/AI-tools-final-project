"""Run after installing the project in a virtual environment."""

from neurodrive.cli import smoke_main

if __name__ == "__main__":
    raise SystemExit(smoke_main())
