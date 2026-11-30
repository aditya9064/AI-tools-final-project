"""Shared source verification for the tested MetaDrive build."""

import importlib.metadata
import json

SOURCE_REVISION = "fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1"


def verify_installation() -> str:
    installation = importlib.metadata.distribution("metadrive-simulator")
    source = installation.read_text("direct_url.json")
    if source is None:
        raise RuntimeError("Install the pinned source from requirements-metadrive.txt.")
    revision = json.loads(source).get("vcs_info", {}).get("commit_id")
    if revision != SOURCE_REVISION:
        raise RuntimeError("Unexpected MetaDrive source revision; use requirements-metadrive.txt.")
    return SOURCE_REVISION
