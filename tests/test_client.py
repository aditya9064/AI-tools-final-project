from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from neurodrive.simulator import client


@pytest.mark.parametrize(
    "values",
    [
        {"host": " "},
        {"port": 0},
        {"port": 65535},
        {"timeout": 0},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
    ],
)
def test_invalid_connection_settings(values):
    with pytest.raises(ValueError):
        client.ConnectionConfig(**values)


def test_unsupported_platform_explains_blocker(monkeypatch):
    monkeypatch.setattr(client.platform, "system", lambda: "Darwin")
    with pytest.raises(client.SimulatorError, match="development-only"):
        client.load_carla()


def test_supported_platform_missing_carla_is_actionable(monkeypatch):
    monkeypatch.setattr(client.platform, "system", lambda: "Windows")
    monkeypatch.setattr(client.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(client.sys, "version_info", (3, 10, 19))
    monkeypatch.setattr(
        client.importlib, "import_module", Mock(side_effect=ModuleNotFoundError("carla"))
    )
    with pytest.raises(client.SimulatorError, match="pip install"):
        client.load_carla()


def fake_client(monkeypatch, *, version="0.9.16", failure=None):
    connection = Mock()
    connection.get_client_version.return_value = "0.9.16"
    connection.get_server_version.return_value = version
    connection.get_world.side_effect = failure
    api = SimpleNamespace(Client=Mock(return_value=connection))
    monkeypatch.setattr(client, "load_carla", lambda: api)
    return connection, api


def test_connect_is_read_only(monkeypatch):
    connection, api = fake_client(monkeypatch)
    actual_client, world = client.connect(client.ConnectionConfig(timeout=3))
    assert actual_client is connection
    assert world is connection.get_world.return_value
    api.Client.assert_called_once_with("127.0.0.1", 2000)
    connection.set_timeout.assert_called_once_with(3)
    world.tick.assert_not_called()
    world.apply_settings.assert_not_called()
    connection.load_world.assert_not_called()


def test_release_mismatch_rejected_before_world_access(monkeypatch):
    connection, _ = fake_client(monkeypatch, version="0.9.15")
    with pytest.raises(client.SimulatorError, match="Expected client and server"):
        client.connect(client.ConnectionConfig())
    connection.get_world.assert_not_called()


def test_client_release_mismatch(monkeypatch):
    connection, _ = fake_client(monkeypatch)
    connection.get_client_version.return_value = "0.9.15"
    with pytest.raises(client.SimulatorError, match="client=0.9.15"):
        client.connect(client.ConnectionConfig())


def test_connection_error_preserves_cause(monkeypatch):
    failure = RuntimeError("timeout")
    fake_client(monkeypatch, failure=failure)
    with pytest.raises(client.SimulatorError, match="firewall") as caught:
        client.connect(client.ConnectionConfig())
    assert caught.value.__cause__ is failure
