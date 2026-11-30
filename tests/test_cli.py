import json
from types import SimpleNamespace

from neurodrive import cli, diagnostics
from neurodrive.simulator.client import SimulatorError


def test_smoke_failure_has_nonzero_status(monkeypatch, caplog):
    def fail(config):
        raise SimulatorError("unsupported platform")

    monkeypatch.setattr(cli, "connect", fail)
    assert cli.smoke_main([]) == 1
    assert "unsupported platform" in caplog.text


def test_smoke_success_reports_connection(monkeypatch, capsys):
    client = SimpleNamespace(
        get_client_version=lambda: "0.9.16", get_server_version=lambda: "0.9.16"
    )
    world = SimpleNamespace(
        get_map=lambda: SimpleNamespace(name="TownTest"),
        get_snapshot=lambda: SimpleNamespace(frame=123),
    )
    monkeypatch.setattr(cli, "connect", lambda config: (client, world))
    assert cli.smoke_main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "connected"
    assert report["frame"] == 123


def test_demo_requires_ack_before_connection(monkeypatch, tmp_path, caplog):
    def unexpected_connection(config):
        raise AssertionError("Should not connect")

    monkeypatch.setattr(cli, "connect", unexpected_connection)
    assert cli.demo_main(["--output", str(tmp_path / "run")]) == 1
    assert "--exclusive-server is required" in caplog.text


def test_doctor_is_json_and_does_not_claim_hardware_readiness(capsys):
    assert diagnostics.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["free_disk_gib"] > 0
    assert "not established" in report["hardware_readiness"]
    assert isinstance(report["official_carla_0_9_16_wheel_supported"], bool)
