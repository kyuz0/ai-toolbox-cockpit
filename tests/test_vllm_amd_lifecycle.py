from copy import deepcopy
import json
from pathlib import Path

import pytest

from ai_toolbox_cockpit.backends.vllm.amd_lifecycle import (
    owned_amd_command, inspect_amd_owned, graceful_amd_stop,
)

CID = "a" * 64
IMAGE = "b" * 64
IDENTITY = "c" * 32
ARGV = ["/opt/venv/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", "/models/deepseek"]


def row(running=False):
    return {"Id": CID, "Image": IMAGE,
            "Config": {"Labels": {"ai-toolbox-cockpit.backend": "vllm",
                                   "ai-toolbox-cockpit.engine": "vllm-amd",
                                   "ai-toolbox-cockpit.launch": IDENTITY},
                       "Entrypoint": ARGV[:1], "Cmd": ARGV[1:]},
            "State": {"Running": running, "StartedAt": "one"}}


def test_owned_command_preserves_full_python_arguments(tmp_path):
    command = ["podman", "run", "--rm", "--name", "ai-toolbox-cockpit-vllm-amd-rank0",
               "--entrypoint", "/opt/venv/bin/python", "localhost/vllm-amd:test", *ARGV[1:]]
    prepared, directory, expected = owned_amd_command(command, tmp_path, IDENTITY)
    assert expected == ARGV
    assert "--rm" not in prepared
    assert "ai-toolbox-cockpit-vllm-amd-rank0-" + IDENTITY[:8] in prepared
    assert prepared[prepared.index("--cidfile") + 1] == str(directory / "container.cid")


def test_actual_python_entrypoint_is_part_of_identity(monkeypatch):
    def output(command, **kwargs):
        return json.dumps(ARGV) if "exec" in command else json.dumps([row(True)])
    monkeypatch.setattr("subprocess.check_output", output)
    assert inspect_amd_owned("podman", CID, IDENTITY, IMAGE, ARGV)["State"]["Running"]


@pytest.mark.parametrize("change", ["engine", "image", "argv", "start"])
def test_unrelated_or_restarted_node_is_never_stopped(monkeypatch, change):
    value = row(True)
    if change == "engine":
        value["Config"]["Labels"]["ai-toolbox-cockpit.engine"] = "another-vllm"
    elif change == "image":
        value["Image"] = "d" * 64
    elif change == "argv":
        value["Config"]["Cmd"] = ["unrelated"]
    else:
        value["State"]["StartedAt"] = "two"
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: json.dumps([value]))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("Unexpected signal"))
    with pytest.raises(ValueError, match="ownership changed"):
        graceful_amd_stop("podman", CID, IDENTITY, IMAGE, ARGV, started_at="one")


def test_changed_pid1_is_never_signalled(monkeypatch):
    def output(command, **kwargs):
        return json.dumps(["another-process"]) if "exec" in command else json.dumps([row(True)])
    monkeypatch.setattr("subprocess.check_output", output)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("Unexpected signal"))
    with pytest.raises(ValueError, match="serving process changed"):
        graceful_amd_stop("podman", CID, IDENTITY, IMAGE, ARGV)


def test_stop_signals_only_verified_full_cid(monkeypatch):
    inspections = iter([row(True), row(False)])
    signals = []
    def output(command, **kwargs):
        return json.dumps(ARGV) if "exec" in command else json.dumps([next(inspections)])
    monkeypatch.setattr("subprocess.check_output", output)
    monkeypatch.setattr("subprocess.run", lambda command, **kwargs: signals.append(command))
    result = graceful_amd_stop("podman", CID, IDENTITY, IMAGE, ARGV)
    assert not result["State"]["Running"]
    assert signals == [["podman", "kill", "--signal", "TERM", CID]]


def launch_command():
    return ["podman", "run", "--rm", "--name", "ai-toolbox-cockpit-vllm-amd-rank0",
            "--device", "/dev/kfd", "--device", "/dev/tbstream0",
            "--entrypoint", "/opt/venv/bin/python", "localhost/vllm-amd:test", *ARGV[1:]]


def test_busy_devices_prevent_launch(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.vllm.amd_lifecycle import run_amd_server
    monkeypatch.setattr("subprocess.run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="123"))
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("Unexpected launch"))
    monkeypatch.setattr("ai_toolbox_cockpit.runtime.terminal.pause_after_failure", lambda *a: None)
    assert run_amd_server(launch_command(), tmp_path, preflight=lambda: None) == 1


def test_finished_launch_cleans_only_its_container(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.vllm.amd_lifecycle import run_amd_server
    calls = []
    process_args = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1 if command[0] == "fuser" or "exists" in command else 0, stdout="")
    def output(command, **kwargs):
        if command[1:3] == ["image", "inspect"]:
            return "sha256:" + IMAGE
        value = row(False)
        # Read the actual generated launch UUID.
        owner = json.loads(next(tmp_path.glob("launches/*/owner.json")).read_text())
        value["Config"]["Labels"]["ai-toolbox-cockpit.launch"] = owner["identity"]
        return json.dumps([value])
    class Process:
        def __init__(self, command, **kwargs):
            process_args.append(command)
            assert kwargs["start_new_session"]
            Path(command[command.index("--cidfile")+1]).write_text(CID)
        def poll(self): return 0
        def wait(self): return 0
    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr("subprocess.check_output", output)
    monkeypatch.setattr("subprocess.Popen", Process)
    assert run_amd_server(launch_command(), tmp_path, preflight=lambda: None) == 0
    owner = json.loads(next(tmp_path.glob("launches/*/owner.json")).read_text())
    assert owner["status"] == "stopped" and owner["cid"] == CID
    assert ["podman", "rm", CID] in calls
    assert "--sig-proxy=false" in process_args[0]
    assert "sha256:" + IMAGE in process_args[0]


def test_changed_process_keeps_server_and_releases_attach_client(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.vllm.amd_lifecycle import run_amd_server
    calls = []
    clients = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1, stdout="")
    def output(command, **kwargs):
        if command[1:3] == ["image", "inspect"]: return IMAGE
        if "exec" in command: return json.dumps(["changed-process"])
        value = row(True)
        owner = json.loads(next(tmp_path.glob("launches/*/owner.json")).read_text())
        value["Config"]["Labels"]["ai-toolbox-cockpit.launch"] = owner["identity"]
        return json.dumps([value])
    class Process:
        terminated = False
        def __init__(self, command, **kwargs):
            clients.append(self)
            assert "--sig-proxy=false" in command
            Path(command[command.index("--cidfile")+1]).write_text(CID)
        def poll(self): return 143 if self.terminated else None
        def wait(self): return 143
        def terminate(self): self.terminated = True
    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr("subprocess.check_output", output)
    monkeypatch.setattr("subprocess.Popen", Process)
    monkeypatch.setattr("ai_toolbox_cockpit.runtime.terminal.pause_after_failure", lambda *a: None)
    assert run_amd_server(launch_command(), tmp_path, preflight=lambda: None) == 1
    owner = json.loads(next(tmp_path.glob("launches/*/owner.json")).read_text())
    assert owner["status"] == "cleanup_needs_attention"
    assert clients[0].terminated
    assert not any(command[1:2] in (["kill"], ["rm"]) for command in calls)


def test_host_reservation_prevents_two_starts(tmp_path):
    from ai_toolbox_cockpit.backends.vllm.amd_lifecycle import reserve_amd_node
    first = reserve_amd_node(tmp_path)
    try:
        with pytest.raises(ValueError, match="Another"):
            reserve_amd_node(tmp_path)
    finally:
        first.close()
    reserve_amd_node(tmp_path).close()


def test_interruption_before_delayed_cid_cleans_created_node(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.vllm.amd_lifecycle import run_amd_server
    calls = []
    clients = []
    def run(command, **kwargs):
        calls.append(command)
        if command[1:2] == ["kill"]:
            clients[0].stopped = True
        return SimpleNamespace(returncode=1 if command[0] == "fuser" or "exists" in command else 0, stdout="")
    def output(command, **kwargs):
        if command[1:3] == ["image", "inspect"]: return IMAGE
        if "exec" in command: return json.dumps(ARGV)
        value = row(not clients[0].stopped)
        owner = json.loads(next(tmp_path.glob("launches/*/owner.json")).read_text())
        value["Config"]["Labels"]["ai-toolbox-cockpit.launch"] = owner["identity"]
        return json.dumps([value])
    class Process:
        calls = 0
        stopped = False
        def __init__(self, command, **kwargs):
            self.command = command
            clients.append(self)
        def poll(self):
            self.calls += 1
            if self.calls == 1: raise KeyboardInterrupt
            if self.calls == 2: Path(self.command[self.command.index("--cidfile")+1]).write_text(CID)
            return 143 if self.stopped else None
        def wait(self): return 143
        def terminate(self): pytest.fail("Owned delayed-CID node should be stopped by identity")
    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr("subprocess.check_output", output)
    monkeypatch.setattr("subprocess.Popen", Process)
    monkeypatch.setattr("time.sleep", lambda _: None)
    assert run_amd_server(launch_command(), tmp_path, preflight=lambda: None) == 130
    owner = json.loads(next(tmp_path.glob("launches/*/owner.json")).read_text())
    assert owner["status"] == "stopped"
    assert ["podman", "kill", "--signal", "TERM", CID] in calls
