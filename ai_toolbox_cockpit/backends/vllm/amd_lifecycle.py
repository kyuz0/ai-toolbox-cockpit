"""Exact-container ownership for vLLM-AMD's direct Python entrypoint."""
import json
from pathlib import Path
import re
import subprocess
import time

from .amd import CONTAINER_PREFIX


def owned_amd_command(command: list[str], state_dir: Path, identity: str) -> tuple[list[str], Path, list[str]]:
    if not re.fullmatch(r"[0-9a-f]{32}", identity):
        raise ValueError("Invalid vLLM-AMD launch identity.")
    if command[:2] != ["podman", "run"]:
        raise ValueError("Choose the Podman vLLM-AMD launch.")
    prepared = list(command)
    name_index = prepared.index("--name") + 1
    if not re.fullmatch(re.escape(CONTAINER_PREFIX) + r"-rank[01]", prepared[name_index]):
        raise ValueError("Container name does not match a vLLM-AMD node.")
    entry_index = prepared.index("--entrypoint")
    if prepared[entry_index + 1] != "/opt/venv/bin/python":
        raise ValueError("Use the vLLM-AMD Python entrypoint.")
    expected = [prepared[entry_index + 1], *prepared[entry_index + 3:]]
    if expected[1:4] != ["-m", "vllm.entrypoints.cli.main", "serve"]:
        raise ValueError("Use the vLLM serving command.")
    prepared[name_index] += "-" + identity[:8]
    if "--rm" in prepared:
        prepared.remove("--rm")
    launch_dir = state_dir / "launches" / identity
    prepared[2:2] = ["--sig-proxy=false", "--cidfile", str(launch_dir / "container.cid"),
                     "--label", "ai-toolbox-cockpit.launch=" + identity]
    return prepared, launch_dir, expected


def inspect_amd_owned(engine: str, cid: str, identity: str, expected_image: str,
                      expected_argv: list[str], *, started_at: str | None = None) -> dict:
    if engine != "podman" or not re.fullmatch(r"[0-9a-f]{64}", cid):
        raise ValueError("Invalid vLLM-AMD container identity.")
    row = json.loads(subprocess.check_output([engine, "inspect", cid], text=True))[0]
    labels = row["Config"]["Labels"]
    image = row["Image"].removeprefix("sha256:")
    configured = [*(row["Config"].get("Entrypoint") or []), *(row["Config"].get("Cmd") or [])]
    if (row["Id"] != cid or image != expected_image.removeprefix("sha256:")
            or labels.get("ai-toolbox-cockpit.backend") != "vllm"
            or labels.get("ai-toolbox-cockpit.engine") != "vllm-amd"
            or labels.get("ai-toolbox-cockpit.launch") != identity
            or configured != expected_argv
            or (started_at is not None and row["State"]["StartedAt"] != started_at)):
        raise ValueError("Container ownership changed; leave it intact for inspection.")
    if row["State"]["Running"]:
        code = "import json;from pathlib import Path;print(json.dumps([p.decode() for p in Path('/proc/1/cmdline').read_bytes().split(bytes([0])) if p]))"
        try:
            actual = json.loads(subprocess.check_output(
                [engine, "exec", cid, "/opt/venv/bin/python", "-c", code], text=True))
        except subprocess.CalledProcessError:
            stopped = json.loads(subprocess.check_output([engine, "inspect", cid], text=True))[0]
            if not stopped["State"]["Running"]:
                return inspect_amd_owned(engine, cid, identity, expected_image, expected_argv, started_at=started_at)
            raise
        if actual != expected_argv:
            raise ValueError("The serving process changed; leave the container intact for inspection.")
    return row


def graceful_amd_stop(engine: str, cid: str, identity: str, expected_image: str,
                      expected_argv: list[str], *, started_at: str | None = None) -> dict:
    row = inspect_amd_owned(engine, cid, identity, expected_image, expected_argv, started_at=started_at)
    if row["State"]["Running"]:
        print("Stopping this vLLM-AMD node; waiting for shutdown.", flush=True)
        subprocess.run([engine, "kill", "--signal", "TERM", cid], check=True)
        while True:
            row = inspect_amd_owned(engine, cid, identity, expected_image, expected_argv, started_at=started_at)
            if not row["State"]["Running"]:
                break
            time.sleep(1)
    return row


def remove_amd_stopped(engine: str, cid: str, identity: str, expected_image: str,
                       expected_argv: list[str], *, started_at: str | None = None) -> None:
    row = inspect_amd_owned(engine, cid, identity, expected_image, expected_argv, started_at=started_at)
    if row["State"]["Running"]:
        raise ValueError("Wait for the owned node to stop before removing its container.")
    subprocess.run([engine, "rm", cid], check=True)



def reserve_amd_node(directory: Path | None = None):
    """Hold one user-wide host admission lock across startup and foreground serving."""
    import fcntl
    import os
    import tempfile
    root = directory if directory is not None else Path(tempfile.gettempdir()) / f"ai-toolbox-cockpit-{os.getuid()}"
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid():
        raise ValueError("Could not establish the local node reservation.")
    fd = os.open(root / "vllm-amd.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    stream = os.fdopen(fd, "a+")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        stream.close()
        raise ValueError("Another vLLM-AMD node is starting or running on this host.") from error
    return stream


def _created_cid(engine: str, cid_path: Path, identity: str) -> str | None:
    if cid_path.is_file():
        return cid_path.read_text().strip()
    result = subprocess.check_output([engine, "ps", "--all", "--no-trunc", "--filter",
        "label=ai-toolbox-cockpit.launch=" + identity, "--format", "{{.ID}}"], text=True)
    ids = result.split()
    if len(ids) > 1:
        raise ValueError("More than one container has this launch identity; inspect before cleanup.")
    return ids[0] if ids else None

def run_amd_server(command: list[str], state_dir: Path, *, preflight) -> int:
    """Run one local rank in the suspended terminal and clean up only its identity."""
    import os
    import shlex
    import tempfile
    from uuid import uuid4
    from ai_toolbox_cockpit.runtime.server_process import redact_command
    from ai_toolbox_cockpit.runtime.terminal import pause_after_failure

    engine = command[0]
    process = None
    owner = None
    owner_path = None
    cid_path = None
    interrupted = False
    cleanup_failed = False
    reservation = None
    exit_code = 1

    def save():
        if owner_path is not None and owner is not None:
            with tempfile.NamedTemporaryFile("w", dir=owner_path.parent, delete=False) as stream:
                json.dump(owner, stream, indent=2)
                stream.write("\n")
                temporary = stream.name
            os.replace(temporary, owner_path)

    try:
        reservation = reserve_amd_node()
        preflight()
        devices = [command[i+1] for i, value in enumerate(command[:-1]) if value == "--device"
                   and command[i+1] != "/dev/dri"]
        busy = subprocess.run(["fuser", *devices], capture_output=True, text=True)
        if busy.returncode == 0 or busy.stdout.strip():
            raise ValueError("GPU or USB4 streams are in use. Stop their owning server before starting this node.")
        if busy.returncode != 1:
            raise ValueError("Could not check GPU and USB4 ownership. Inspect device access before starting.")
        image_index = command.index("--entrypoint") + 2
        image_ref = command[image_index]
        image = subprocess.check_output([engine, "image", "inspect", image_ref, "--format", "{{.Id}}"], text=True).strip().removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", image):
            raise ValueError("Build or import the selected vLLM-AMD image before starting.")
        selected = list(command)
        selected[image_index] = "sha256:" + image
        identity = uuid4().hex
        prepared, launch_dir, expected = owned_amd_command(selected, state_dir, identity)
        launch_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
        cid_path = launch_dir / "container.cid"
        owner_path = launch_dir / "owner.json"
        owner = {"status": "starting", "identity": identity, "image_ref": image_ref, "image": image,
                 "command": redact_command(prepared), "expected_pid1": expected}
        save()
        print("Starting this vLLM-AMD node.", flush=True)
        print(shlex.join(redact_command(prepared)), flush=True)
        process = subprocess.Popen(prepared, start_new_session=True)
        while process.poll() is None:
            if cid_path.is_file():
                cid = cid_path.read_text().strip()
                row = inspect_amd_owned(engine, cid, identity, image, expected)
                if row["State"]["Running"]:
                    owner.update(cid=cid, started_at=row["State"]["StartedAt"], host_pid=row["State"]["Pid"],
                                 status="running")
                    save()
                    break
            time.sleep(0.1)
        exit_code = process.wait()
    except KeyboardInterrupt:
        interrupted = True
        exit_code = 130
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"Could not run this node: {error}", flush=True)
        if owner is not None:
            owner.update(status="needs_attention", error=str(error))
            save()
    finally:
        cid = None
        if owner is not None and cid_path is not None:
            try:
                if interrupted and not cid_path.is_file() and process is not None:
                    deadline = time.monotonic() + 15
                    while not cid_path.is_file() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
                    if not cid_path.is_file() and process.poll() is None:
                        process.terminate()  # Our attach client only; signal proxy is disabled.
                        process.wait()
                cid = _created_cid(engine, cid_path, owner["identity"])
                if cid:
                    graceful_amd_stop(engine, cid, owner["identity"], owner["image"], owner["expected_pid1"],
                                      started_at=owner.get("started_at"))
                    remove_amd_stopped(engine, cid, owner["identity"], owner["image"], owner["expected_pid1"],
                                       started_at=owner.get("started_at"))
                    absent = subprocess.run([engine, "container", "exists", cid], capture_output=True)
                    if absent.returncode != 1:
                        raise ValueError("Container removal is not verified.")
                    owner.update(status="stopped", cid=cid)
                elif interrupted:
                    cleanup_failed = True
                    owner.update(status="startup_interrupted_needs_inspection",
                                 lookup_label="ai-toolbox-cockpit.launch=" + owner["identity"])
                    print("Startup interrupted before a node identity was observed; inspect the saved launch label.", flush=True)
                else:
                    owner.update(status="not_started")
                save()
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                cleanup_failed = True
                owner.update(status="cleanup_needs_attention", cid=cid, error=str(error))
                save()
                print(f"Inspect this launch before starting another: {owner['identity']}\\n{error}", flush=True)
                exit_code = 1
        if process is not None and process.poll() is None:
            if cleanup_failed:
                process.terminate()
            process.wait()
        if reservation is not None:
            reservation.close()
    if exit_code and not interrupted:
        pause_after_failure("vLLM-AMD exited; inspect the output and saved node identity.")
    return exit_code
