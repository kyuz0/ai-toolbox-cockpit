"""Owned foreground lifecycle for a native USB4 rank."""
import datetime
import json
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
from uuid import uuid4

from ai_toolbox_cockpit.runtime.gpu_access import gpu_access_issue
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from .server_runner import CONTAINER_NAME


def owned_launch_command(command: list[str], state_dir: Path, identity: str) -> tuple[list[str], Path]:
    if not re.fullmatch('[0-9a-f]{32}', identity):
        raise ValueError('Invalid native launch identity.')
    prepared = list(command)
    index = prepared.index('--name') + 1
    name = prepared[index]
    if not re.fullmatch(re.escape(CONTAINER_NAME) + r'-rank[01]', name):
        raise ValueError('Native rank container name does not match this backend.')
    prepared[index] = name + '-' + identity[:8]
    if '--rm' in prepared:
        prepared.remove('--rm')
    launch_dir = state_dir / 'launches' / identity
    prepared[2:2] = ['--cidfile', str(launch_dir / 'container.cid'),
                     '--label', 'ai-toolbox-cockpit.launch=' + identity]
    return prepared, launch_dir


def inspect_owned(engine: str, cid: str, identity: str, expected_image: str | None = None) -> dict:
    if not re.fullmatch('[0-9a-f]{64}', cid):
        raise ValueError('Invalid native container identity.')
    result = subprocess.run([engine, 'inspect', cid], capture_output=True, text=True, check=True)
    row = json.loads(result.stdout)[0]
    labels = row['Config']['Labels']
    if (row['Id'] != cid or labels.get('ai-toolbox-cockpit.backend') != 'strix'
            or labels.get('ai-toolbox-cockpit.launch') != identity
            or (expected_image and row['Image'].removeprefix('sha256:') != expected_image)):
        raise ValueError('Container ownership changed; leave it intact and inspect its identity.')
    return row


def resolve_native_plan(command: list[str], identity: str) -> tuple[list[str], dict]:
    if 'strix-serve' in command:
        entry = command.index('strix-serve')
        argument_start = 1
    else:
        entry = next((i for i, value in enumerate(command[:-1])
                      if value == 'strix' and command[i + 1] == 'serve'), None)
        if entry is None:
            return list(command), {}
        argument_start = 2
    prepared = list(command)
    image = subprocess.check_output([prepared[0], 'image', 'inspect', '--format', '{{.Id}}', prepared[entry - 1]], text=True).strip().removeprefix('sha256:')
    if not re.fullmatch('[0-9a-f]{64}', image):
        raise ValueError('Could not identify the Strix toolbox image.')
    prepared[entry - 1] = 'sha256:' + image
    configured = prepared[entry:]
    family_args = configured[argument_start:]
    separator = family_args.index('--')
    native = ['strix', 'serve', *family_args[:separator], '--dry-run', *family_args[separator:]]
    container = prepared[:entry]
    if '-it' in container:
        container.remove('-it')
    name = container.index('--name') + 1
    container[name] += '-plan-' + identity[:8]
    if '-p' in container:
        port = container.index('-p')
        del container[port:port + 2]
    output = subprocess.check_output(container + native, text=True)
    lines = [line for line in output.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    if len(lines) != 1:
        raise ValueError('The native server plan did not identify one command.')
    expected = shlex.split(lines[0], posix=True)
    family = family_args[family_args.index('--model') + 1]
    executable = {'qwen3.8-flash-next': '/usr/local/bin/strix-hip-decode-token',
                  'deepseek-v4.1-flash': '/usr/local/bin/strix-deepseek41-serve'}.get(family)
    if not executable or not expected or expected[0] != executable:
        raise ValueError('The native server plan selected an unexpected executable.')
    if family == 'deepseek-v4.1-flash' and (
            expected.count('--profile') != 1 or expected[expected.index('--profile') + 1] != 'fast'):
        raise ValueError('The native DeepSeek plan must resolve the recommended FAST profile.')
    return prepared, {'image_id': image, 'configured_pid1': configured, 'native_pid1': expected}


def graceful_stop(engine: str, cid: str, identity: str, expected_image: str, *,
                  configured_pid1: list[str] | None = None, native_pid1: list[str] | None = None) -> dict:
    row = inspect_owned(engine, cid, identity, expected_image)
    if row['State']['Running']:
        native = json.loads(subprocess.check_output([engine, 'exec', cid, 'python3', '-c',
            'import json;from pathlib import Path;print(json.dumps([x.decode() for x in Path("/proc/1/cmdline").read_bytes().split(b"\\0") if x]))'], text=True))
        expected = row['Config']['Cmd']
        if configured_pid1 is not None and expected != configured_pid1:
            raise ValueError('Configured native command changed; leave the container intact for inspection.')
        if native != expected and native != native_pid1:
            raise ValueError('Native PID1 command changed; leave the container intact for inspection.')
        print('Stopping the native server; waiting for active requests and shutdown.', flush=True)
        subprocess.run([engine, 'kill', '--signal', 'TERM', cid], check=True)
        while True:
            row = inspect_owned(engine, cid, identity, expected_image)
            if not row['State']['Running']:
                break
            time.sleep(1)
    return row


def run_native_server(command: list[str], state_dir: Path) -> int:
    engine = command[0]
    owner = None
    owner_path = None
    issue = gpu_access_issue(command, engine)
    if issue:
        pause_after_failure(issue)
        return 126
    try:
        existing = subprocess.run([engine, 'ps', '--filter', 'label=ai-toolbox-cockpit.backend=strix',
                                   '--format', '{{.Names}}'], capture_output=True, text=True, check=True)
        if existing.stdout.strip():
            pause_after_failure('A Strix Halo Engine Lab rank is already running on this host. Stop its API node before starting another pair.')
            return 125
        state_dir.mkdir(parents=True, exist_ok=True)
        identity = uuid4().hex
        command, native_plan = resolve_native_plan(command, identity)
        prepared, launch_dir = owned_launch_command(command, state_dir, identity)
        launch_dir.mkdir(parents=True, exist_ok=False)
        owner_path = launch_dir / 'owner.json'
        owner = {'identity': identity, 'started': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 'command': prepared, 'status': 'starting', **native_plan}
        owner_path.write_text(json.dumps(owner, indent=2) + '\n')
        print('Starting native server:\n' + shlex.join(prepared), flush=True)
        print('Ctrl+C requests a clean stop.\n', flush=True)
        old_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        process = None
        interrupted = False
        try:
            process = subprocess.Popen(prepared, start_new_session=True)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                interrupted = True
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                cid_path = launch_dir / 'container.cid'
                if not cid_path.is_file():
                    print('No container identity was recorded; preserving the launch for inspection.', flush=True)
                    return 130
                cid = cid_path.read_text().strip()
                row = inspect_owned(engine, cid, identity, owner.get('image_id'))
                image = row['Image'].removeprefix('sha256:')
                owner['image_id'] = image
                stopped = graceful_stop(engine, cid, identity, image, configured_pid1=owner.get('configured_pid1'), native_pid1=owner.get('native_pid1'))
                owner['native_exit_code'] = stopped['State']['ExitCode']
                code = process.wait()
            cid_path = launch_dir / 'container.cid'
            if cid_path.is_file():
                cid = cid_path.read_text().strip()
                row = inspect_owned(engine, cid, identity, owner.get('image_id'))
                owner['container_id'] = cid
                owner['image_id'] = row['Image'].removeprefix('sha256:')
                owner['native_exit_code'] = row['State']['ExitCode']
                if row['State']['Running']:
                    raise ValueError('Container is still running; preserve it and inspect the native process.')
                subprocess.run([engine, 'rm', cid], check=True)
                owner['container_removed'] = True
                code = row['State']['ExitCode']
            owner['command_exit_code'] = code
            owner['status'] = 'stopped' if code == 0 else 'failed'
            owner['interrupted'] = interrupted
            owner['finished'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            if code:
                # The failure prompt can stay open; the owner must already be terminal.
                owner_path.write_text(json.dumps(owner, indent=2) + '\n')
                pause_after_failure(f'Native rank exited with status {code}.')
            return code
        finally:
            signal.signal(signal.SIGINT, old_handler)
            owner_path.write_text(json.dumps(owner, indent=2) + '\n')
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if owner is not None and owner_path is not None:
            owner.update(status='failed', error=str(error))
            owner_path.write_text(json.dumps(owner, indent=2) + '\n')
        pause_after_failure(f'Native rank launch failed: {error}')
        return 127
