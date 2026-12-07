import json
from types import SimpleNamespace

import pytest

from ai_toolbox_cockpit.backends.strix import lifecycle

CID = 'b' * 64
IDENTITY = 'a' * 32
IMAGE = 'c' * 64


def row(running=True, image=IMAGE):
    return {'Id': CID, 'Image': image, 'Config': {'Labels': {'ai-toolbox-cockpit.backend': 'strix',
        'ai-toolbox-cockpit.launch': IDENTITY}, 'Cmd': ['strix-glm5-serve', '/models/glm', '--rank', '0']},
        'State': {'Running': running, 'ExitCode': 0, 'Pid': 1234}}


def test_launch_keeps_container_for_verified_cleanup_and_records_unique_identity(tmp_path):
    command = ['podman', 'run', '--rm', '-it', '--name', 'strix-cockpit-server-rank0',
               'localhost/strix:test', 'strix-glm5-serve', '/models/glm']
    actual, directory = lifecycle.owned_launch_command(command, tmp_path, IDENTITY)
    assert '--rm' not in actual
    assert actual[actual.index('--name') + 1] == 'strix-cockpit-server-rank0-aaaaaaaa'
    assert actual[actual.index('--cidfile') + 1] == str(directory / 'container.cid')
    assert actual[-3:] == command[-3:]
    assert not directory.exists()
    assert '--rm' in command


def test_changed_image_or_owner_is_never_signalled(monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([row(image='d' * 64)]), returncode=0)
    monkeypatch.setattr(lifecycle.subprocess, 'run', run)
    with pytest.raises(ValueError, match='ownership changed'):
        lifecycle.graceful_stop('podman', CID, IDENTITY, IMAGE)
    assert not any('kill' in command or 'rm' in command for command in calls)


def test_clean_stop_sends_term_and_waits_for_native_exit(monkeypatch):
    states = iter([row(), row(False)])
    monkeypatch.setattr(lifecycle, 'inspect_owned', lambda *args: next(states))
    monkeypatch.setattr(lifecycle.subprocess, 'check_output', lambda *args, **kwargs: json.dumps(row()['Config']['Cmd']))
    calls = []
    monkeypatch.setattr(lifecycle.subprocess, 'run', lambda command, **kwargs: calls.append(command))
    stopped = lifecycle.graceful_stop('podman', CID, IDENTITY, IMAGE)
    assert stopped['State']['ExitCode'] == 0
    assert calls == [['podman', 'kill', '--signal', 'TERM', CID]]


def test_changed_native_pid1_command_is_never_signalled(monkeypatch):
    monkeypatch.setattr(lifecycle, 'inspect_owned', lambda *args: row())
    monkeypatch.setattr(lifecycle.subprocess, 'check_output', lambda *args, **kwargs: json.dumps(['/bin/bash']))
    calls = []
    monkeypatch.setattr(lifecycle.subprocess, 'run', lambda command, **kwargs: calls.append(command))
    with pytest.raises(ValueError, match='PID1 command changed'):
        lifecycle.graceful_stop('podman', CID, IDENTITY, IMAGE)
    assert calls == []


def test_existing_native_rank_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle, 'gpu_access_issue', lambda *args: None)
    monkeypatch.setattr(lifecycle, 'pause_after_failure', lambda *args: None)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='strix-cockpit-server-rank0-existing\n', returncode=0)
    monkeypatch.setattr(lifecycle.subprocess, 'run', run)
    assert lifecycle.run_native_server(['podman', 'run'], tmp_path) == 125
    assert len(calls) == 1 and calls[0][1] == 'ps'


def test_failed_native_exit_is_recorded_before_interactive_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(lifecycle, 'gpu_access_issue', lambda *args: None)
    monkeypatch.setattr(lifecycle, 'uuid4', lambda: SimpleNamespace(hex=IDENTITY))
    monkeypatch.setattr(lifecycle.signal, 'signal', lambda *args: None)
    stopped = row(False)
    stopped['State']['ExitCode'] = 1
    monkeypatch.setattr(lifecycle, 'inspect_owned', lambda *args: stopped)
    monkeypatch.setattr(lifecycle.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout='', returncode=0))
    def start(command, **kwargs):
        assert kwargs == {"start_new_session": True}
        (tmp_path / 'launches' / IDENTITY / 'container.cid').write_text(CID)
        return SimpleNamespace(wait=lambda: 1)
    monkeypatch.setattr(lifecycle.subprocess, 'Popen', start)
    prompts = []
    def pause(message):
        owner = json.loads((tmp_path / 'launches' / IDENTITY / 'owner.json').read_text())
        assert owner['status'] == 'failed'
        assert owner['native_exit_code'] == 1 and owner['container_removed']
        prompts.append(message)
    monkeypatch.setattr(lifecycle, 'pause_after_failure', pause)
    command = ['podman', 'run', '--rm', '-it', '--name', 'strix-cockpit-server-rank0',
               'localhost/strix:test', 'strix-glm5-serve', '/models/glm']
    assert lifecycle.run_native_server(command, tmp_path) == 1
    assert len(prompts) == 1


@pytest.mark.parametrize('launcher', [('strix-serve',), ('strix', 'serve')])
@pytest.mark.parametrize('family, executable', [('qwen3.8-flash-next', 'strix-hip-decode-token'), ('deepseek-v4.1-flash', 'strix-deepseek41-serve')])
def test_native_plan_pins_image_and_parses_exec_transition_without_publishing_port(monkeypatch, family, executable, launcher):
    command = ['podman', 'run', '--rm', '-it', '--name', 'strix-cockpit-server-rank0',
               '--device', '/dev/kfd', '-p', '127.0.0.1:18914:18914',
               'owner/strix:test', *launcher, '--model', family, '--profile', 'fast',
               '--asset', '/models/model with spaces.gguf', '--bind', '0.0.0.0', '--port', '18914',
               '--', '--prompt-ids', '/state/seed.ids', '--generate', '64']
    calls = []
    expected = ['/usr/local/bin/' + executable, '/models/model with spaces.gguf', '--profile', 'fast']
    def output(argv, **kwargs):
        calls.append(argv)
        return 'sha256:' + IMAGE if argv[1:3] == ['image', 'inspect'] else '# placement\n' + lifecycle.shlex.join(expected) + '\n'
    monkeypatch.setattr(lifecycle.subprocess, 'check_output', output)
    actual, plan = lifecycle.resolve_native_plan(command, IDENTITY)
    assert 'sha256:' + IMAGE in actual and 'owner/strix:test' in command
    assert '-p' not in calls[1] and '-it' not in calls[1] and '--device' in calls[1]
    assert calls[1][calls[1].index('strix'):][:3] == ['strix', 'serve', '--model']
    assert '--dry-run' in calls[1] and '--rm' in calls[1]
    assert plan['native_pid1'] == expected
    assert plan['configured_pid1'] == command[command.index(launcher[0]):]


@pytest.mark.parametrize('changed', [False, True])
def test_exec_transition_cleanup_accepts_only_the_exact_recorded_native_plan(monkeypatch, changed):
    before = row()
    before['Config']['Cmd'] = ['strix-serve', '--model', 'qwen3.8-flash-next']
    expected = ['/usr/local/bin/strix-hip-decode-token', '/models/qwen.gguf', '--http-serve']
    states = iter([before, row(False)])
    monkeypatch.setattr(lifecycle, 'inspect_owned', lambda *args: next(states))
    monkeypatch.setattr(lifecycle.subprocess, 'check_output', lambda *args, **kwargs: json.dumps(expected + (['--different'] if changed else [])))
    calls = []
    monkeypatch.setattr(lifecycle.subprocess, 'run', lambda argv, **kwargs: calls.append(argv))
    if changed:
        with pytest.raises(ValueError, match='PID1 command changed'):
            lifecycle.graceful_stop('podman', CID, IDENTITY, IMAGE, configured_pid1=before['Config']['Cmd'], native_pid1=expected)
        assert not calls
    else:
        lifecycle.graceful_stop('podman', CID, IDENTITY, IMAGE, configured_pid1=before['Config']['Cmd'], native_pid1=expected)
        assert calls == [['podman', 'kill', '--signal', 'TERM', CID]]


def test_fresh_state_directory_exists_before_native_plan_mount(monkeypatch, tmp_path):
    state = tmp_path / 'new' / 'native-state'
    assert not state.exists()
    monkeypatch.setattr(lifecycle, 'gpu_access_issue', lambda *args: None)
    monkeypatch.setattr(lifecycle, 'uuid4', lambda: SimpleNamespace(hex=IDENTITY))
    monkeypatch.setattr(lifecycle.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(lifecycle.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout='', returncode=0))
    expected = ['/usr/local/bin/strix-deepseek41-serve', '/models/main.gguf', '--profile', 'fast']
    def output(argv, **kwargs):
        if argv[1:3] == ['image', 'inspect']:
            return 'sha256:' + IMAGE
        assert '--dry-run' in argv
        assert str(state) + ':/state:rw' in argv
        assert state.is_dir()
        assert not (state / 'launches').exists()
        return lifecycle.shlex.join(expected) + '\n'
    monkeypatch.setattr(lifecycle.subprocess, 'check_output', output)
    def start(argv, **kwargs):
        owner = json.loads((state / 'launches' / IDENTITY / 'owner.json').read_text())
        assert owner['native_pid1'] == expected
        return SimpleNamespace(wait=lambda: 0)
    monkeypatch.setattr(lifecycle.subprocess, 'Popen', start)
    command = ['podman', 'run', '--rm', '--name', 'strix-cockpit-server-rank0', '-v', str(state) + ':/state:rw',
               'owner/strix:test', 'strix-serve', '--model', 'deepseek-v4.1-flash',
               '--profile', 'fast', '--asset', '/models/main.gguf', '--', '--rank', '0']
    assert lifecycle.run_native_server(command, state) == 0
