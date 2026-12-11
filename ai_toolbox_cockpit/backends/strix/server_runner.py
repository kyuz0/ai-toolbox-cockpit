"""Native Strix Halo Engine Lab container commands; no implicit peer SSH."""
from dataclasses import dataclass
import ipaddress
import hashlib
import json
from pathlib import Path
import re

from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from .model_manager import StrixModel, host_path, resolved_assets

CONTAINER_NAME = 'strix-cockpit-server'
DEFAULT_USB4_LAYOUT = Path('/run/usb4stream-layout.json')
QWEN_TARGET_SHA256 = '8003d03db822cb089ab55caa5fff0f82f6f4199fe6ac58368bc9989365b6f8c2'
QWEN_SIDECAR_SHA256 = '5516d3ce407783a424315b6a2a0d8b06341665bb3541b98e5db0fe944add4c3c'


@dataclass(frozen=True)
class ServingOptions:
    context_size: int
    concurrent_requests: int | None = None
    rank: int = 0
    speculation: str | None = None
    draft_tokens: int | None = None
    host: str = '127.0.0.1'
    port: int = 18914
    uma_budget_gib: int | None = None

    def __post_init__(self):
        if type(self.context_size) is not int or self.context_size < 1:
            raise ValueError('Context tokens must be a positive integer.')
        if self.concurrent_requests is not None and (type(self.concurrent_requests) is not int or self.concurrent_requests < 1):
            raise ValueError('Concurrent requests must be a positive integer.')
        if type(self.rank) is not int or self.rank not in {0, 1}:
            raise ValueError('Select API node or peer node.')
        if self.speculation not in {None, 'disabled', 'mtp', 'dspark'}:
            raise ValueError('Select Disabled, MTP or DSpark speculative decoding.')
        if self.draft_tokens is not None and (type(self.draft_tokens) is not int or self.draft_tokens < 1):
            raise ValueError('Draft tokens must be a positive integer.')
        if self.uma_budget_gib is not None and (type(self.uma_budget_gib) is not int or self.uma_budget_gib < 1):
            raise ValueError('UMA budget (GiB) must be a positive integer.')
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError('API port must be between 1 and 65535.')
        ipaddress.ip_address('127.0.0.1' if self.host == 'localhost' else self.host)


def default_speculation(model: StrixModel) -> str:
    """Use the native-qualified method from the pinned author recipes."""
    return 'dspark' if model.family.startswith('deepseek-') else 'mtp'


QWEN_CONTAINER_DIR = '/usr/local/share/strix/qwen'
QWEN_SIDECAR = 'mtp-Qwen3.8-Flash-Next-shared-distillG-Q8_0.gguf'
QWEN_BUNDLE_SHA256 = '75b56023c6c2b3418f4c33aee75ed3ec6936c441464de0f5f75dff82e7bdebbb'


@dataclass(frozen=True)
class QwenMtpPreparation:
    bundle: Path
    prompt_ids: Path

    @classmethod
    def from_receipt(cls, receipt: dict):
        try:
            bundle = host_path(Path(receipt['bundle']))
            prompt = host_path(Path(receipt['prompt_ids']))
            digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
            tokens = [int(value) for value in prompt.read_text().split()]
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError('Prepare Qwen GGUF / MTP in Models first.') from error
        if digest != QWEN_BUNDLE_SHA256:
            raise ValueError('Use the Qwen MTP bundle supplied with this backend.')
        if len(tokens) < 17 or any(token < 0 or token > 0xffffffff for token in tokens):
            raise ValueError('Qwen MTP startup seed needs at least 17 valid token IDs.')
        return cls(bundle, prompt)


def usb4_devices(layout: Path) -> list[str]:
    try:
        rows = json.loads(layout.read_text())
        devices = sorted({row['device'] for key, row in rows.items()
                          if '/' in key and row.get('openable')})
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError('Select a valid USB4 stream layout file.') from error
    if not devices or any(not re.fullmatch(r'/dev/tbstream[0-9]+', device) for device in devices):
        raise ValueError('USB4 layout must identify available tbstream devices.')
    return devices


def build_server_cmd(*, engine: str, image: str, engine_args: list[str], platform_id: str,
                     model: StrixModel, models_dir: Path, state_dir: Path,
                     options: ServingOptions, layout: Path | None = None,
                     asset_overrides: dict[str, Path] | None = None,
                     qwen_mtp: QwenMtpPreparation | None = None) -> list[str]:
    if platform_id != 'strix-halo':
        raise ValueError('Select the Strix Halo / Gorgon Halo platform.')
    if engine not in {'podman', 'docker'} or not image or image.startswith('-'):
        raise ValueError('Select a container engine and Strix Halo Engine Lab image.')
    if options.uma_budget_gib is not None and model.family != 'qwen3.8-flash-next':
        raise ValueError('UMA budget is supported only for Qwen3.8 Flash Next.')
    speculation = options.speculation if options.speculation is not None else default_speculation(model)
    if model.family == 'qwen3.8-flash-next' and speculation == 'disabled':
        raise ValueError('Qwen3.8 Flash Next HTTP requires MTP. Select MTP.')
    required = set(model.assets)
    if speculation == 'disabled':
        required.discard('draft')
    assets = resolved_assets(model, models_dir, asset_overrides, required)
    state = host_path(state_dir)
    paired = model.family != 'qwen3.8-flash-next'
    method = default_speculation(model)
    if speculation not in {'disabled', method}:
        raise ValueError(f'{model.name} supports Disabled or {method.upper()} speculative decoding.')
    if speculation == 'disabled' and options.draft_tokens is not None:
        raise ValueError('Enable speculative decoding before choosing draft tokens.')
    if not paired and options.rank != 0:
        raise ValueError('Qwen HTTP serving uses one API node.')
    name = f'{CONTAINER_NAME}-rank{options.rank}'
    command = [engine, 'run', '--rm', '--sig-proxy=false', '--name', name,
               '--label', 'ai-toolbox-cockpit.backend=strix']
    command += upgrade_groups_for_podman(engine, list(engine_args))
    if engine == 'podman':
        command += ['--security-opt', 'label=disable', '--userns=keep-id']
    command += ['-v', f'{state}:/state:rw', '-e', 'XDG_CACHE_HOME=/state/cache']
    if paired:
        layout = host_path(layout if layout is not None else DEFAULT_USB4_LAYOUT)
        devices = usb4_devices(layout)
        command += ['-v', f'{layout}:/run/usb4stream-layout.json:ro']
        for device in devices:
            command += ['--device', device]
    address = ipaddress.ip_address('127.0.0.1' if options.host == 'localhost' else options.host)
    if options.rank == 0:
        bind = f'[{address}]' if address.version == 6 else str(address)
        command += ['-p', f'{bind}:{options.port}:{options.port}']
    if model.family == 'glm-5.3-flash':
        command += ['-v', f'{assets["main"]}:/models/glm:ro', image,
            'strix-glm5-serve', '/models/glm', '--world', '2', '--rank', str(options.rank),
            '--transport', 'usb4-auto', '--slots', str(options.concurrent_requests or 1),
            '--capacity', str(options.context_size), '--profile', 'default', '--prefix-cache-gib', '0']
        if speculation == 'disabled':
            command += ['--no-mtp', '--mtp-spec', '0']
        elif options.draft_tokens is not None:
            if options.draft_tokens > 7:
                raise ValueError('GLM MTP supports at most 7 draft tokens.')
            command += ['--mtp-k', str(options.draft_tokens)]
        if options.rank == 0:
            command += ['--host', '0.0.0.0', '--port', str(options.port), '--model-id', model.id]
    elif model.family.startswith('deepseek-'):
        target = '/models/deepseek/' + Path(model.assets['main'].path).name
        command += ['-v', f'{assets["main"]}:{target}:ro',
                    '-v', f'{assets["dense"] / "c-u6.gguf"}:/models/deepseek/packs/c-u6.gguf:ro',
                    '-v', f'{assets["trellis"] / "ours-K4"}:/models/deepseek/packs/ours-K4:ro',
                    '-v', f'{assets["trellis"] / "ours-K5"}:/models/deepseek/packs/ours-K5:ro',
                    '-v', f'{assets["dense"] / "aux/vocab"}:/models/deepseek/packs/vocab:ro']
        if 'draft' in assets:
            command += ['-v', f'{assets["draft"]}:/models/deepseek/{Path(model.assets["draft"].path).name}:ro']
        command += [image, 'strix', 'serve', '--model', 'deepseek-v4.1-flash',
                    '--profile', 'fast', '--asset', target]
        if options.rank == 0:
            command += ['--bind', '0.0.0.0', '--port', str(options.port)]
        command += ['--', '--rank', str(options.rank), '--transport', 'usb4auto',
                    '--context', str(options.context_size)]
        if options.concurrent_requests is not None:
            command += ['--slots', str(options.concurrent_requests)]
        if speculation == 'dspark':
            if options.draft_tokens is not None:
                if options.draft_tokens > 5:
                    raise ValueError('DSpark supports at most 5 draft tokens.')
                command += ['--dspark-window', f'fixed:{options.draft_tokens + 1}']
        else:
            command += ['--no-dspark']

    else:
        if qwen_mtp is None:
            raise ValueError('Prepare Qwen GGUF / MTP in Models first.')
        prepared = QwenMtpPreparation.from_receipt({'bundle': str(qwen_mtp.bundle), 'prompt_ids': str(qwen_mtp.prompt_ids)})
        try:
            seed_relative = prepared.prompt_ids.relative_to(state)
        except ValueError as error:
            raise ValueError('Qwen startup seed must be inside its state directory.') from error
        target = QWEN_CONTAINER_DIR + '/' + Path(model.assets['main'].path).name
        command += ['-v', f'{assets["main"]}:{target}:ro',
                    '-v', f'{assets["draft"]}:{QWEN_CONTAINER_DIR}/{QWEN_SIDECAR}:ro',
                    '-v', f'{prepared.bundle}:{target}.mtp-bundle.json:ro',
                    image, 'strix', 'serve', '--model', 'qwen3.8-flash-next', '--profile', 'fast',
                    '--asset', target, '--bind', '0.0.0.0', '--port', str(options.port),
                    '--', '--prompt-ids', '/state/' + str(seed_relative), '--generate', '64',
                    '--context', str(options.context_size)]
        if options.concurrent_requests is not None:
            command += ['--http-batch', str(options.concurrent_requests)]
        if options.uma_budget_gib is not None:
            command += ['--known-prefix-uma-budget-bytes', str(options.uma_budget_gib * 1024**3)]
        if options.draft_tokens not in {None, 7}:
            raise ValueError('Qwen HTTP MTP uses 7 draft tokens. Enter 7 or leave blank.')
    return command
