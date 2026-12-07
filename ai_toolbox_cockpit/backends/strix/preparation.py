"""Container-only canonical GGUF merge and native Qwen MTP preparation."""
from pathlib import Path
import datetime
from importlib.resources import files
import json
import os
import hashlib
import shutil
import subprocess
from uuid import uuid4

from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from .model_manager import StrixModel, host_path, resolved_assets
from .server_runner import QwenMtpPreparation

QWEN_SIDECAR = 'mtp-Qwen3.8-Flash-Next-shared-distillG-Q8_0.gguf'
QWEN_SHARE = '/usr/local/share/strix/qwen'


def build_merge_cmd(*, engine: str, image: str, model: StrixModel,
                    first_shard: Path, output: Path) -> list[str]:
    if model.family != 'qwen3.8-flash-next':
        raise ValueError('Only Qwen3.8 Flash Next needs canonical GGUF merging.')
    if engine not in {'podman', 'docker'} or not image or image.startswith('-'):
        raise ValueError('Select a container engine and toolbox image.')
    source = host_path(first_shard)
    destination = host_path(output)
    group = next(group for group in model.groups if group.id == 'target-shards')
    expected = group.files[0]
    if source.name != Path(expected.path).name:
        raise ValueError('Select the first Qwen3.8 Flash Next UD-Q4_K_XL shard.')
    for item in group.files:
        path = source.parent / Path(item.path).name
        if not path.is_file() or path.stat().st_size != item.size_bytes:
            raise ValueError(f'Qwen source shard is missing or incomplete: {path}')
    if destination.exists():
        raise ValueError('The canonical output already exists; scan it before preparing again.')
    command = [engine, 'run', '--rm', '--network=none']
    if engine == 'podman':
        command += ['--userns=keep-id', '--security-opt', 'label=disable']
    command += ['-v', f'{source.parent}:/source:ro', '-v', f'{destination.parent}:/output:rw',
                image, 'llama-gguf-split', '--merge', '/source/' + source.name, '/output/' + destination.name]
    return command


def build_qwen_tokenize_cmd(*, engine: str, image: str, model: StrixModel,
                            models_dir: Path, state_dir: Path,
                            asset_overrides: dict[str, Path] | None = None) -> list[str]:
    assets = resolved_assets(model, models_dir, asset_overrides)
    state = host_path(state_dir)
    if model.family != 'qwen3.8-flash-next':
        raise ValueError('Select Qwen3.8 Flash Next for MTP preparation.')
    if engine not in {'podman', 'docker'} or not image or image.startswith('-'):
        raise ValueError('Select a container engine and toolbox image.')
    command = [engine, 'run', '--rm', '--network=none']
    if engine == 'podman':
        command += ['--userns=keep-id', '--security-opt', 'label=disable']
    return command + ['-v', f'{assets["main"]}:/models/main.gguf:ro',
        '-v', f'{state}:/state:ro', image, 'strix-tokenize', '/models/main.gguf', 'encode', '/state/seed.txt']


def prepare_qwen(*, engine: str, image: str, engine_args: list[str], model: StrixModel,
                 models_dir: Path, state_dir: Path, first_shard: Path,
                 asset_overrides: dict[str, Path] | None = None) -> dict:
    if model.family != 'qwen3.8-flash-next':
        raise ValueError('Select Qwen3.8 Flash Next for MTP preparation.')
    root, state = host_path(models_dir), host_path(state_dir)
    overrides = asset_overrides or {}
    main = host_path(overrides.get('main', root / model.assets['main'].path))
    if not model.assets['main'].complete(main):
        if main.exists():
            raise ValueError('Canonical Qwen file has an unexpected size; choose another output path or repair that file.')
        main.parent.mkdir(parents=True, exist_ok=True)
        required = model.assets['main'].files[0].size_bytes
        free = shutil.disk_usage(main.parent).free
        if free < required + 2 * 1024**3:
            raise ValueError(f'Canonical GGUF preparation needs {required} bytes plus 2 GiB free; destination has {free} bytes.')
        temporary = main.with_name(main.stem + '.preparing-' + uuid4().hex[:8] + '.gguf')
        command = build_merge_cmd(engine=engine, image=image, model=model, first_shard=first_shard, output=temporary)
        print('Merging canonical Qwen GGUF; source shards are retained.', flush=True)
        subprocess.run(command, check=True)
        if temporary.stat().st_size != required:
            raise ValueError(f'Canonical merge has an unexpected size; preserving {temporary} for inspection.')
        os.link(temporary, main)
        temporary.unlink()
    paths = resolved_assets(model, root, overrides)
    image_id = subprocess.check_output([engine, 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip().removeprefix('sha256:')
    stats = {role: {'path': str(path), 'dev': path.stat().st_dev, 'inode': path.stat().st_ino,
                     'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns} for role, path in paths.items()}
    saved_path = state / 'mtp-preparation.json'
    if saved_path.is_file():
        try:
            saved = json.loads(saved_path.read_text())
            if saved.get('artifact_stats') == stats and saved.get('preparation_image_id') == image_id:
                QwenMtpPreparation.from_receipt(saved)
                print('Canonical Qwen assets and MTP startup files are ready.', flush=True)
                return saved
        except (OSError, TypeError, ValueError):
            pass
    run_id = uuid4().hex
    run_dir = state / 'preparations' / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed = 'You are a helpful assistant. Explain in one short paragraph why the sky looks blue during a clear day, using simple words and no equations.\n'
    (run_dir / 'seed.txt').write_text(seed)
    tokenize = build_qwen_tokenize_cmd(engine=engine, image=image, model=model, models_dir=root,
        state_dir=run_dir, asset_overrides=overrides)
    ids = subprocess.check_output(tokenize, text=True)
    values = [int(value) for value in ids.strip().split(',')]
    if len(values) < 17:
        raise ValueError('Native Qwen preparation needs at least 17 seed tokens.')
    (run_dir / 'seed.ids').write_text('\n'.join(map(str, values)) + '\n')
    bundle = run_dir / (main.name + '.mtp-bundle.json')
    bundle.write_bytes(files('ai_toolbox_cockpit').joinpath('assets/strix-qwen-mtp.json').read_bytes())
    receipt = {'bundle': str(bundle), 'prompt_ids': str(run_dir / 'seed.ids'),
               'bundle_sha256': hashlib.sha256(bundle.read_bytes()).hexdigest(),
               'preparation_image_id': image_id, 'artifact_stats': stats,
               'prepared': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    QwenMtpPreparation.from_receipt(receipt)
    (run_dir / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    temporary = state / ('mtp-preparation-' + run_id + '.json')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(saved_path)
    print('Qwen GGUF and MTP startup files are ready. Start the server to initialize its cache.', flush=True)
    return receipt
