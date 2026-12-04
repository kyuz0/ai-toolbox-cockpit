"""Pinned per-node stock Engram acquisition and canonical checkpoint installation."""
import argparse
import datetime
import fcntl
import hashlib
from importlib import resources
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .amd import AmdNodeOptions, ds41_profile
from .amd_readiness import validate_amd_checkpoint

NAMES = ('engram-L1.bin', 'engram-L14.bin', 'engram_manifest.json')


def load_bundle() -> dict:
    try:
        bundle = json.loads(resources.files('ai_toolbox_cockpit').joinpath('assets/vllm-amd-engram.json').read_text())
        if (bundle['model_revision'] != ds41_profile()['revision']
                or not re.fullmatch(r'[0-9a-f]{40}', bundle['revision'])
                or set(bundle['ranks']) != {'0', '1'}):
            raise ValueError('Select the complete pinned DeepSeek Engram bundle.')
        for rank in ('0', '1'):
            part = bundle['ranks'][rank]
            if set(part['files']) != set(NAMES) or not re.fullmatch(r'[0-9a-f]{64}', part['manifest_sha256']):
                raise ValueError('The Engram bundle is incomplete.')
            for name, row in part['files'].items():
                digest = row.get('lfs_sha256') if name.endswith('.bin') else row.get('blob_id')
                length = 64 if name.endswith('.bin') else 40
                if type(row['bytes']) is not int or row['bytes'] <= 0 or not re.fullmatch(r'[0-9a-f]{' + str(length) + '}', digest or ''):
                    raise ValueError('The Engram bundle has missing file identities.')
        return bundle
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('The pinned DeepSeek Engram download is unavailable.') from error


def acquisition_command(directory: Path, rank: int) -> list[str]:
    if rank not in (0, 1):
        raise ValueError('Choose the API node or worker node.')
    load_bundle()
    return [sys.executable, '-m', __name__, '--checkpoint', str(directory.expanduser().resolve()), '--rank', str(rank)]


def _node_options(rank: int) -> AmdNodeOptions:
    if rank not in (0, 1):
        raise ValueError('Choose the API node or worker node.')
    return AmdNodeOptions(role='head' if rank == 0 else 'worker', coordinator='192.0.2.1',
                          local_address='192.0.2.1' if rank == 0 else '192.0.2.2',
                          control_interface='eth0', speculation='baseline')


def _identity(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Use a regular Engram file: {path.name}')
    stat = path.stat()
    return dict(dev=stat.st_dev, ino=stat.st_ino, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_bytes(path: Path, value: bytes) -> None:
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _write_json(path: Path, value: dict) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2) + '\n').encode())


def _online_bundle(api, bundle: dict) -> None:
    info = api.model_info(bundle['repository'], revision=bundle['revision'], files_metadata=True)
    if info.sha != bundle['revision']:
        raise ValueError('The Hub did not resolve the pinned Engram revision.')
    remote = {row.rfilename: row for row in info.siblings}
    for rank, part in bundle['ranks'].items():
        for name, expected in part['files'].items():
            row = remote.get(f'rank{rank}/{name}')
            lfs = getattr(row, 'lfs', None)
            lfs_sha = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
            if (row is None or row.size != expected['bytes']
                    or (name.endswith('.bin') and lfs_sha != expected['lfs_sha256'])
                    or (not name.endswith('.bin') and row.blob_id != expected['blob_id'])):
                raise ValueError('The complete pinned Engram bundle does not match its published identities.')


def _reuse_recorded_files(root: Path, work: Path, rank: int, bundle: dict) -> None:
    receipt_path = root / 'vllm-amd-engram-acquisition.json'
    if not receipt_path.is_file():
        return
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('status') != 'pinned_engram_acquisition_passed'
            or receipt.get('repository') != bundle['repository']
            or receipt.get('revision') != bundle['revision'] or receipt.get('rank') != rank
            or receipt.get('manifest_sha256') != bundle['ranks'][str(rank)]['manifest_sha256']):
        return
    stage = work / f'rank{rank}'
    stage.mkdir(exist_ok=True)
    for name in NAMES[:2]:
        source = root / 'engram' / name
        if (not source.is_file() or source.is_symlink()
                or _identity(source) != receipt.get('files', {}).get(name)):
            continue  # The native client repairs missing/changed files; do not seed them.
        if not (stage / name).exists():
            os.link(source, stage / name)
    _write_json(work / 'verified-acquisition-seed.json', receipt)


def _verified_native_metadata(work: Path, rank: int, part: dict, revision: str, reader) -> dict:
    result = {}
    for name in NAMES:
        expected = part['files'][name]
        metadata = reader(work, f'rank{rank}/{name}')
        etag = expected['lfs_sha256'] if name.endswith('.bin') else expected['blob_id']
        if metadata is None or metadata.commit_hash != revision or metadata.etag != etag:
            raise ValueError('Engram acquisition needs successful pinned Hub metadata. Reconnect and retry.')
        if _identity(work / f'rank{rank}' / name)['size'] != expected['bytes']:
            raise ValueError('An Engram table download is incomplete.')
        result[name] = {'commit': metadata.commit_hash, 'etag': metadata.etag}
    return result


def _prepared_role(root: Path, rank: int, profile: dict) -> None:
    for name, size in profile['expected_files'].items():
        if _identity(root / name)['size'] != (size if rank == 0 else 0):
            raise ValueError('Choose the prepared checkpoint matching this node role.')
    storage_path = root / 'vllm-amd-storage.json'
    storage = json.loads(storage_path.read_text()) if storage_path.is_file() else {}
    if storage and (storage.get('rank') != rank or storage.get('revision') != profile['revision']
                    or storage.get('index_sha256') != profile['index_sha256']):
        raise ValueError('The prepared checkpoint belongs to another node or model revision.')
    if rank == 1 and (storage.get('schema_version') != 1
            or set(storage.get('files', {})) != set(profile['expected_files'])):
        raise ValueError('Prepare the worker checkpoint and its peer shard map first.')


def seed_from_upload(directory: Path, rank: int, source: Path, upload: dict) -> None:
    """Reuse the publisher's unchanged verified files without allocating a second copy."""
    bundle = load_bundle()
    part = bundle['ranks'][str(rank)]
    if (upload.get('status') != 'partition_upload_complete' or upload.get('rank') != rank
            or upload.get('repository') != bundle['repository']):
        raise ValueError('Select the successful upload receipt for this Engram partition.')
    root, source = directory.expanduser().resolve(), source.expanduser().resolve()
    _prepared_role(root, rank, ds41_profile())
    if hashlib.sha256((source / NAMES[-1]).read_bytes()).hexdigest() != part['manifest_sha256']:
        raise ValueError('The existing Engram manifest belongs to another partition.')
    work = root.parent / ('.' + root.name + '-engram-download')
    stage = work / f'rank{rank}'
    stage.mkdir(parents=True, exist_ok=True)
    for name in NAMES[:2]:
        published = upload.get('published_files', {}).get(name, {})
        expected = part['files'][name]
        if (published.get('lfs_sha256') != expected['lfs_sha256'] or published.get('bytes') != expected['bytes']
                or _identity(source / name) != upload.get('files_after', {}).get(name)):
            raise ValueError('The existing tables changed since the verified native upload.')
        if (stage / name).exists():
            if not os.path.samefile(source / name, stage / name):
                raise ValueError('The download staging directory already contains another table.')
        else:
            os.link(source / name, stage / name)
    _write_json(work / 'verified-upload-seed.json', {'repository': bundle['repository'],
        'revision': bundle['revision'], 'rank': rank, 'native_upload_receipt': upload})


def _require_download_space(work: Path, rank: int, bundle: dict, reader) -> None:
    part = bundle['ranks'][str(rank)]
    seed_path = work / 'verified-upload-seed.json'
    seed = json.loads(seed_path.read_text()) if seed_path.is_file() else {}
    upload = seed.get('native_upload_receipt', {})
    seed_valid = (seed.get('repository') == bundle['repository'] and seed.get('revision') == bundle['revision']
        and seed.get('rank') == rank and upload.get('status') == 'partition_upload_complete'
        and upload.get('rank') == rank and upload.get('repository') == bundle['repository'])
    prior_path = work / 'verified-acquisition-seed.json'
    prior = json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    prior_valid = (prior.get('status') == 'pinned_engram_acquisition_passed'
        and prior.get('repository') == bundle['repository'] and prior.get('revision') == bundle['revision']
        and prior.get('rank') == rank)
    needed = part['files'][NAMES[-1]]['bytes']
    for name in NAMES[:2]:
        path = work / f'rank{rank}' / name
        expected = part['files'][name]
        reused = False
        if path.is_file() and not path.is_symlink() and path.stat().st_size == expected['bytes']:
            metadata = reader(work, f'rank{rank}/{name}')
            if path.stat().st_nlink > 1 and metadata is not None and metadata.etag != expected['lfs_sha256']:
                raise ValueError('Cached metadata conflicts with a verified hardlink seed. Use a clean Engram staging directory.')
            reused = metadata is not None and metadata.commit_hash == bundle['revision'] and metadata.etag == expected['lfs_sha256']
            if not reused and seed_valid:
                row = upload.get('published_files', {}).get(name, {})
                reused = (row.get('bytes') == expected['bytes'] and row.get('lfs_sha256') == expected['lfs_sha256']
                          and _identity(path) == upload.get('files_after', {}).get(name))
            if not reused and prior_valid:
                row = prior.get('native_download_metadata', {}).get(name, {})
                reused = (row == {'commit': bundle['revision'], 'etag': expected['lfs_sha256']}
                          and _identity(path) == prior.get('files', {}).get(name))
            if path.stat().st_nlink > 1 and not reused:
                raise ValueError('An existing hardlink has no matching native verification. Use a clean Engram staging directory.')
        if not reused:
            needed += expected['bytes']
    free = shutil.disk_usage(work).free
    if free < needed + 64 * 1024**2:
        raise ValueError(f'Engram acquisition needs {needed:,} additional bytes; {free:,} are free. Free space or reuse verified existing tables.')


def _finish_install(root: Path, work: Path, rank: int, bundle: dict, options, intent: dict) -> dict:
    receipt = intent['receipt']
    if (receipt['repository'], receipt['revision'], receipt['rank'], receipt['manifest_sha256']) != (
            bundle['repository'], bundle['revision'], rank, bundle['ranks'][str(rank)]['manifest_sha256']):
        raise ValueError('The pending Engram installation belongs to another partition or revision.')
    target, stage = root / 'engram', work / f'rank{rank}'
    def matches(path):
        return path.is_dir() and set(p.name for p in path.iterdir()) == set(NAMES) and all(
            _identity(path / name) == receipt['files'][name] for name in NAMES)
    if not matches(target):
        if not matches(stage) or (target.exists() and any(target.iterdir())):
            raise ValueError('The pending Engram files changed. Inspect the saved installation before retrying.')
        os.replace(stage, target)  # One atomic rename into an absent or empty destination.
        _sync_directory(root)
        _sync_directory(work)
    validate_amd_checkpoint(root, options)
    receipt['checked'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _write_json(root / 'vllm-amd-engram-acquisition.json', receipt)
    (root / '.engram-acquisition-intent.json').unlink(missing_ok=True)
    _sync_directory(root)
    return receipt


def _acquire_locked(directory: Path, rank: int) -> dict:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub._local_folder import read_download_metadata
    bundle = load_bundle()
    options = _node_options(rank)
    root = directory.expanduser().resolve()
    profile = ds41_profile()
    # Refuse a different checkpoint before acquiring its large companion tables.
    for name, digest in {**profile['expected_metadata'], 'model.safetensors.index.json': profile['index_sha256']}.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Prepare the pinned DeepSeek native checkpoint first.')
    _prepared_role(root, rank, profile)
    _online_bundle(HfApi(), bundle)
    work = root.parent / ('.' + root.name + '-engram-download')
    work.mkdir(parents=True, exist_ok=True)
    intent_path = root / '.engram-acquisition-intent.json'
    if intent_path.is_file():
        return _finish_install(root, work, rank, bundle, options, json.loads(intent_path.read_text()))
    _reuse_recorded_files(root, work, rank, bundle)
    _require_download_space(work, rank, bundle, read_download_metadata)
    part = bundle['ranks'][str(rank)]
    patterns = [f'rank{rank}/{name}' for name in NAMES]
    before = {name: _identity(work / f'rank{rank}' / name) for name in NAMES
              if (work / f'rank{rank}' / name).is_file()}
    snapshot_download(bundle['repository'], revision=bundle['revision'], local_dir=work,
                      allow_patterns=patterns)
    # A fresh small manifest plus online identities and native cache metadata
    # distinguish pinned acquisition from the client's offline-existing fallback.
    hf_hub_download(bundle['repository'], filename=patterns[-1], revision=bundle['revision'],
                    local_dir=work, force_download=True)
    stage = work / f'rank{rank}'
    if set(path.name for path in stage.iterdir()) != set(NAMES):
        raise ValueError('The downloaded Engram directory contains unexpected files.')
    cache = _verified_native_metadata(work, rank, part, bundle['revision'], read_download_metadata)
    if hashlib.sha256((stage / NAMES[-1]).read_bytes()).hexdigest() != part['manifest_sha256']:
        raise ValueError('The downloaded Engram manifest belongs to another partition or revision.')
    readiness = validate_amd_checkpoint(root, options, engram_directory=stage)
    target = root / 'engram'
    unchanged = target.is_dir() and all((target / name).is_file() for name in NAMES)
    if unchanged:
        unchanged = (all(os.path.samefile(stage / name, target / name) for name in NAMES[:2])
                     and (stage / NAMES[-1]).read_bytes() == (target / NAMES[-1]).read_bytes())
    receipt = {'status': 'pinned_engram_acquisition_passed',
        'checked': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'repository': bundle['repository'], 'revision': bundle['revision'], 'rank': rank,
        'manifest_sha256': part['manifest_sha256'], 'native_download_metadata': cache,
        'files': {name: _identity(target / name if unchanged else stage / name) for name in NAMES},
        'preexisting_staged_files': before, 'checked_rows': readiness.checked_engram_rows,
        'integrity': 'Native Hub client LFS verification/cache adoption; no separate payload hash scan',
        'scope': 'Pinned online acquisition and staged row validation; not necessarily a full network retransfer'}
    if unchanged:
        validate_amd_checkpoint(root, options)
        _write_json(root / 'vllm-amd-engram-acquisition.json', receipt)
        return receipt
    if target.exists() and any(target.iterdir()):
        raise ValueError('Choose a new prepared checkpoint directory; existing Engram tables are preserved.')
    intent = {'status': 'ready_to_install', 'receipt': receipt}
    _write_json(intent_path, intent)
    return _finish_install(root, work, rank, bundle, options, intent)


def acquire(directory: Path, rank: int) -> dict:
    root = directory.expanduser().resolve()
    with (root / '.engram-acquisition.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Engram acquisition is already running for this checkpoint.') from error
        return _acquire_locked(root, rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--rank', required=True, type=int, choices=(0, 1))
    args = parser.parse_args()
    print(json.dumps(acquire(args.checkpoint, args.rank), indent=2), flush=True)


if __name__ == '__main__':
    main()
