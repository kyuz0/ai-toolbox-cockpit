"""Prepare the pinned native REAP checkpoint with the stock split-shard layout."""
import argparse
import datetime
import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile

from .amd_acquisition import shard_placement
from .amd_profiles import checkpoint_profile
from .amd_readiness import _safetensors

ORIGINAL_CONFIG_SHA256 = '6229de981bdd4493c759635fc23c59fc7f3773968ceb0f0bcc30f416fde713e6'


def prepare(source: Path, destination: Path, rank: int, placement: Path | dict | None = None) -> dict:
    if rank not in (0, 1):
        raise ValueError('Choose the API node or worker node.')
    source, destination = source.expanduser().resolve(), destination.expanduser().resolve()
    if source == destination or source in destination.parents:
        raise ValueError('Choose a separate prepared checkpoint directory beside the original snapshot.')
    if destination.exists():
        raise ValueError('Choose a new prepared checkpoint directory; existing checkpoints are preserved.')
    spec = checkpoint_profile('glm53reap')
    selected = shard_placement(placement, spec)
    local = set(selected[f'rank{rank}'])
    metadata = {}
    for name, digest in spec['expected_metadata'].items():
        data = (source / name).read_bytes()
        expected = ORIGINAL_CONFIG_SHA256 if name == 'config.json' else digest
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Use the pinned original REAP metadata: {name}')
        metadata[name] = data
    original = json.loads(metadata['config.json'])
    if original.get('model_type') != 'glm_moe_dsa' or original.get('quantization_config') != {'bits': 4, 'group_size': 64}:
        raise ValueError('Select the native MLX 4-bit group-64 checkpoint.')
    config = json.loads(metadata['config.json'])
    config['quantization_config']['quant_method'] = 'strix_mlx4'
    encoded = (json.dumps(config, indent=2, ensure_ascii=False) + '\n').encode()
    if hashlib.sha256(encoded).hexdigest() != spec['expected_metadata']['config.json']:
        raise ValueError('Prepared configuration differs from the qualified REAP configuration.')
    index = json.loads(metadata['model.safetensors.index.json'])
    if set(index['weight_map'].values()) != set(spec['expected_files']):
        raise ValueError('The native checkpoint index differs from the selected profile.')
    identities = {}
    for name in sorted(local):
        path = source / name
        if path.is_symlink():
            raise ValueError('Use the downloaded original snapshot files.')
        names = {key for key, value in index['weight_map'].items() if value == name}
        _safetensors(path, spec['expected_files'][name], names)
        stat = path.stat()
        identities[name] = {'device': stat.st_dev, 'inode': stat.st_ino, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(row['device'] != destination.parent.stat().st_dev for row in identities.values()):
        raise ValueError('Place the prepared checkpoint on the original weights filesystem to reuse their files.')
    # The directory is published only after every source and output check succeeds.
    # An interrupted staging directory contains hardlinks and small metadata only.
    staging = Path(tempfile.mkdtemp(prefix='.' + destination.name + '.preparing-', dir=destination.parent))
    print(f'Preparing checkpoint in {staging}', flush=True)
    try:
        remote = set(spec['expected_files']) - local
        for name, data in metadata.items():
            (staging / name).write_bytes(encoded if name == 'config.json' else data)
        for name in sorted(local):
            os.link(source / name, staging / name)
            stat = (staging / name).stat()
            actual = {'device': stat.st_dev, 'inode': stat.st_ino, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
            if actual != identities[name]:
                raise ValueError('An original shard changed during preparation.')
        for name in remote:
            (staging / name).touch(exist_ok=False)
        def write(name, value):
            (staging / name).write_text(json.dumps(value, indent=2) + '\n')
        write('.strix_remote.json', {name: f'http://127.0.0.1:18999/{name}' for name in sorted(remote)})
        write('vllm-amd-storage.json', {
            'schema_version': 1, 'revision': spec['revision'], 'rank': rank, 'index_sha256': spec['index_sha256'],
            'files': {name: {'source': 'peer', 'owner_rank': 1-rank, 'size_bytes': spec['expected_files'][name]} for name in sorted(remote)},
        })
        result = {'status': 'prepared', 'repository': spec['repository'], 'revision': spec['revision'],
                  'rank': rank, 'source': str(source), 'prepared': str(destination),
                  'placement': selected, 'local_files': identities,
                  'original_config_sha256': ORIGINAL_CONFIG_SHA256,
                  'prepared_config_sha256': spec['expected_metadata']['config.json'],
                  'finished': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write('vllm-amd-reap-preparation.json', result)
        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging)  # Only the private directory created by this invocation.
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--placement', type=Path)
    parser.add_argument('--placement-sha256')
    args = parser.parse_args()
    placement = None
    if args.placement is not None:
        raw = args.placement.read_bytes()
        if args.placement_sha256 and hashlib.sha256(raw).hexdigest() != args.placement_sha256:
            raise ValueError('Shard placement changed after confirmation. Review it and prepare again.')
        placement = json.loads(raw)
    print(json.dumps(prepare(args.source, args.prepared, args.rank, placement), indent=2), flush=True)


if __name__ == '__main__':
    main()
