"""Prepare unchanged native QFN/GLM Flash shards and explicit USB4 peer references."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .amd_acquisition import shard_placement
from .amd_profiles import checkpoint_profile
from .amd_readiness import _safetensors


def prepare(source: Path, destination: Path, rank: int, placement=None, *, profile_id="qwen38") -> dict:
    if rank not in (0, 1):
        raise ValueError('Choose the API node or worker node.')
    source, destination = source.expanduser().resolve(), destination.expanduser().resolve()
    if source == destination or source in destination.parents:
        raise ValueError('Choose a separate prepared checkpoint directory beside the original snapshot.')
    if destination.exists():
        raise ValueError('Choose a new prepared checkpoint directory; existing checkpoints are preserved.')
    if profile_id not in {'qwen38','glm53'}:
        raise ValueError('Choose a native QFN or GLM Flash checkpoint profile.')
    spec = checkpoint_profile(profile_id)
    selected = shard_placement(placement, spec)
    local = set(selected[f'rank{rank}'])
    metadata = {}
    for name, expected in spec['expected_metadata'].items():
        data = (source/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Use the pinned original model metadata: {name}')
        metadata[name] = data
    index = json.loads(metadata['model.safetensors.index.json'])
    if set(index['weight_map'].values()) != set(spec['expected_files']):
        raise ValueError('The native model index differs from the selected profile.')
    grouped = {}
    for name, filename in index['weight_map'].items():
        grouped.setdefault(filename, set()).add(name)
    identities = {}
    for name in sorted(local):
        path = source/name
        if path.is_symlink():
            raise ValueError('Use the downloaded original snapshot files.')
        _safetensors(path, spec['expected_files'][name], grouped[name])
        st = path.stat()
        identities[name] = {'device': st.st_dev, 'inode': st.st_ino, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(row['device'] != destination.parent.stat().st_dev for row in identities.values()):
        raise ValueError('Place the prepared checkpoint on the original weights filesystem.')
    staging = Path(tempfile.mkdtemp(prefix='.'+destination.name+'.preparing-', dir=destination.parent))
    print(f'Preparing checkpoint in {staging}', flush=True)
    remote = set(spec['expected_files']) - local
    try:
        for name, data in metadata.items():
            (staging/name).write_bytes(data)
        for name in sorted(local):
            os.link(source/name, staging/name)
            st = (staging/name).stat()
            if {'device': st.st_dev, 'inode': st.st_ino, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns} != identities[name]:
                raise ValueError('An original shard changed during preparation.')
        for name in remote:
            (staging/name).touch(exist_ok=False)
        def write(name, data):
            (staging/name).write_text(json.dumps(data, indent=2)+'\n')
        write('.strix_remote.json', {name: f'http://127.0.0.1:18999/{name}' for name in sorted(remote)})
        write('vllm-amd-storage.json', {'schema_version': 1, 'revision': spec['revision'], 'rank': rank,
              'index_sha256': spec['index_sha256'], 'files': {name: {'source': 'peer', 'owner_rank': 1-rank,
              'size_bytes': spec['expected_files'][name]} for name in sorted(remote)}})
        result = {'status': 'prepared', 'profile_id': profile_id, 'repository': spec['repository'],
                  'revision': spec['revision'], 'rank': rank, 'source': str(source), 'prepared': str(destination),
                  'placement': selected, 'local_files': identities, 'metadata_changed': False,
                  'finished': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        write('vllm-amd-pair-preparation.json', result)
        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('qwen38','glm53'), default='qwen38')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--rank', type=int, choices=(0, 1), required=True)
    parser.add_argument('--placement', type=Path)
    parser.add_argument('--placement-sha256')
    args = parser.parse_args()
    placement = None
    if args.placement:
        data = args.placement.read_bytes()
        if args.placement_sha256 and hashlib.sha256(data).hexdigest() != args.placement_sha256:
            raise ValueError('Shard placement changed after confirmation. Review it and prepare again.')
        placement = json.loads(data)
    print(json.dumps(prepare(args.source, args.prepared, args.rank, placement, profile_id=args.profile), indent=2), flush=True)


if __name__ == '__main__':
    main()
