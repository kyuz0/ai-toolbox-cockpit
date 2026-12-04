"""Reproduce the qualified native DeepSeek checkpoint without its GGUF donor."""
import argparse
import datetime
import hashlib
from importlib import resources
import json
import os
from pathlib import Path
import struct
import tempfile
import time
import urllib.error
import urllib.request

from .amd import ds41_profile
from .amd_engram import _identity, _write_json, _atomic_bytes, _sync_directory
from .amd_readiness import _safetensors


def preparation_spec() -> dict:
    spec = json.loads(resources.files('ai_toolbox_cockpit').joinpath('assets/vllm-amd-native-preparation.json').read_text())
    profile = ds41_profile()
    if (spec['repository'], spec['revision']) != (profile['repository'], profile['revision']):
        raise ValueError('Use the pinned DeepSeek native preparation recipe.')
    return spec


def projection_header(item: dict, revision: str) -> tuple[bytes, dict]:
    keep = {name: dict(value) for name, value in item['source_header'].items()
            if name != '__metadata__' and '.embed.' not in name}
    if len(keep) != 4:
        raise ValueError('The native projection header differs from the selected model.')
    first = min(value['data_offsets'][0] for value in keep.values())
    for value in keep.values():
        value['data_offsets'] = [offset - first for offset in value['data_offsets']]
    encoded = json.dumps({'__metadata__': {'format': 'pt', 'source_revision': revision}, **keep},
                         separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    return struct.pack('<Q', len(encoded)) + encoded, keep


def prepared_index(original: dict, spec: dict) -> dict:
    mapping = original['weight_map']
    omitted = {f'layers.{layer}.engram.embed.{kind}' for layer in (1, 14) for kind in ('weight', 'scale')}
    redirects = {}
    excluded_bytes = 0
    for item in spec['projections']:
        _, tensors = projection_header(item, spec['revision'])
        redirects.update({name: f'engram-projections-L{item["layer"]}.safetensors' for name in tensors})
        excluded_bytes += sum(value['data_offsets'][1] - value['data_offsets'][0]
                              for name, value in item['source_header'].items() if name in omitted)
    if not omitted.issubset(mapping) or not redirects.keys() <= mapping.keys():
        raise ValueError('The source index is missing the pinned native tensors.')
    selected = {name: redirects.get(name, filename) for name, filename in mapping.items() if name not in omitted}
    payload = original['metadata']['total_size'] - excluded_bytes
    if (payload != spec['prepared_payload_bytes'] or len(selected) != spec['prepared_tensors']
            or sum(name.startswith('mtp.') for name in selected) != spec['mtp_tensors']):
        raise ValueError('The prepared native tensor coverage differs from the qualified checkpoint.')
    return {'metadata': {**original.get('metadata', {}), 'total_size': payload}, 'weight_map': selected}


def _range(item: dict, spec: dict, start: int, count: int) -> bytes:
    url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{item['source_file']}"
    expected = f"bytes {start}-{start + count - 1}/{item['source_bytes']}"
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{start + count - 1}'})
            with urllib.request.urlopen(request, timeout=300) as response:
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError('The source refused the exact projection range; no full shard was downloaded.')
                data = response.read(count + 1)
            if len(data) != count:
                raise OSError('Incomplete native projection range.')
            return data
        except (OSError, urllib.error.URLError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def _projection(destination: Path, item: dict, spec: dict, state: dict, save) -> None:
    name = f'engram-projections-L{item["layer"]}.safetensors'
    path = destination / name
    prefix, tensors = projection_header(item, spec['revision'])
    intents = state.setdefault('projection_intents', {})
    pending = intents.get(name)
    if pending:
        temporary = destination / pending['temporary']
        if temporary.parent != destination or pending['output_sha256'] != item['output_sha256']:
            raise ValueError('The interrupted projection belongs to another preparation.')
        if path.exists():
            if _identity(path) != pending['identity']:
                raise ValueError('The interrupted projection file changed.')
        elif temporary.exists():
            if _identity(temporary) != pending['identity']:
                raise ValueError('The interrupted projection temporary file changed.')
            os.replace(temporary, path)
            _sync_directory(destination)
        else:
            del intents[name]
            save()
            pending = None
        if pending:
            state['projections'][name] = {'output_sha256': item['output_sha256'], 'identity': _identity(path)}
            del intents[name]
            save()
    previous = state['projections'].get(name)
    if path.exists():
        if (not previous or previous['output_sha256'] != item['output_sha256']
                or _identity(path) != previous['identity']):
            raise ValueError('An existing projection lacks matching preparation evidence. Choose an empty checkpoint directory.')
        return
    raw_size = _range(item, spec, 0, 8)
    if struct.unpack('<Q', raw_size)[0] != item['source_header_bytes']:
        raise ValueError('The pinned source header size changed.')
    if json.loads(_range(item, spec, 8, item['source_header_bytes'])) != item['source_header']:
        raise ValueError('The pinned source tensor header changed.')
    payload_hash, output_hash = hashlib.sha256(), hashlib.sha256(prefix)
    with tempfile.NamedTemporaryFile('wb', dir=destination, prefix='.' + name + '.', suffix='.part', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(prefix)
        offset = 0
        while offset < item['tail_length']:
            count = min(8 * 1024**2, item['tail_length'] - offset)
            data = _range(item, spec, item['tail_offset'] + offset, count)
            stream.write(data)
            payload_hash.update(data)
            output_hash.update(data)
            offset += count
            print(f"Native layer{item['layer']} projections: {offset:,}/{item['tail_length']:,} bytes", end='\r', flush=True)
        stream.flush()
        os.fsync(stream.fileno())
    print(flush=True)
    if payload_hash.hexdigest() != item['tail_sha256'] or output_hash.hexdigest() != item['output_sha256']:
        raise ValueError('Derived projection bytes differ from the pinned native reference.')
    _safetensors(temporary, len(prefix) + item['tail_length'], set(tensors))
    intents[name] = {'temporary': temporary.name, 'identity': _identity(temporary),
                     'output_sha256': output_hash.hexdigest()}
    save()
    os.replace(temporary, path)
    _sync_directory(destination)
    state['projections'][name] = {'output_sha256': output_hash.hexdigest(), 'identity': _identity(path)}
    del intents[name]
    save()


def prepare(source: Path, destination: Path, rank: int) -> dict:
    if rank not in (0, 1):
        raise ValueError('Choose the API node or worker node.')
    source, destination = source.expanduser().resolve(), destination.expanduser().resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Choose a separate prepared checkpoint directory beside the original snapshot.')
    spec, profile = preparation_spec(), ds41_profile()
    original_bytes = (source / 'model.safetensors.index.json').read_bytes()
    if hashlib.sha256(original_bytes).hexdigest() != spec['source_index_sha256']:
        raise ValueError('Download the pinned original DeepSeek index first.')
    for name, digest in profile['expected_metadata'].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Download the pinned original metadata: {name}')
    index = prepared_index(json.loads(original_bytes), spec)
    encoded = (json.dumps(index, indent=2) + '\n').encode()
    if hashlib.sha256(encoded).hexdigest() != profile['index_sha256']:
        raise ValueError('The prepared index differs from the qualified checkpoint.')
    if set(index['weight_map'].values()) != set(profile['expected_files']):
        raise ValueError('The prepared shard set differs from the qualified checkpoint.')
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'vllm-amd-checkpoint-preparation.json'
    if marker.exists():
        state = json.loads(marker.read_text())
        if any(state.get(key) != value for key, value in dict(repository=spec['repository'], revision=spec['revision'],
                rank=rank, source_directory=str(source)).items()):
            raise ValueError('This directory belongs to another checkpoint preparation.')
    else:
        if any(destination.iterdir()):
            raise ValueError('Choose an empty prepared checkpoint directory; existing checkpoints are preserved.')
        state = dict(status='preparing', repository=spec['repository'], revision=spec['revision'], rank=rank,
                     source_directory=str(source), projections={})
    save = lambda: _write_json(marker, state)
    save()
    if rank == 0:
        if source.stat().st_dev != destination.stat().st_dev:
            raise ValueError('Place the prepared checkpoint on the original snapshot filesystem to reuse its weights.')
        for name, expected_size in profile['expected_files'].items():
            if not name.startswith('engram-projections-'):
                tensors = {key for key, value in index['weight_map'].items() if value == name}
                _safetensors(source / name, expected_size, tensors)
        for item in spec['projections']:
            _projection(destination, item, spec, state, save)
    for name, expected_size in profile['expected_files'].items():
        output = destination / name
        if rank == 0 and not name.startswith('engram-projections-'):
            original = source / name
            if output.exists() and not os.path.samefile(original, output):
                raise ValueError('An existing prepared shard does not match its original hardlink.')
            if not output.exists():
                os.link(original, output)
        elif rank == 1:
            if output.exists() and (output.is_symlink() or output.stat().st_size != 0):
                raise ValueError('The worker checkpoint contains an unexpected local shard.')
            if not output.exists():
                output.touch()
    for name in profile['expected_metadata']:
        _atomic_bytes(destination / name, (source / name).read_bytes())
    _atomic_bytes(destination / 'model.safetensors.index.json', encoded)
    peer = {name: f'http://127.0.0.1:18999/{name}' for name in profile['expected_files']} if rank else {}
    _write_json(destination / '.strix_remote.json', peer)
    _write_json(destination / 'vllm-amd-storage.json', {'schema_version': 1, 'rank': rank,
        'revision': spec['revision'], 'index_sha256': profile['index_sha256'], 'files': {
            name: {'source': 'peer', 'owner_rank': 0, 'size_bytes': profile['expected_files'][name]} for name in peer}})
    state.update(status='native_checkpoint_preparation_complete',
        checked=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        index_sha256=profile['index_sha256'], indexed_tensors=spec['prepared_tensors'], mtp_tensors=spec['mtp_tensors'],
        files={name: _identity(destination / name) for name in profile['expected_files']},
        scope='Exact native checkpoint view; acquire the per-node Engram companion before serving')
    save()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--rank', required=True, choices=(0, 1), type=int)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.prepared, args.rank), indent=2), flush=True)


if __name__ == '__main__':
    main()
