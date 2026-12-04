import copy
import json
import hashlib
import os
import struct
from types import SimpleNamespace

import pytest

from ai_toolbox_cockpit.backends.vllm.amd_native_prepare import prepared_index, preparation_spec, projection_header, _range


def index_fixture():
    spec = copy.deepcopy(preparation_spec())
    mapping = {'mtp.test': 'model-00001-of-00048.safetensors'}
    removed_bytes = 0
    for item in spec['projections']:
        for name, value in item['source_header'].items():
            if name == '__metadata__':
                continue
            mapping[name] = item['source_file']
            if '.engram.embed.' in name:
                removed_bytes += value['data_offsets'][1] - value['data_offsets'][0]
    spec.update(prepared_tensors=9, mtp_tensors=1, prepared_payload_bytes=100)
    return {'metadata': {'total_size': removed_bytes + 100}, 'weight_map': mapping}, spec


def test_filtered_index_keeps_mtp_and_redirects_all_eight_native_projection_tensors():
    original, spec = index_fixture()
    result = prepared_index(original, spec)
    assert result['metadata']['total_size'] == 100
    assert len(result['weight_map']) == 9
    assert result['weight_map']['mtp.test'] == original['weight_map']['mtp.test']
    assert not any('.engram.embed.' in key for key in result['weight_map'])
    for layer in (1, 14):
        assert list(result['weight_map'].values()).count(f'engram-projections-L{layer}.safetensors') == 4


def test_missing_native_source_tensor_rejected():
    original, spec = index_fixture()
    del original['weight_map']['layers.1.engram.embed.weight']
    with pytest.raises(ValueError, match='missing the pinned native tensors'):
        prepared_index(original, spec)


def test_changed_tensor_or_payload_coverage_rejected():
    original, spec = index_fixture()
    original['metadata']['total_size'] += 1
    with pytest.raises(ValueError, match='tensor coverage'):
        prepared_index(original, spec)


def test_projection_files_preserve_four_native_tensors_without_embedding_payload():
    spec = preparation_spec()
    for item in spec['projections']:
        prefix, tensors = projection_header(item, spec['revision'])
        assert len(prefix) + item['tail_length'] == 157522408
        assert len(tensors) == 4 and not any('.embed.' in name for name in tensors)
        assert min(value['data_offsets'][0] for value in tensors.values()) == 0
        for name, value in tensors.items():
            original = item['source_header'][name]
            assert value['dtype'] == original['dtype'] and value['shape'] == original['shape']


@pytest.mark.parametrize('status,content_range', [(200, None), (206, 'bytes 0-1/999')])
def test_range_reader_refuses_full_or_wrong_shard_response_before_reading(monkeypatch, status, content_range):
    class Response:
        headers = {'Content-Range': content_range}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, count): pytest.fail('An unbounded/mismatched response must never be read')
    response = Response()
    response.status = status
    monkeypatch.setattr('urllib.request.urlopen', lambda *args, **kwargs: response)
    spec = preparation_spec()
    with pytest.raises(ValueError, match='exact projection range'):
        _range(spec['projections'][0], spec, 0, 8)


@pytest.mark.parametrize('kind', ['hardlink', 'symlink'])
def test_atomic_metadata_write_cannot_modify_original_through_existing_link(tmp_path, kind):
    from ai_toolbox_cockpit.backends.vllm.amd_engram import _atomic_bytes
    source = tmp_path / 'original-index.json'
    target = tmp_path / 'prepared-index.json'
    source.write_bytes(b'original upstream index')
    if kind == 'hardlink': os.link(source, target)
    else: target.symlink_to(source)
    _atomic_bytes(target, b'filtered prepared index')
    assert source.read_bytes() == b'original upstream index'
    assert target.read_bytes() == b'filtered prepared index'
    assert not target.is_symlink() and not os.path.samefile(source, target)


def test_projection_resume_recovers_verified_intent_without_refetch(tmp_path, monkeypatch):
    from ai_toolbox_cockpit.backends.vllm import amd_native_prepare as module
    from ai_toolbox_cockpit.backends.vllm.amd_engram import _write_json
    header = {f'layers.1.engram.proj{i}.weight': {'dtype': 'F32', 'shape': [1],
               'data_offsets': [i * 4, (i + 1) * 4]} for i in range(4)}
    raw_header = json.dumps(header).encode()
    payload = bytes(range(16))
    spec = {'revision': 'a' * 40}
    item = dict(layer=1, source_header=header, source_header_bytes=len(raw_header),
                tail_offset=8 + len(raw_header), tail_length=len(payload),
                tail_sha256=hashlib.sha256(payload).hexdigest())
    prefix, _ = module.projection_header(item, spec['revision'])
    item['output_sha256'] = hashlib.sha256(prefix + payload).hexdigest()
    remote = struct.pack('<Q', len(raw_header)) + raw_header + payload
    monkeypatch.setattr(module, '_range', lambda item, spec, start, count: remote[start:start + count])
    state = {'projections': {}}
    marker = tmp_path / 'state.json'
    save = lambda: _write_json(marker, state)
    replace = os.replace
    def interrupt(source, destination):
        if str(destination).endswith('engram-projections-L1.safetensors'):
            raise KeyboardInterrupt()
        return replace(source, destination)
    monkeypatch.setattr(os, 'replace', interrupt)
    with pytest.raises(KeyboardInterrupt): module._projection(tmp_path, item, spec, state, save)
    assert not (tmp_path / 'engram-projections-L1.safetensors').exists()
    state = json.loads(marker.read_text())
    assert state['projection_intents']
    monkeypatch.setattr(os, 'replace', replace)
    monkeypatch.setattr(module, '_range', lambda *args: pytest.fail('Verified projection must not be fetched again'))
    module._projection(tmp_path, item, spec, state, save)
    assert (tmp_path / 'engram-projections-L1.safetensors').read_bytes() == prefix + payload
    assert not state['projection_intents']
