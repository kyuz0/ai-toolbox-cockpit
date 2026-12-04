import hashlib
import json
from pathlib import Path
import struct

import pytest

from ai_toolbox_cockpit.backends.vllm import amd_reap_prepare as module
from ai_toolbox_cockpit.backends.vllm.amd import AmdNodeOptions
from ai_toolbox_cockpit.backends.vllm.amd_acquisition import download_entry
from ai_toolbox_cockpit.backends.vllm.amd_profiles import checkpoint_profile
from ai_toolbox_cockpit.backends.vllm.amd_readiness import validate_amd_checkpoint
from ai_toolbox_cockpit.catalog.loader import load_model_catalog


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(tmp_path, monkeypatch):
    original = {'model_type': 'glm_moe_dsa', 'quantization_config': {'bits': 4, 'group_size': 64}}
    encoded = json.dumps(original).encode()
    original['quantization_config']['quant_method'] = 'strix_mlx4'
    prepared = (json.dumps(original, indent=2) + '\n').encode()
    weights = {}
    for key in ('a', 'b'):
        header = json.dumps({key: {'dtype': 'U32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
        weights[key + '.safetensors'] = struct.pack('<Q', len(header)) + header + b'1234'
    index = json.dumps({'weight_map': {key: key+'.safetensors' for key in ('a', 'b')}}).encode()
    metadata = {'config.json': encoded, 'model.safetensors.index.json': index, 'tokenizer.json': b'{}'}
    spec = {'repository': 'fixture/reap', 'revision': 'a'*40,
            'expected_metadata': {name: digest(prepared if name == 'config.json' else data) for name, data in metadata.items()},
            'expected_files': {name: len(data) for name, data in weights.items()},
            'index_sha256': digest(index), 'default_shard_placement': {'rank0': ['a.safetensors'], 'rank1': ['b.safetensors']}}
    monkeypatch.setattr(module, 'checkpoint_profile', lambda _: spec)
    monkeypatch.setattr(module, 'ORIGINAL_CONFIG_SHA256', digest(encoded))
    for rank, local in ((0, 'a.safetensors'), (1, 'b.safetensors')):
        source = tmp_path / f'source{rank}'
        source.mkdir()
        for name, data in metadata.items():
            (source/name).write_bytes(data)
        (source/local).write_bytes(weights[local])
    return spec, encoded


def test_both_roles_preserve_originals_and_use_complementary_peer_shards(tmp_path, monkeypatch):
    spec, original = fixture(tmp_path, monkeypatch)
    for rank in (0, 1):
        source, destination = tmp_path/f'source{rank}', tmp_path/f'prepared{rank}'
        result = module.prepare(source, destination, rank)
        assert result['placement'] == spec['default_shard_placement']
        assert (source/'config.json').read_bytes() == original
        assert (source/'config.json').stat().st_ino != (destination/'config.json').stat().st_ino
        for name in spec['default_shard_placement'][f'rank{rank}']:
            assert (source/name).samefile(destination/name)
        options = AmdNodeOptions(profile_id='glm53reap', role='head' if rank == 0 else 'worker',
                                 coordinator='192.0.2.1', local_address=f'192.0.2.{rank+1}',
                                 control_interface='eth0', speculation='baseline')
        ready = validate_amd_checkpoint(destination, options, profile=spec)
        assert ready.local_shards == ready.peer_shards == 1
        with pytest.raises(ValueError, match='existing checkpoints'):
            module.prepare(source, destination, rank)


def test_wrong_original_metadata_fails_before_destination_is_created(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    (tmp_path/'source0/config.json').write_text('{}')
    with pytest.raises(ValueError, match='original REAP metadata'):
        module.prepare(tmp_path/'source0', tmp_path/'prepared', 0)
    assert not (tmp_path/'prepared').exists()
    assert not list(tmp_path.glob('.*.preparing-*'))


def test_overlapping_placement_is_rejected_before_publication(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='exactly one node'):
        module.prepare(tmp_path/'source0', tmp_path/'prepared', 0,
                       {'rank0': ['a.safetensors'], 'rank1': ['a.safetensors', 'b.safetensors']})
    assert not (tmp_path/'prepared').exists()


def test_handled_publication_failure_releases_only_its_own_staging_links(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    unrelated = tmp_path/'.other-preparation'
    unrelated.mkdir()
    (unrelated/'keep').write_text('keep')
    def fail(*args):
        raise OSError('Publication failed')
    monkeypatch.setattr(module.os, 'rename', fail)
    with pytest.raises(OSError, match='Publication failed'):
        module.prepare(tmp_path/'source0', tmp_path/'prepared', 0)
    assert not list(tmp_path.glob('.prepared.preparing-*'))
    assert (tmp_path/'source0/a.safetensors').stat().st_nlink == 1
    assert (unrelated/'keep').read_text() == 'keep'


@pytest.mark.parametrize('malformed', [{}, [], {'placement': None, 'rank': 0}])
def test_malformed_preparation_receipt_is_unavailable(tmp_path, monkeypatch, malformed):
    from ai_toolbox_cockpit.backends.vllm import amd_profiles, amd_readiness
    from ai_toolbox_cockpit.backends.vllm.models import VllmModelPanel
    spec, _ = fixture(tmp_path, monkeypatch)
    destination = tmp_path/'prepared'
    module.prepare(tmp_path/'source0', destination, 0)
    monkeypatch.setattr(amd_profiles, 'checkpoint_profile', lambda _: spec)
    monkeypatch.setattr(amd_readiness, 'checkpoint_profile', lambda _: spec)
    (destination/'vllm-amd-reap-preparation.json').write_text(json.dumps(malformed))
    assert not VllmModelPanel._amd_ready(destination, 0, model_id='vllm-amd-glm53-reap25-mlx4')


def test_curated_downloads_use_the_same_qualified_placement_as_preparation():
    entry = next(e for e in load_model_catalog().backends['vllm'].entries if e['id'] == 'vllm-amd-glm53-reap25-mlx4')
    placement = checkpoint_profile('glm53reap')['default_shard_placement']
    for rank, count in ((0, 6), (1, 24)):
        selected = download_entry(entry, rank)
        files = {row['path'] for row in selected['download']['files'] if row['path'].endswith('.safetensors')}
        assert files == set(placement[f'rank{rank}']) and len(files) == count
