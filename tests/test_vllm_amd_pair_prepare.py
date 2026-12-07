import hashlib
import json
import struct

import pytest
from ai_toolbox_cockpit.backends.vllm import amd_pair_prepare as module
from ai_toolbox_cockpit.backends.vllm.amd import AmdNodeOptions
from ai_toolbox_cockpit.backends.vllm.amd_acquisition import download_entry
from ai_toolbox_cockpit.backends.vllm.amd_readiness import validate_amd_checkpoint
from ai_toolbox_cockpit.catalog.loader import load_model_catalog


def fixture(tmp_path, monkeypatch):
    files = {}
    for name in ('a', 'b'):
        header = json.dumps({name: {'dtype': 'BF16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
        files[name+'.safetensors'] = struct.pack('<Q', len(header))+header+b'12'
    meta = {'config.json': b'{"model_type":"qwen4_exp","quantization_config":{"quant_method":"fp8"}}',
            'tokenizer.json': b'{}', 'model.safetensors.index.json': json.dumps({'weight_map': {'a': 'a.safetensors', 'b': 'b.safetensors'}}).encode()}
    hashes = {n: hashlib.sha256(data).hexdigest() for n, data in meta.items()}
    spec = {'repository': 'fixture/qfn', 'revision': 'a'*40, 'expected_metadata': hashes,
            'index_sha256': hashes['model.safetensors.index.json'], 'expected_files': {n: len(data) for n, data in files.items()}}
    monkeypatch.setattr(module, 'checkpoint_profile', lambda _: spec)
    for rank in (0, 1):
        source = tmp_path/f'source{rank}'
        source.mkdir()
        for n, data in meta.items():
            (source/n).write_bytes(data)
        if rank == 0:
            for n, data in files.items():
                (source/n).write_bytes(data)
    return spec, meta


def test_head_and_worker_preserve_native_bytes_and_include_every_indexed_shard(tmp_path, monkeypatch):
    spec, metadata = fixture(tmp_path, monkeypatch)
    for rank in (0, 1):
        source, dest = tmp_path/f'source{rank}', tmp_path/f'prepared{rank}'
        state = module.prepare(source, dest, rank)
        assert state['metadata_changed'] is False
        for name, data in metadata.items():
            assert (dest/name).read_bytes() == (source/name).read_bytes() == data
        for name in spec['expected_files']:
            assert (source/name).samefile(dest/name) if rank == 0 else (dest/name).stat().st_size == 0
        options = AmdNodeOptions(profile_id='qwen38', role='head' if rank == 0 else 'worker',
                                 coordinator='192.0.2.1', local_address=f'192.0.2.{rank+1}', control_interface='eth0', speculation='baseline')
        ready = validate_amd_checkpoint(dest, options, profile=spec)
        assert ready.local_shards == (2 if rank == 0 else 0)
        assert ready.peer_shards == (0 if rank == 0 else 2)
        with pytest.raises(ValueError, match='existing checkpoints'):
            module.prepare(source, dest, rank)


def test_wrong_metadata_stops_before_staging(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    (tmp_path/'source0/config.json').write_text('{}')
    with pytest.raises(ValueError, match='pinned original model metadata'):
        module.prepare(tmp_path/'source0', tmp_path/'prepared', 0)
    assert not (tmp_path/'prepared').exists() and not list(tmp_path.glob('.prepared.preparing-*'))


def test_failed_publish_releases_only_invocation_links(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    def fail(*args):
        raise OSError('publish failed')
    monkeypatch.setattr(module.os, 'rename', fail)
    with pytest.raises(OSError, match='publish failed'):
        module.prepare(tmp_path/'source0', tmp_path/'prepared', 0)
    assert not list(tmp_path.glob('.prepared.preparing-*'))
    assert (tmp_path/'source0/a.safetensors').stat().st_nlink == 1


def test_curated_role_download_retains_all_131_native_shards_on_head_only():
    entry = next(e for e in load_model_catalog().backends['vllm'].entries if e['id'] == 'vllm-amd-qwen38-flash-next-fp8')
    head = download_entry(entry, 0)['download']['files']
    worker = download_entry(entry, 1)['download']['files']
    assert len([r for r in head if r['path'].endswith('.safetensors')]) == 131
    assert not any(r['path'].endswith('.safetensors') for r in worker)
    assert {r['path'] for r in worker} == {r['path'] for r in head if not r['path'].endswith('.safetensors')}


def test_glm_flash_role_selection_keeps_nonnumbered_mtp_file_on_head():
    entry=next(e for e in load_model_catalog().backends['vllm'].entries if e['id']=='vllm-amd-glm53-flash-nvfp4')
    head=download_entry(entry,0)['download']['files']
    worker=download_entry(entry,1)['download']['files']
    assert len([x for x in head if x['path'].endswith('.safetensors')])==11
    assert 'model_mtp.safetensors' in {x['path'] for x in head}
    assert not any(x['path'].endswith('.safetensors') for x in worker)


def test_glm_flash_worker_keeps_indexed_mtp_as_typed_peer(tmp_path,monkeypatch):
    files={'model-00001-of-00001.safetensors':'target','model_mtp.safetensors':'model.language_model.layers.45.mlp.weight'}
    source=tmp_path/'source';source.mkdir()
    metadata={'config.json':b'{"model_type":"glm5_next"}', 'model.safetensors.index.json':json.dumps({'weight_map':{tensor:name for name,tensor in files.items()}}).encode()}
    for n,data in metadata.items():(source/n).write_bytes(data)
    spec={'repository':'fixture/glmflash','revision':'b'*40,'expected_metadata':{n:hashlib.sha256(v).hexdigest() for n,v in metadata.items()},'index_sha256':hashlib.sha256(metadata['model.safetensors.index.json']).hexdigest(),'expected_files':dict.fromkeys(files,128)}
    monkeypatch.setattr(module,'checkpoint_profile',lambda profile:spec if profile=='glm53' else pytest.fail('Wrong native checkpoint profile'))
    dest=tmp_path/'worker';state=module.prepare(source,dest,1,profile_id='glm53')
    assert state['profile_id']=='glm53' and state['metadata_changed'] is False
    assert (dest/'model.safetensors.index.json').read_bytes()==metadata['model.safetensors.index.json']
    storage=json.loads((dest/'vllm-amd-storage.json').read_text())
    assert (dest/'model_mtp.safetensors').stat().st_size==0
    assert storage['files']['model_mtp.safetensors']=={'source':'peer','owner_rank':0,'size_bytes':128}
    remote=json.loads((dest/'.strix_remote.json').read_text())
    assert set(remote)==set(files)
