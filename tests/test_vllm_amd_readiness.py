import hashlib
import json
from pathlib import Path
import struct

import pytest

from ai_toolbox_cockpit.backends.vllm.amd import AmdNodeOptions
from ai_toolbox_cockpit.backends.vllm.amd_readiness import validate_amd_checkpoint


def fixture(tmp_path, *, rank=0, external=False):
    root = tmp_path / "model"
    (root / "engram").mkdir(parents=True)
    config = b'{"model_type":"deepseek_v41"}'
    (root / "config.json").write_bytes(config)
    header = json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    weight = struct.pack("<Q", len(header)) + header + bytes(8)
    name = "model.safetensors"
    (root / name).write_bytes(weight if rank == 0 else b"")
    index = json.dumps({"weight_map": {"x": name}}).encode()
    (root / "model.safetensors.index.json").write_bytes(index)
    spec = {"expected_metadata": {"config.json": hashlib.sha256(config).hexdigest()},
            "expected_files": {name: len(weight)}, "index_sha256": hashlib.sha256(index).hexdigest(),
            "revision": "pin", "model_mount": "/models/deepseek", "engram_layers": {}}
    if rank:
        (root / ".strix_remote.json").write_text(json.dumps({name: "http://127.0.0.1:18999/" + name}))
        (root / "vllm-amd-storage.json").write_text(json.dumps({
            "schema_version": 1, "rank": rank, "revision": "pin", "index_sha256": spec["index_sha256"],
            "files": {name: {"source": "peer", "owner_rank": 0, "size_bytes": len(weight)}}}))
    external_path = tmp_path / "existing-engram.gguf" if external else None
    external_data = bytearray(b"GGUF" + bytes(508))
    manifest = {"encoding": "e4m3_e8m0_32_row264", "row_bytes": 264, "layers": {}}
    for layer in (1, 14):
        samples = []
        for head in range(24):
            data = bytes([layer + head]) * 264
            samples.append({"head": head, "local_row": 0, "row264_sha256": hashlib.sha256(data).hexdigest()})
        spec["engram_layers"][str(layer)] = {"primes": [2] * 24, "samples": samples}
        heads = []
        data = bytearray()
        for head in range(rank * 12, (rank + 1) * 12):
            row = bytes([layer + head]) * 264
            offset = len(external_data) if external else len(data)
            data.extend(row * 2)
            if external:
                external_data.extend(row * 2)
            heads.append({"head": head, "rows": 2, "first_row": head * 2,
                          "path": "/models/engram-source.gguf" if external else f"/models/deepseek/engram/L{layer}.bin",
                          "offset": offset})
        if not external:
            (root / f"engram/L{layer}.bin").write_bytes(data)
        manifest["layers"][str(layer)] = {"primes": [2] * 24, "heads": heads}
    if external:
        external_path.write_bytes(external_data)
    (root / "engram/engram_manifest.json").write_text(json.dumps(manifest))
    opts = AmdNodeOptions(role="head" if rank == 0 else "worker", coordinator="192.0.2.10",
                          local_address="192.0.2.10" if rank == 0 else "192.0.2.11", control_interface="eth0")
    return root, opts, spec, external_path


@pytest.mark.parametrize("external", [False, True])
def test_native_bin_or_explicit_external_head(tmp_path, external):
    root, opts, spec, source = fixture(tmp_path, external=external)
    ready = validate_amd_checkpoint(root, opts, profile=spec, engram_source=source)
    assert ready.local_shards == 1 and ready.peer_shards == 0
    assert ready.external_engram_required is external
    assert ready.checked_engram_rows == 24


def test_staged_engram_validation_reads_staging_not_previous_installed_tables(tmp_path):
    import shutil
    root, opts, spec, _ = fixture(tmp_path)
    stage = tmp_path / 'downloaded-tables'
    shutil.copytree(root / 'engram', stage)
    assert validate_amd_checkpoint(root, opts, profile=spec, engram_directory=stage).checked_engram_rows == 24
    payload = stage / 'L1.bin'
    damaged = bytearray(payload.read_bytes())
    damaged[0] ^= 1
    payload.write_bytes(damaged)
    # The old installed tables remain valid; they cannot mask corrupted staging.
    assert validate_amd_checkpoint(root, opts, profile=spec).checked_engram_rows == 24
    with pytest.raises(ValueError, match='Engram row data'):
        validate_amd_checkpoint(root, opts, profile=spec, engram_directory=stage)


def test_staged_engram_wrong_rank_rejected(tmp_path):
    import shutil
    root, opts, spec, _ = fixture(tmp_path)
    stage = tmp_path / 'downloaded-tables'
    shutil.copytree(root / 'engram', stage)
    manifest = json.loads((stage / 'engram_manifest.json').read_text())
    manifest['layers']['1']['heads'][0]['head'] = 23
    (stage / 'engram_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='node role'):
        validate_amd_checkpoint(root, opts, profile=spec, engram_directory=stage)


def test_missing_external_mount_rejected(tmp_path):
    root, opts, spec, _ = fixture(tmp_path, external=True)
    with pytest.raises(ValueError, match="Select the Engram source"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_worker_requires_explicit_peer_evidence(tmp_path):
    root, opts, spec, _ = fixture(tmp_path, rank=1)
    assert validate_amd_checkpoint(root, opts, profile=spec).peer_shards == 1
    (root / "vllm-amd-storage.json").unlink()
    with pytest.raises(ValueError, match="explicit peer"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_truncated_engram_file_rejected(tmp_path):
    root, opts, spec, _ = fixture(tmp_path)
    path = root / "engram/L1.bin"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_wrong_rank_heads_rejected(tmp_path):
    root, opts, spec, _ = fixture(tmp_path)
    path = root / "engram/engram_manifest.json"
    data = json.loads(path.read_text())
    data["layers"]["1"]["heads"][0]["head"] = 12
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="node role"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_wrong_row_encoding_rejected(tmp_path):
    root, opts, spec, _ = fixture(tmp_path)
    path = root / "engram/L14.bin"
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="row data"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_wrong_metadata_and_payload_sizes_rejected(tmp_path):
    root, opts, spec, _ = fixture(tmp_path)
    path = root / "model.safetensors"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="wrong size"):
        validate_amd_checkpoint(root, opts, profile=spec)
    (root / "config.json").write_text('{"model_type":"another_model"}')
    with pytest.raises(ValueError, match="pinned"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_engram_symlink_cannot_escape_readonly_mount(tmp_path):
    root, opts, spec, _ = fixture(tmp_path)
    source = root / "engram/L1.bin"
    outside = tmp_path / "outside.bin"
    source.rename(outside)
    source.symlink_to(outside)
    with pytest.raises(ValueError, match="inside"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_equal_length_swapped_shards_rejected_by_tensor_names(tmp_path):
    root, opts, spec, _ = fixture(tmp_path)
    first = root / "model.safetensors"
    other = root / "other.safetensors"
    other.write_bytes(first.read_bytes().replace(b'"x"', b'"y"'))
    assert other.stat().st_size == first.stat().st_size
    index = json.dumps({"weight_map": {"x": first.name, "y": other.name}}).encode()
    (root / "model.safetensors.index.json").write_bytes(index)
    spec["index_sha256"] = hashlib.sha256(index).hexdigest()
    spec["expected_files"][other.name] = other.stat().st_size
    original = first.read_bytes()
    first.write_bytes(other.read_bytes())
    other.write_bytes(original)
    with pytest.raises(ValueError, match="tensor names"):
        validate_amd_checkpoint(root, opts, profile=spec)


def test_missing_external_engram_reports_the_source_field(tmp_path):
    from ai_toolbox_cockpit.backends.vllm.amd_readiness import EngramSourceRequired
    root, options, spec, external = fixture(tmp_path, external=True)
    external.unlink()
    with pytest.raises(EngramSourceRequired,match="Engram source file is missing or unreadable"):
        validate_amd_checkpoint(root,options,engram_source=external,profile=spec)


@pytest.mark.parametrize('external_required',[False,True])
def test_launch_mounts_external_engram_only_when_the_checkpoint_requires_it(tmp_path,external_required):
    from types import SimpleNamespace
    from unittest.mock import Mock,patch
    from ai_toolbox_cockpit.backends.vllm.amd_server import prepare_amd_launch
    from ai_toolbox_cockpit.backends.vllm.amd_readiness import AmdCheckpointReady
    options=AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0')
    external=tmp_path/'selected-engram.gguf'
    controls=SimpleNamespace(options=lambda:options,paths=lambda:(tmp_path/'layout.json',tmp_path/'cache',external),reveal=Mock())
    with patch('ai_toolbox_cockpit.backends.vllm.amd_readiness.validate_amd_node'),patch('ai_toolbox_cockpit.backends.vllm.amd_readiness.validate_amd_checkpoint',return_value=AmdCheckpointReady(48,0,external_required,96)),patch('ai_toolbox_cockpit.backends.vllm.amd.build_amd_server_cmd',return_value=['checked']) as build:
        plan=prepare_amd_launch('podman','localhost/vllm-amd:checked',tmp_path/'model',controls)
        self_mount=build.call_args.kwargs['engram_source']
        assert self_mount == (external if external_required else None)
        assert plan.command == ['checked']


def test_reap_uses_indexed_peer_shards_and_unindexed_drafter_without_engram(tmp_path):
    from dataclasses import replace
    root,options,spec,_=fixture(tmp_path,rank=1)
    # GLM has no DeepSeek Engram dependency; preserve same structural peer test.
    spec.pop('engram_layers')
    draft=tmp_path/'draft';draft.mkdir()
    header=json.dumps({'draft.weight':{'dtype':'BF16','shape':[4],'data_offsets':[0,8]}}).encode()
    data=struct.pack('<Q',len(header))+header+bytes(8)
    (draft/'model.safetensors').write_bytes(data)
    (draft/'config.json').write_text('{"model_type":"dspark"}')
    (draft/'config.py').write_text('# pinned remote code\n')
    spec['draft']={'expected_metadata':{name:hashlib.sha256((draft/name).read_bytes()).hexdigest() for name in ('config.json','config.py')},
                   'expected_files':{'model.safetensors':len(data)},'header_sha256':{'model.safetensors':hashlib.sha256(header).hexdigest()}}
    options=replace(options,image_limit=None,profile_id='glm53reap',draft_tokens=8)
    with pytest.raises(ValueError,match='matching DSpark drafter'):
        validate_amd_checkpoint(root,options,profile=spec)
    ready=validate_amd_checkpoint(root,options,profile=spec,draft_directory=draft)
    assert ready.peer_shards==1 and ready.checked_engram_rows==0 and not ready.external_engram_required
    # Baseline ignores saved draft state; DSpark must reject changed code/header.
    assert validate_amd_checkpoint(root,replace(options,speculation='baseline'),profile=spec).peer_shards==1
    (draft/'config.py').write_text('# modified remote code\n')
    with pytest.raises(ValueError,match='pinned DSpark drafter metadata'):
        validate_amd_checkpoint(root,options,profile=spec,draft_directory=draft)
    (draft/'config.py').write_text('# pinned remote code\n')
    (draft/'model.safetensors').write_bytes(data.replace(b'draft.weight',b'other.weight'))
    with pytest.raises(ValueError,match='matching drafter checkpoint'):
        validate_amd_checkpoint(root,options,profile=spec,draft_directory=draft)
