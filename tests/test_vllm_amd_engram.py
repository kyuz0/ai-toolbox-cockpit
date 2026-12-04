from types import SimpleNamespace
import copy
import hashlib
import json
import os

import pytest

from ai_toolbox_cockpit.backends.vllm.amd_engram import _online_bundle, _verified_native_metadata, _node_options, NAMES


def bundle_and_hub():
    bundle = {'repository': 'owner/engram', 'revision': 'a' * 40, 'ranks': {}}
    rows = []
    for rank in ('0', '1'):
        files = {}
        for i, name in enumerate(NAMES):
            item = {'bytes': i + 10, 'blob_id': str(i + 1) * 40,
                    'lfs_sha256': str(i + 1) * 64 if name.endswith('.bin') else None}
            files[name] = item
            rows.append(SimpleNamespace(rfilename=f'rank{rank}/{name}', size=item['bytes'],
                blob_id=item['blob_id'], lfs=SimpleNamespace(sha256=item['lfs_sha256']) if name.endswith('.bin') else None))
        bundle['ranks'][rank] = {'files': files}
    info = SimpleNamespace(sha=bundle['revision'], siblings=rows)
    return bundle, info


@pytest.mark.parametrize('rank', [0, 1])
def test_checkpoint_validation_options_match_both_node_roles_before_download(rank):
    options = _node_options(rank)
    assert options.rank == rank
    assert options.local_address == ('192.0.2.1' if rank == 0 else '192.0.2.2')
    assert options.speculation == 'baseline'


def test_online_identity_requires_both_complete_partitions():
    bundle, info = bundle_and_hub()
    api = SimpleNamespace(model_info=lambda *args, **kwargs: info)
    _online_bundle(api, bundle)
    info.siblings.pop()
    with pytest.raises(ValueError, match='complete pinned'):
        _online_bundle(api, bundle)


@pytest.mark.parametrize('field', ['revision', 'size', 'lfs', 'manifest'])
def test_online_identity_rejects_revision_and_file_substitutions(field):
    bundle, info = bundle_and_hub()
    api = SimpleNamespace(model_info=lambda *args, **kwargs: info)
    if field == 'revision': info.sha = 'b' * 40
    elif field == 'size': info.siblings[0].size += 1
    elif field == 'lfs': info.siblings[0].lfs.sha256 = 'f' * 64
    else: info.siblings[2].blob_id = 'f' * 40
    with pytest.raises(ValueError):
        _online_bundle(api, bundle)


@pytest.mark.parametrize('bad_metadata', [None, SimpleNamespace(commit_hash='b' * 40, etag='1' * 64),
                                        SimpleNamespace(commit_hash='a' * 40, etag='f' * 64)])
def test_existing_files_without_pinned_native_metadata_cannot_pass(tmp_path, bad_metadata):
    bundle, _ = bundle_and_hub()
    part = bundle['ranks']['0']
    (tmp_path / 'rank0').mkdir()
    for name in NAMES:
        (tmp_path / 'rank0' / name).write_bytes(bytes(part['files'][name]['bytes']))
    with pytest.raises(ValueError, match='successful pinned Hub metadata'):
        _verified_native_metadata(tmp_path, 0, part, bundle['revision'], lambda *args: bad_metadata)


def test_api_checkpoint_cannot_be_relabelled_as_worker_before_transfer(tmp_path):
    from ai_toolbox_cockpit.backends.vllm.amd_engram import _prepared_role
    (tmp_path / 'weight.safetensors').write_bytes(b'native')
    profile = {'expected_files': {'weight.safetensors': 6}, 'revision': 'pin', 'index_sha256': 'index'}
    _prepared_role(tmp_path, 0, profile)
    with pytest.raises(ValueError, match='matching this node role'):
        _prepared_role(tmp_path, 1, profile)


def test_first_acquisition_can_seed_only_unchanged_verified_upload_files(tmp_path, monkeypatch):
    from ai_toolbox_cockpit.backends.vllm import amd_engram as module
    bundle, _ = bundle_and_hub()
    root, source = tmp_path / 'prepared', tmp_path / 'existing'
    root.mkdir(); source.mkdir()
    (root / 'native').write_bytes(b'x')
    upload = {'status': 'partition_upload_complete', 'rank': 0, 'repository': bundle['repository'],
              'published_files': bundle['ranks']['0']['files'], 'files_after': {}}
    for name in NAMES:
        (source / name).write_bytes(bytes(bundle['ranks']['0']['files'][name]['bytes']))
        upload['files_after'][name] = module._identity(source / name)
    bundle['ranks']['0']['manifest_sha256'] = hashlib.sha256((source / NAMES[-1]).read_bytes()).hexdigest()
    monkeypatch.setattr(module, 'load_bundle', lambda: bundle)
    monkeypatch.setattr(module, 'ds41_profile', lambda: {'expected_files': {'native': 1}})
    module.seed_from_upload(root, 0, source, upload)
    work = root.parent / ('.' + root.name + '-engram-download')
    assert os.path.samefile(source / NAMES[0], work / 'rank0' / NAMES[0])
    free = 64 * 1024**2 + bundle['ranks']['0']['files'][NAMES[-1]]['bytes']
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda path: SimpleNamespace(free=free))
    module._require_download_space(work, 0, bundle, lambda *args: None)
    with pytest.raises(ValueError, match='Cached metadata conflicts'):
        module._require_download_space(work, 0, bundle,
            lambda *args: SimpleNamespace(commit_hash=bundle['revision'], etag='f' * 64))
    # Native verification metadata is still required after seeding; this proof only avoids a duplicate allocation.
    with pytest.raises(ValueError, match='successful pinned Hub metadata'):
        module._verified_native_metadata(work, 0, bundle['ranks']['0'], bundle['revision'], lambda *args: None)
    (work / 'verified-upload-seed.json').unlink()
    with pytest.raises(ValueError, match='no matching native verification'):
        module._require_download_space(work, 0, bundle, lambda *args: None)


def test_fresh_install_resumes_after_atomic_move_before_receipt(tmp_path, monkeypatch):
    from ai_toolbox_cockpit.backends.vllm import amd_engram as module
    bundle, _ = bundle_and_hub()
    bundle['ranks']['0']['manifest_sha256'] = 'c' * 64
    root, work = tmp_path / 'prepared', tmp_path / 'work'
    root.mkdir(); (work / 'rank0').mkdir(parents=True)
    stage = work / 'rank0'
    for name in NAMES: (stage / name).write_bytes(name.encode())
    receipt = {'repository': bundle['repository'], 'revision': bundle['revision'], 'rank': 0,
               'manifest_sha256': 'c' * 64, 'files': {name: module._identity(stage / name) for name in NAMES}}
    intent = {'receipt': receipt}
    module._write_json(root / '.engram-acquisition-intent.json', intent)
    monkeypatch.setattr(module, 'validate_amd_checkpoint', lambda *args: None)
    replace = os.replace
    def interrupt(source, destination):
        result = replace(source, destination)
        if source == stage: raise KeyboardInterrupt()
        return result
    monkeypatch.setattr(os, 'replace', interrupt)
    with pytest.raises(KeyboardInterrupt): module._finish_install(root, work, 0, bundle, None, intent)
    assert (root / 'engram').is_dir() and not stage.exists()
    monkeypatch.setattr(os, 'replace', replace)
    module._finish_install(root, work, 0, bundle, None, json.loads((root / '.engram-acquisition-intent.json').read_text()))
    assert (root / 'vllm-amd-engram-acquisition.json').is_file()
    assert not (root / '.engram-acquisition-intent.json').exists()
