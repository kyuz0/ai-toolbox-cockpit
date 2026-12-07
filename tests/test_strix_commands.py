from dataclasses import replace
import json
from pathlib import Path
from importlib.resources import files

import pytest

from ai_toolbox_cockpit.backends.strix.model_manager import (
    AssetGroup, ModelAsset, ModelFile, StrixModel, download_commands, resolved_assets,
)
from ai_toolbox_cockpit.backends.strix.server_runner import (
    QwenMtpPreparation, QWEN_SIDECAR_SHA256, QWEN_TARGET_SHA256, ServingOptions, build_server_cmd,
)


def fixture_model(tmp_path, family='deepseek-v4.1-flash-1017'):
    roles = ('main', 'draft', 'dense', 'trellis') if family.startswith('deepseek') else ('main',)
    assets = {}
    files = []
    for role in roles:
        directory = role in {'dense', 'trellis'} or (role == 'main' and family.startswith('glm'))
        name = role + ('/config.json' if directory else '.gguf')
        path = tmp_path / 'bundle' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'test')
        assets[role] = ModelAsset('bundle/' + (role if directory else name),
                                  (ModelFile('config.json' if directory else name, 4),), directory)
        files.append(ModelFile(name, 4))
    return StrixModel('fixture', family, family,
                      (AssetGroup('target', 'owner/repo', 'a' * 40, 'bundle', tuple(files)),), assets, 1048576)


def build(tmp_path, model, **changes):
    layout = tmp_path / 'layout.json'
    layout.write_text(json.dumps({'1-2.0/0': {'device': '/dev/tbstream0', 'openable': True},
                                  '1-2.0/1': {'device': '/dev/tbstream1', 'openable': True}}))
    values = dict(engine='podman', image='localhost/strix:125b4f8e', engine_args=['--device=/dev/kfd', '--device=/dev/dri'],
                  platform_id='strix-halo', model=model, models_dir=tmp_path, state_dir=tmp_path / 'state',
                  options=ServingOptions(context_size=1048576), layout=layout)
    values.update(changes)
    return build_server_cmd(**values)


@pytest.mark.parametrize('family, flag', [('deepseek-v4.1-flash-1017', '--context'),
                                         ('glm-5.3-flash', '--capacity')])
def test_context_above_published_value_is_forwarded_unchanged(tmp_path, family, flag):
    model = fixture_model(tmp_path, family)
    command = build(tmp_path, model, options=ServingOptions(context_size=4194304, speculation='disabled'))
    assert command[command.index(flag) + 1] == '4194304'
    assert '--no-dspark' in command if family.startswith('deepseek') else '--no-mtp' in command


def test_pair_peer_has_no_http_publication_or_network_dependency(tmp_path):
    model = fixture_model(tmp_path)
    command = build(tmp_path, model, options=ServingOptions(context_size=1048576, rank=1, speculation='dspark', draft_tokens=5))
    assert '-p' not in command and '--http-port' not in command and '--bind' not in command and '--port' not in command
    assert command[command.index('--rank') + 1] == '1'
    assert command[command.index('--dspark-window') + 1] == 'fixed:6'
    assert command[command.index('--transport') + 1] == 'usb4auto'
    assert '/dev/tbstream0' in command and '/dev/tbstream1' in command
    assert not any('ssh' in argument or 'privileged' in argument or '/dev/mem' in argument for argument in command)


def test_pair_preserves_runtime_groups_and_recommended_automatic_defaults(tmp_path):
    model = fixture_model(tmp_path)
    command = build(tmp_path, model, engine_args=['--group-add', 'video', '--group-add', 'render'])
    assert 'keep-groups' in command
    assert command[command.index('strix-serve'):] [:7] == ['strix-serve', '--model', 'deepseek-v4.1-flash', '--profile', 'fast', '--asset', '/models/deepseek/main.gguf']
    assert command[command.index('--') + 1] == '--rank'
    for flag in ('--default-thinking', '--cache-profile', '--peer-timeout', '--connect-timeout', '--slots', '--dspark', '--dspark-vocab'):
        assert flag not in command
    assert command[command.index('-p') + 1] == '127.0.0.1:18914:18914'
    assert f'{tmp_path}/bundle/main.gguf:/models/deepseek/main.gguf:ro' in command
    assert f'{tmp_path}/bundle/trellis/ours-K5:/models/deepseek/packs/ours-K5:ro' in command
    assert f'{tmp_path}/bundle/dense/aux/vocab:/models/deepseek/packs/vocab:ro' in command


def test_existing_native_weight_path_can_be_reused_without_copy(tmp_path):
    model = fixture_model(tmp_path)
    original = tmp_path / 'outside' / 'main.gguf'
    original.parent.mkdir()
    original.write_bytes(b'test')
    command = build(tmp_path, model, asset_overrides={'main': original})
    assert f'{original}:/models/deepseek/main.gguf:ro' in command
    original.write_bytes(b'incomplete')
    with pytest.raises(ValueError, match='main files'):
        build(tmp_path, model, asset_overrides={'main': original})


def test_every_component_download_is_pinned_and_explicit(tmp_path):
    model = fixture_model(tmp_path)
    commands = download_commands(model, tmp_path / 'download')
    assert len(commands) == 1
    command = commands[0]
    assert command[command.index('--revision') + 1] == 'a' * 40
    assert 'main.gguf' in command and 'draft.gguf' in command and 'dense/config.json' in command
    assert '--include' not in command


@pytest.mark.parametrize('context', [0, -1, True, 1.5, '1048576'])
def test_invalid_context_rejected_without_upper_ceiling(context):
    with pytest.raises(ValueError, match='Context'):
        ServingOptions(context_size=context)


@pytest.mark.parametrize('path', ['../escape', '/absolute', 'bad:path', '-option', 'bad\npath', '.'])
def test_untrusted_catalogue_paths_rejected(path):
    with pytest.raises(ValueError):
        ModelFile(path, 4)


@pytest.mark.parametrize('method', ['mtp', 'dflash', 'unknown'])
def test_deepseek_only_exposes_its_native_speculation_method(tmp_path, method):
    with pytest.raises(ValueError):
        build(tmp_path, fixture_model(tmp_path), options=ServingOptions(context_size=8192, speculation=method))


def test_incomplete_bundle_is_not_launchable(tmp_path):
    model = fixture_model(tmp_path, 'glm-5.3-flash')
    (tmp_path / 'bundle/main/config.json').unlink()
    with pytest.raises(ValueError, match='missing or incomplete'):
        build(tmp_path, model)


def qwen_preparation(state):
    state.mkdir(exist_ok=True)
    bundle = state / 'target.gguf.mtp-bundle.json'
    bundle.write_bytes(files('ai_toolbox_cockpit').joinpath('assets/strix-qwen-mtp.json').read_bytes())
    seed = state / 'seed.ids'
    seed.write_text('\n'.join(map(str, range(29))) + '\n')
    return QwenMtpPreparation.from_receipt({'bundle': str(bundle), 'prompt_ids': str(seed)})


def test_qwen_startup_requires_pinned_bundle_and_valid_seed(tmp_path):
    with pytest.raises(ValueError, match='Prepare'):
        QwenMtpPreparation.from_receipt({})
    prepared = qwen_preparation(tmp_path / 'state')
    prepared.prompt_ids.write_text('1 2')
    with pytest.raises(ValueError, match='at least 17'):
        QwenMtpPreparation.from_receipt({'bundle': str(prepared.bundle), 'prompt_ids': str(prepared.prompt_ids)})


def test_glm_mtp_draft_count_and_disabled_mode(tmp_path):
    model = fixture_model(tmp_path, 'glm-5.3-flash')
    command = build(tmp_path, model, options=ServingOptions(context_size=1048576, speculation='mtp', draft_tokens=3))
    assert command[command.index('--mtp-k') + 1] == '3' and '--no-mtp' not in command
    with pytest.raises(ValueError, match='at most 7'):
        build(tmp_path, model, options=ServingOptions(context_size=1048576, speculation='mtp', draft_tokens=8))


def test_qwen_recipe_cannot_add_arbitrary_cli_options(tmp_path):
    prepared = qwen_preparation(tmp_path / 'state')
    recipe = json.loads(prepared.bundle.read_text())
    recipe['options']['--unreviewed-option'] = '/outside'
    prepared.bundle.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match='bundle supplied'):
        QwenMtpPreparation.from_receipt({'bundle': str(prepared.bundle), 'prompt_ids': str(prepared.prompt_ids)})


def test_disabled_speculation_does_not_require_draft_weights(tmp_path):
    model = fixture_model(tmp_path)
    (tmp_path / 'bundle/draft.gguf').unlink()
    command = build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='disabled'))
    assert '--no-dspark' in command
    assert not any(':/models/draft.gguf:' in item for item in command)
    with pytest.raises(ValueError, match='draft files'):
        build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='dspark'))


def test_curated_bundles_include_only_the_two_authorized_models():
    from ai_toolbox_cockpit.backends.strix.model_manager import load_models
    models = load_models()
    assert {model.family for model in models} == {'deepseek-v4.1-flash-1017', 'qwen3.8-flash-next'}
    assert {model.family: model.tested_context for model in models} == {
        'deepseek-v4.1-flash-1017': 1048576, 'qwen3.8-flash-next': 262144}
    for model in models:
        assert all(len(group.revision) == 40 for group in model.groups)
        assert all(item.size_bytes > 0 for group in model.groups for item in group.files)


def test_canonical_merge_retains_all_source_shards(tmp_path):
    from ai_toolbox_cockpit.backends.strix.preparation import build_merge_cmd
    shard_dir = tmp_path / 'source'
    shard_dir.mkdir()
    names = [f'Qwen-0000{i}-of-00004.gguf' for i in range(1, 5)]
    for name in names:
        (shard_dir / name).write_bytes(b'test')
    base = fixture_model(tmp_path, 'qwen3.8-flash-next')
    group = AssetGroup('target-shards', 'owner/repo', 'a' * 40, 'source', tuple(ModelFile(name, 4) for name in names), 'main')
    model = replace(base, groups=(group,))
    output = tmp_path / 'canonical' / 'model.gguf'
    command = build_merge_cmd(engine='podman', image='localhost/strix:prep', model=model,
                              first_shard=shard_dir / names[0], output=output)
    assert f'{shard_dir}:/source:ro' in command
    assert '--delete-splits' not in command
    assert not any(item.startswith('--device') for item in command)
    assert '--network=none' in command
    (shard_dir / names[-1]).write_bytes(b'bad')
    with pytest.raises(ValueError, match='missing or incomplete'):
        build_merge_cmd(engine='podman', image='localhost/strix:prep', model=model,
                        first_shard=shard_dir / names[0], output=output)


def test_qwen_preparation_uses_cpu_merge_and_tokenize_without_gpu_calibration(tmp_path, monkeypatch):
    from ai_toolbox_cockpit.backends.strix.preparation import prepare_qwen
    model = fixture_model(tmp_path, 'qwen3.8-flash-next')
    (tmp_path / 'bundle/draft.gguf').write_bytes(b'test')
    model = replace(model, assets=model.assets | {'draft': ModelAsset('bundle/draft.gguf', (ModelFile('draft.gguf', 4),))})
    commands = []
    def output(command, **kwargs):
        commands.append(command)
        return 'sha256:' + 'a' * 64 if command[1:3] == ['image', 'inspect'] else ','.join(map(str, range(29)))
    monkeypatch.setattr('ai_toolbox_cockpit.backends.strix.preparation.subprocess.check_output', output)
    receipt = prepare_qwen(engine='podman', image='owner/image@sha256:' + 'a' * 64,
        engine_args=['--device=/dev/kfd'], model=model, models_dir=tmp_path,
        state_dir=tmp_path / 'state', first_shard=tmp_path / 'unused')
    assert len(commands) == 2
    assert 'strix-tokenize' in commands[1] and '--network=none' in commands[1]
    assert not any('/dev/kfd' in part or 'calibrat' in part for command in commands for part in command)
    prepared = QwenMtpPreparation.from_receipt(receipt)
    assert len(prepared.prompt_ids.read_text().split()) == 29
    assert prepared.bundle.read_bytes() == files('ai_toolbox_cockpit').joinpath('assets/strix-qwen-mtp.json').read_bytes()
    prepared.prompt_ids.unlink()
    repaired = prepare_qwen(engine='podman', image='owner/image@sha256:' + 'a' * 64,
        engine_args=['--device=/dev/kfd'], model=model, models_dir=tmp_path,
        state_dir=tmp_path / 'state', first_shard=tmp_path / 'unused')
    assert repaired['prompt_ids'] != receipt['prompt_ids']
    assert QwenMtpPreparation.from_receipt(repaired).prompt_ids.is_file()
    assert len(commands) == 4



def test_existing_external_asset_skips_its_download(tmp_path):
    from ai_toolbox_cockpit.backends.strix.model_manager import incomplete_files
    model = fixture_model(tmp_path, 'glm-5.3-flash')
    model = replace(model, groups=(replace(model.groups[0], satisfied_by='main'),))
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'config.json').write_bytes(b'test')
    assert incomplete_files(model, tmp_path / 'missing', {'main': external}) == []
    assert download_commands(model, tmp_path / 'missing', {'main': external}) == []


def test_usb4_layout_cannot_mount_arbitrary_devices(tmp_path):
    from ai_toolbox_cockpit.backends.strix.server_runner import usb4_devices
    layout = tmp_path / 'unsafe.json'
    layout.write_text(json.dumps({'1-2.0/0': {'device': '/dev/mem', 'openable': True}}))
    with pytest.raises(ValueError, match='tbstream'):
        usb4_devices(layout)


def test_dspark_window_includes_anchor_in_addition_to_selected_drafts(tmp_path):
    model = fixture_model(tmp_path)
    command = build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='dspark', draft_tokens=1))
    assert command[command.index('--dspark-window') + 1] == 'fixed:2'
    with pytest.raises(ValueError, match='at most 5'):
        build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='dspark', draft_tokens=6))


def test_source_catalog_refresh_preserves_strix_pinned_bundles(tmp_path):
    import runpy
    import sys
    from unittest.mock import patch
    from ai_toolbox_cockpit.catalog import load_model_catalog, ModelCatalog
    sources = {'llama-models': '[]', 'ds4-models': '{"repo":"example/models","models":[]}',
               'vllm-models': 'MODEL_TABLE = {}', 'comfy-manager': 'MODEL_FAMILIES = []'}
    argv = ['import_source_catalogs.py']
    for name, content in sources.items():
        source = tmp_path / name
        source.write_text(content)
        argv += ['--' + name, str(source)]
    output = tmp_path / 'models.json'
    argv += ['--comfy-workflows', str(tmp_path), '--output', str(output)]
    with patch.object(sys, 'argv', argv):
        runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/import_source_catalogs.py'), run_name='__main__')
    imported = ModelCatalog.from_dict(json.loads(output.read_text()))
    assert imported.backends['strix'] == load_model_catalog().backends['strix']


def test_qwen_http_rejects_unsupported_disabled_mode(tmp_path):
    model = fixture_model(tmp_path, 'qwen3.8-flash-next')
    with pytest.raises(ValueError, match='HTTP requires MTP. Select MTP'):
        build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='disabled'))


@pytest.mark.parametrize('context', [8192, 4194304])
@pytest.mark.parametrize('draft_tokens', [None, 7])
@pytest.mark.parametrize('uma_budget', [None, 128, 160, 256])
def test_qwen_http_mtp_uses_prepared_calibration_seed_inside_state(tmp_path, context, draft_tokens, uma_budget):
    model = fixture_model(tmp_path, 'qwen3.8-flash-next')
    (tmp_path / 'bundle/draft.gguf').write_bytes(b'test')
    model = replace(model, assets={**model.assets, 'draft': ModelAsset('bundle/draft.gguf', (ModelFile('draft.gguf', 4),))})
    state = tmp_path / 'state'
    state.mkdir()
    prepared = qwen_preparation(state)
    seed = prepared.prompt_ids
    command = build(tmp_path, model, options=ServingOptions(context_size=context, speculation='mtp', draft_tokens=draft_tokens, uma_budget_gib=uma_budget), qwen_mtp=prepared)
    assert command[command.index('--context') + 1] == str(context)
    if uma_budget is None:
        assert '--known-prefix-uma-budget-bytes' not in command
    else:
        assert command[command.index('--known-prefix-uma-budget-bytes') + 1] == str(uma_budget * 1024**3)
    assert command[command.index('strix'):][:4] == ['strix', 'serve', '--model', 'qwen3.8-flash-next']
    assert command[command.index('--profile') + 1] == 'fast'
    assert '--http-batch' not in command
    for flag in ('--http-default-temperature', '--prefix-cache', '--numerical-profile', '--known-prefix-prefill-rows', '--mtp-golden'):
        assert flag not in command
    assert f'{prepared.bundle}:/usr/local/share/strix/qwen/main.gguf.mtp-bundle.json:ro' in command
    implicit = build(tmp_path, model, options=ServingOptions(context_size=context, uma_budget_gib=uma_budget), qwen_mtp=prepared)
    assert implicit == command
    for unsupported in (1, 3, 8):
        with pytest.raises(ValueError, match='HTTP MTP uses 7 draft tokens'):
            build(tmp_path, model, options=ServingOptions(context_size=context, draft_tokens=unsupported), qwen_mtp=prepared)
    assert command[command.index('--prompt-ids') + 1] == '/state/seed.ids'
    seed.write_text('0\n')
    with pytest.raises(ValueError, match='at least 17'):
        build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='mtp'), qwen_mtp=prepared)
    outside = tmp_path / 'outside.ids'
    outside.write_text('\n'.join(map(str, range(29))))
    prepared = replace(prepared, prompt_ids=outside)
    with pytest.raises(ValueError, match='inside its state directory'):
        build(tmp_path, model, options=ServingOptions(context_size=8192, speculation='mtp'), qwen_mtp=prepared)


@pytest.mark.parametrize('family, method', [('deepseek-v4.1-flash-1017', 'dspark'), ('glm-5.3-flash', 'mtp')])
def test_omitted_speculation_uses_the_native_qualified_author_defaults(tmp_path, family, method):
    model = fixture_model(tmp_path, family)
    implicit = build(tmp_path, model)
    explicit = build(tmp_path, model, options=ServingOptions(context_size=1048576, speculation=method))
    assert implicit == explicit
    assert '--no-dspark' not in implicit and '--no-mtp' not in implicit
    if method == 'dspark':
        assert '--dspark' not in implicit
        assert any(':/models/deepseek/draft.gguf:ro' in part for part in implicit)
        assert '--dspark-window' not in implicit  # Retain the native adaptive controller.
    else:
        assert '--mtp-k' not in implicit  # Retain native kmax=3 and adaptive=1.


@pytest.mark.parametrize('budget', [0, -1, True, 1.5, '128'])
def test_invalid_uma_budget_rejected(budget):
    with pytest.raises(ValueError, match='UMA budget'):
        ServingOptions(context_size=262144, uma_budget_gib=budget)


@pytest.mark.parametrize('family', ['deepseek-v4.1-flash-1017', 'glm-5.3-flash'])
def test_qwen_uma_budget_cannot_be_silently_ignored_by_other_models(tmp_path, family):
    model = fixture_model(tmp_path, family)
    with pytest.raises(ValueError, match='only for Qwen'):
        build(tmp_path, model, options=ServingOptions(context_size=1048576, uma_budget_gib=160))


@pytest.mark.parametrize('slots', [1, 4, 8, 16])
def test_explicit_request_limit_reaches_native_server(tmp_path, slots):
    command = build(tmp_path, fixture_model(tmp_path), options=ServingOptions(context_size=8192, concurrent_requests=slots))
    assert command[command.index('--slots') + 1] == str(slots)


def test_blank_layout_uses_the_driver_standard_layout(tmp_path, monkeypatch):
    from ai_toolbox_cockpit.backends.strix import server_runner
    model = fixture_model(tmp_path)
    standard = tmp_path / 'driver-layout.json'
    standard.write_text(json.dumps({'1-2.0/0': {'device': '/dev/tbstream0', 'openable': True},
                                    '1-2.0/1': {'device': '/dev/tbstream1', 'openable': True}}))
    monkeypatch.setattr(server_runner, 'DEFAULT_USB4_LAYOUT', standard)
    command = build(tmp_path, model, layout=None)
    assert f'{standard}:/run/usb4stream-layout.json:ro' in command
    assert '/dev/tbstream0' in command and '/dev/tbstream1' in command
