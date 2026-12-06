"""Qwen4 catalogue bundles and the actual profile/control/command path."""
import asyncio
import copy
from contextlib import nullcontext
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.app import App
from textual.widgets import Input

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.catalog import load_model_catalog, load_toolbox_catalog
from ai_toolbox_cockpit.backends.llama_cpp.config import get_model_config, get_toolbox_defaults
from ai_toolbox_cockpit.backends.llama_cpp.models import get_download_sources
from ai_toolbox_cockpit.backends.llama_cpp.server import LlamaCppServerPanel
from ai_toolbox_cockpit.backends.llama_cpp.server_runner import build_server_cmd
from ai_toolbox_cockpit.settings import get_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect

TOOLBOX = 'strix-halo-llama-rocm-10-0'


def test_exact_qwen4_bundles_and_profiles_share_the_normal_toolbox():
    entries = load_model_catalog().backends['llama_cpp'].entries
    models = [entry for entry in entries if entry['id'].startswith('llama-unsloth-qwen4-')]
    assert len(models) == 2
    sizes = {'q4': 46479593760, 'q8': 62290657568}
    profiles = load_toolbox_catalog().toolboxes[TOOLBOX].backend_config['launch_profiles']
    for quant in ['q4', 'q8']:
        entry = next(e for e in models if f'-{quant}xl-' in e['id'])
        assert entry['revision'] == '85a51187d937d87d799be9a10fa30732ee31432c'
        files = next(iter(entry['download_bundles'].values()))
        assert len(files) == 2 and sum(f['size_bytes'] for f in files) == sizes[quant]
        assert get_toolbox_defaults(entry, TOOLBOX)['context_size'] == 68096
        assert get_toolbox_defaults(entry, TOOLBOX)['ubatch_size'] == 2048
        assert entry['mtp']['default_draft_n'] == 2
        assert profiles[f'strix-llama-qwen4-{quant}xl-q8-engram']['recommended_use']['model_id'] == entry['id']
        assert ('engram/' in files[1]['path']) == (quant == 'q4')
    sources = get_download_sources(models)
    table = next(s for s in sources if s['role'] == 'engram')
    assert sum(f['size_bytes'] for f in next(iter(table['download_bundles'].values()))) == 21760487616


@pytest.mark.parametrize('quant', ['q4', 'q8'])
def test_qwen4_profile_defaults_and_saved_large_override(tmp_path, quant):
    root = tmp_path / 'models'
    repo = root / 'unsloth/Qwen4-35B-A3B-GGUF'
    directory = repo / f'UD-{quant.upper()}_K_XL'
    directory.mkdir(parents=True)
    target = directory / f'Qwen4-35B-A3B-UD-{quant.upper()}_K_XL-00001-of-00002.gguf'
    target.write_bytes(b'main')
    if quant == 'q8':
        target.with_name(target.name.replace('00001', '00002')).write_bytes(b'table')
    else:
        (repo / 'engram').mkdir()
        (repo / 'engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file').write_bytes(b'table')
    config = copy.deepcopy(get_model_config(str(target)))
    assert config is not None
    if quant == 'q4':
        # Small file fixture; exact production byte count is checked above and on GPU hosts.
        config['engram']['size_bytes'] = 5
        projector = repo / 'mmproj-BF16.gguf'
        projector.write_bytes(b'bad')
        config['vision_projector']['size_bytes'] = 7

    class TestApp(App):
        CSS = AiToolboxCockpitApp.CSS
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield LlamaCppServerPanel(id='server')

    async def check():
        with patch('ai_toolbox_cockpit.backends.llama_cpp.server.scan_local_models', return_value=[{'name': target.name, 'path': str(target)}]), patch('ai_toolbox_cockpit.backends.llama_cpp.server.get_model_config', return_value=config), patch('ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config', return_value=config), patch('ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir', return_value=root), patch('ai_toolbox_cockpit.backends.llama_cpp.server.detect_container_engines', return_value=[SimpleNamespace(value='podman')]):
            if quant == 'q4':
                early = TestApp()
                async with early.run_test(size=(150, 70)) as pilot:
                    await pilot.pause()
                    early_panel = early.query_one('#server', LlamaCppServerPanel)
                    assert early.query_one('#llama-projector', SearchableSelect).value == ''
                    with patch.object(early, 'push_screen'):
                        early_panel.start_pressed()
                    with patch.object(early, 'suspend', return_value=nullcontext()), patch('ai_toolbox_cockpit.backends.llama_cpp.server.run_foreground_server'):
                        early_panel._start_confirmed(True)
                    assert get_backend_settings('llama_cpp')['vision_projector_path'] is None
                projector.write_bytes(b'vision!')
            app = TestApp()
            async with app.run_test(size=(150, 70)) as pilot:
                await pilot.pause()
                panel = app.query_one('#server', LlamaCppServerPanel)
                assert app.query_one('#llama-launch-profile', SearchableSelect).value == f'strix-llama-qwen4-{quant}xl-q8-engram'
                assert app.query_one('#llama-context', Input).value == '68096'
                assert app.query_one('#llama-ubatch', Input).value == '2048'
                assert app.query_one('#llama-mtp-mode', SearchableSelect).value == 'mtp'
                if quant == 'q4':
                    selected = app.query_one('#llama-projector', SearchableSelect)
                    assert selected.value == str(projector)
                    panel._refresh_projector_controls(None, str(target))
                    panel._refresh_projector_controls(config, str(target))
                    assert selected.value == str(projector)
                    selected.value = ''
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    assert selected.value == ''
                if os.environ.get('COCKPIT_SCREENSHOTS_DIR'):
                    app.save_screenshot(f'llama-qwen4-{quant}-profile.svg', os.environ['COCKPIT_SCREENSHOTS_DIR'])
                app.query_one('#llama-mtp-mode', SearchableSelect).value = 'baseline'
                app.query_one('#llama-context', Input).value = '16777216'
                await pilot.pause()
                panel.refresh_model_inventory()
                panel._apply_selected_launch_profile()
                await pilot.pause()
                assert app.query_one('#llama-context', Input).value == '16777216'
                assert app.query_one('#llama-mtp-mode', SearchableSelect).value == 'baseline'
                with patch('ai_toolbox_cockpit.backends.llama_cpp.server.build_server_cmd', wraps=build_server_cmd), patch.object(app, 'push_screen'):
                    panel.start_pressed()
                command = panel._pending_command
                assert command[command.index('-c') + 1] == '16777216'
                assert '--spec-type' not in command
                assert ('--ple' in command) == (quant == 'q4')
                with patch.object(app, 'suspend', return_value=nullcontext()), patch('ai_toolbox_cockpit.backends.llama_cpp.server.run_foreground_server'):
                    panel._start_confirmed(True)
                assert get_backend_settings('llama_cpp')['context'] == '16777216'
            restored = TestApp()
            async with restored.run_test(size=(150, 70)) as pilot:
                await pilot.pause()
                assert restored.query_one('#llama-context', Input).value == '16777216'
                assert restored.query_one('#llama-mtp-mode', SearchableSelect).value == 'baseline'
                if quant == 'q4':
                    assert restored.query_one('#llama-projector', SearchableSelect).value == ''
    asyncio.run(check())


def test_q4_projector_download_is_exact_and_does_not_replace_the_engram():
    entries = load_model_catalog().backends['llama_cpp'].entries
    model = next(m for m in entries if m['id'] == 'llama-unsloth-qwen4-35b-a3b-q4xl-q8-engram')
    projector = next(s for s in get_download_sources([model]) if s['role'] == 'vision_projector')
    assert projector['revision'] == model['revision']
    assert next(iter(projector['download_bundles'].values())) == [{'path': 'mmproj-BF16.gguf', 'size_bytes': 902822144}]
    assert model['engram']['required'] is True
    assert model['mtp']['default_draft_n'] == 2
