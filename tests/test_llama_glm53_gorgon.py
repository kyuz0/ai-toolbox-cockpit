"""The serialized Gorgon GLM recipe reaches downloads, controls and commands."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.widgets import Checkbox, Input, TabbedContent

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.llama_cpp.config import get_model_config
from ai_toolbox_cockpit.backends.llama_cpp.model_manager import get_download_cmd, get_local_vision_projectors, scan_local_models
from ai_toolbox_cockpit.backends.llama_cpp.models import get_download_sources
from ai_toolbox_cockpit.backends.llama_cpp.server import LlamaCppServerPanel
from ai_toolbox_cockpit.backends.llama_cpp.server_runner import build_server_cmd
from ai_toolbox_cockpit.catalog import load_model_catalog, load_toolbox_catalog
from ai_toolbox_cockpit.catalog.schema import CatalogError, _validate_llama_toolbox_backend_config
from ai_toolbox_cockpit.settings import get_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect

TOOLBOX = 'strix-halo-llama-vulkan-rocmfpx'
MODEL = 'llama-cafonez-glm-5-3-flash-gorgon-gguf'
PROJECTOR = 'GLM-5.3-Flash-mmproj-bf16.gguf'


def recipe():
    entry = next(e for e in load_model_catalog().backends['llama_cpp'].entries if e['id'] == MODEL)
    profile = load_toolbox_catalog().toolboxes[TOOLBOX].backend_config['launch_profiles']['glm53-gorgon']
    return entry, profile


def test_final_glm_bundles_pin_both_publishers_and_exact_bytes(tmp_path):
    entry, profile = recipe()
    main, auxiliary = get_download_sources([entry])
    assert main['revision'] == '7ce8c3507c2a361a08ac8e4047db42037fc1ee64'
    files = next(iter(main['download_bundles'].values()))
    assert len(files) == 4 and sum(f['size_bytes'] for f in files) == 154119930880
    assert auxiliary['repo'] == 'avar6/GLM-5.3-Flash-BF16-gguf'
    assert auxiliary['revision'] == '439e084af169d1ca351a129cc84f887228cd4fd8'
    assert next(iter(auxiliary['download_bundles'].values())) == [{'path': PROJECTOR, 'size_bytes': 1164010144}]
    with patch('ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir', return_value=tmp_path):
        command = get_download_cmd(main['repo'], 'Q5K-IQ3S 3.84bpw (four shards)', main['revision'], files=[f['path'] for f in files])
    assert command[command.index('--revision') + 1] == main['revision']
    assert command[-4:] == [f['path'] for f in files]
    assert profile['recommended_use']['model_id'] == entry['id']


def test_projector_discovery_uses_only_the_declared_auxiliary_repository(tmp_path):
    target = tmp_path / 'GLM-5.3-Flash-Gorgon-GGUF' / 'GLM-5.3-Flash-Q5K-IQ3S-00001-of-00004.gguf'
    target.parent.mkdir(); target.write_bytes(b'GGUF')
    expected = tmp_path / 'GLM-5.3-Flash-BF16-gguf' / PROJECTOR
    expected.parent.mkdir(); expected.write_bytes(b'GGUF')
    unrelated = tmp_path / 'other-publisher' / PROJECTOR
    unrelated.parent.mkdir(); unrelated.write_bytes(b'GGUF')
    with patch('ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir', return_value=tmp_path):
        assert get_local_vision_projectors(str(target), [PROJECTOR]) == []
        assert get_local_vision_projectors(str(target), [PROJECTOR], repo='avar6/GLM-5.3-Flash-BF16-gguf') == [expected]


@pytest.mark.parametrize('environment', [{'BAD=NAME': '1'}, {'GOOD': 1}, ['BAD'], {'GOOD': 'bad\0value'}])
def test_profile_rejects_invalid_container_environment(environment):
    _, profile = recipe()
    import copy
    candidate = copy.deepcopy(profile)
    candidate['recommended_use']['server_defaults']['environment'] = environment
    with pytest.raises(CatalogError):
        _validate_llama_toolbox_backend_config(candidate, 'glm53')


def test_glm_profile_ui_command_and_saved_context_override(tmp_path):
    root = tmp_path / 'models'
    target = root / 'GLM-5.3-Flash-Gorgon-GGUF' / 'GLM-5.3-Flash-Q5K-IQ3S-00001-of-00004.gguf'
    target.parent.mkdir(parents=True); target.write_bytes(b'GGUF')
    for index in range(2, 5):
        target.with_name(target.name.replace('00001', f'{index:05}')).write_bytes(b'GGUF')
    projector = root / 'GLM-5.3-Flash-BF16-gguf' / PROJECTOR
    projector.parent.mkdir()
    with projector.open('wb') as stream:
        stream.truncate(1164010144)
    with patch('ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir', return_value=root):
        inventory = scan_local_models()
    assert len(inventory) == 1, 'The projector must not appear as a main model.'
    model_path = inventory[0]['path']
    assert '*-of-*' in model_path
    assert get_model_config(model_path)['id'] == MODEL

    async def check():
        with (
            patch('ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir', return_value=root),
            patch('ai_toolbox_cockpit.backends.llama_cpp.server.detect_container_engines', return_value=[SimpleNamespace(value='podman')]),
            patch('ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed'),
            patch('ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update'),
            patch('ai_toolbox_cockpit.app.load_active_platform', return_value='strix-halo'),
            patch('ai_toolbox_cockpit.app.save_active_platform'),
        ):
            app = AiToolboxCockpitApp()
            async with app.run_test(size=(150, 70)) as pilot:
                app.query_one(TabbedContent).active = 'tab-servers'
                app.query_one('#server-backend-select', SearchableSelect).value = 'llama_cpp'
                await pilot.pause()
                app.query_one('#llama-image', SearchableSelect).value = TOOLBOX
                await pilot.pause()
                panel = app.query_one(LlamaCppServerPanel)
                assert app.query_one('#llama-model', SearchableSelect).value == model_path
                assert app.query_one('#llama-launch-profile', SearchableSelect).value == 'glm53-gorgon'
                assert app.query_one('#llama-projector', SearchableSelect).value == str(projector)
                assert not app.query_one('#llama-no-mmap', Checkbox).value
                defaults = recipe()[1]['recommended_use']['server_defaults']
                assert app.query_one('#llama-context', Input).value == str(defaults['context_size'])
                app.query_one('#llama-context', Input).value = '2097152'
                await pilot.pause()
                panel.refresh_model_inventory(); panel._apply_selected_launch_profile()
                await pilot.pause()
                assert app.query_one('#llama-model', SearchableSelect).value == model_path
                assert app.query_one('#llama-context', Input).value == '2097152'
                with patch.object(app, 'push_screen'):
                    panel.start_pressed()
                command = panel._pending_command
                assert command[command.index('-c') + 1] == '2097152'
                assert '--no-mmap' not in command and '--spec-type' not in command
                assert command[command.index('--mmproj') + 1].endswith('/GLM-5.3-Flash-BF16-gguf/' + PROJECTOR)
                for key, value in defaults['environment'].items():
                    assert key + '=' + value in command[:command.index('llama-server')]
                with patch.object(app, 'suspend', return_value=nullcontext()), patch('ai_toolbox_cockpit.backends.llama_cpp.server.run_foreground_server'):
                    panel._start_confirmed(True)
                assert get_backend_settings('llama_cpp')['context'] == '2097152'
            restored = AiToolboxCockpitApp()
            async with restored.run_test(size=(150, 70)) as pilot:
                restored.query_one(TabbedContent).active = 'tab-servers'
                restored.query_one('#server-backend-select', SearchableSelect).value = 'llama_cpp'
                await pilot.pause()
                assert restored.query_one('#llama-context', Input).value == '2097152'
    asyncio.run(check())
