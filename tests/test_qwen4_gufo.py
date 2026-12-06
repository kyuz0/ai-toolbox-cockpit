import copy
from pathlib import Path
from unittest.mock import patch

import pytest
from ai_toolbox_cockpit.backends.gufo import model_manager as manager
from ai_toolbox_cockpit.backends.gufo.server_runner import build_server_cmd
from ai_toolbox_cockpit.catalog import CatalogError, ModelCatalog, load_model_catalog

MODEL = 'gufo-qwen4-35b-a3b-ud-q4-k-xl'


def test_download_lists_both_pinned_shards_without_a_fake_mtp_sidecar(tmp_path):
    model = manager.get_model(MODEL)
    commands = manager.get_download_commands(model, tmp_path)
    assert len(commands) == 1
    assert all(f['path'] in commands[0] for f in model['files'])
    assert commands[0][commands[0].index('--revision') + 1] == model['revision']
    assert manager.model_size(model) == 36239364384
    assert model['context_size'] == 1048576
    assert model['speculation'] == {'mode': 'mtp', 'embedded': True, 'draft_tokens': 7}


def test_split_shard_locations_keep_names_and_embedded_mtp_in_generated_command(tmp_path):
    model = copy.deepcopy(manager.get_model(MODEL))
    paths = {}
    for index, item in enumerate(model['files']):
        item['size_bytes'] = 4
        path = tmp_path / f'disk{index}' / Path(item['path']).name
        path.parent.mkdir(); path.write_bytes(b'GGUF')
        paths[item['path']] = path
    resolved = {'targets': paths, 'model': paths[model['model_path']], 'sidecar': None, 'vision': None}
    with patch('ai_toolbox_cockpit.backends.gufo.server_runner.get_model', return_value=model), patch('ai_toolbox_cockpit.backends.gufo.server_runner.resolved_files', return_value=resolved):
        command = build_server_cmd(engine='podman', image='own/gufo:tested', engine_args=[], platform_id='strix-halo', model_id=MODEL, speculation_mode='mtp', context_size=2097152)
    assert command[command.index('--speculative') + 1] == 'mtp'
    assert '--mtp-model' not in command and '--draft-tokens' not in command
    assert command[command.index('--context') + 1] == '2097152'
    for path in paths.values():
        assert f'{path}:/models/target/{path.name}:ro' in command


def test_missing_only_repair_does_not_download_embedded_mtp_or_complete_shard(tmp_path):
    model = manager.get_model(MODEL)
    resolved = {'targets': {f['path']: (Path('/present') if i == 0 else None) for i, f in enumerate(model['files'])}, 'model': Path('/present'), 'sidecar': None, 'vision': None}
    with patch.object(manager, 'resolved_files', return_value=resolved):
        assert manager.missing_files(model) == [model['files'][1]['path']]
        commands = manager.get_download_commands(model, tmp_path, missing_only=True)
        assert len(commands) == 1
        assert model['files'][1]['path'] in commands[0]
        assert model['files'][0]['path'] not in commands[0]

from unittest import IsolatedAsyncioTestCase
from textual.widgets import TabbedContent
from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect
from ai_toolbox_cockpit.backends.gufo.models import GufoModelPanel


class Qwen4VisionUITests(IsolatedAsyncioTestCase):
    async def test_both_vision_defaults_and_projector_only_repair_dialog(self):
        model = manager.get_model(MODEL)
        resolved = {'targets': {f['path']: Path('/present') / Path(f['path']).name for f in model['files']}, 'model': Path('/present/model.gguf'), 'sidecar': None, 'vision': None}
        with patch('ai_toolbox_cockpit.app.load_active_platform', return_value='strix-halo'), patch('ai_toolbox_cockpit.app.save_active_platform'), patch('ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update'), patch('ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed'), patch.object(manager, 'resolved_files', return_value=resolved), patch('ai_toolbox_cockpit.backends.gufo.server.resolved_files', return_value=resolved):
            app = AiToolboxCockpitApp()
            async with app.run_test(size=(180, 60)) as pilot:
                app.query_one(TabbedContent).active = 'tab-models'
                app.query_one('#model-backend-select', SearchableSelect).value = 'gufo'
                app.query_one('#gufo-download-model', SearchableSelect).value = MODEL
                await pilot.pause()
                self.assertEqual(app.query_one('#gufo-download-vision', SearchableSelect).value, 'on')
                panel = app.query_one(GufoModelPanel)
                panel._pending_model = model
                panel._pending_directory = Path('/tmp/models')
                panel._pending_vision = True
                panel._confirm_download()
                await pilot.pause()
                self.assertIsInstance(app.screen, ConfirmModal)
                self.assertIn('mmproj-BF16.gguf', app.screen.copy_text)
                self.assertNotIn('UD-Q4_K_XL/', app.screen.copy_text)
                self.assertNotIn('sidecar', app.screen.message)
                app.pop_screen()
                app.query_one(TabbedContent).active = 'tab-servers'
                app.query_one('#server-backend-select', SearchableSelect).value = 'gufo'
                app.query_one('#gufo-model', SearchableSelect).value = MODEL
                await pilot.pause()
                vision = app.query_one('#gufo-vision', SearchableSelect)
                self.assertEqual(vision.value, 'on')
                self.assertFalse(vision.disabled)
                self.assertEqual(app.query_one('#gufo-speculation', SearchableSelect).value, 'mtp')
                server = app.query_one('GufoServerPanel')
                server.refresh_model_inventory()
                await pilot.pause()
                self.assertEqual(vision.value, 'on')
                vision.value = 'off'
                server.refresh_model_inventory()
                await pilot.pause()
                self.assertEqual(vision.value, 'off')
