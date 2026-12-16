from pathlib import Path
import tempfile
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from textual.app import App, ComposeResult
from textual.widgets import Button, Input

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.vllm.amd_acquisition import download_entry
from ai_toolbox_cockpit.backends.vllm.amd_engram import load_bundle
from ai_toolbox_cockpit.backends.vllm.models import VllmModelPanel
from ai_toolbox_cockpit.catalog.loader import load_model_catalog, load_toolbox_catalog
from ai_toolbox_cockpit.widgets import SearchableSelect, ConfirmModal


class ModelsApp(App):
    CSS = AiToolboxCockpitApp.CSS
    active_platform_id = 'strix-halo'
    toolbox_catalog = load_toolbox_catalog()

    def compose(self) -> ComposeResult:
        yield VllmModelPanel(load_model_catalog().backends['vllm'])


class NativeModelsFlowTests(IsolatedAsyncioTestCase):
    async def test_reap_worker_prepare_and_separate_drafter_are_exposed(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            source = Path(temporary) / 'original'
            source.mkdir()
            app = ModelsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                panel = app.query_one(VllmModelPanel)
                panel.select_engine('strix-vllm-amd-usb4', 'vLLM-AMD')
                selector = panel.query_one('#vllm-download-artifact', SearchableSelect)
                selector.value = 'vllm-amd-glm53-reap25-mlx4'
                await pilot.pause()
                entry = panel.selected_artifact()
                for row in download_entry(entry, 1)['download']['files']:
                    with (source / row['path']).open('wb') as stream:
                        stream.truncate(row['size_bytes'])
                panel.query_one('#vllm-download-amd-role', SearchableSelect).value = '1'
                panel.query_one('#vllm-download-directory', Input).value = str(source)
                panel.query_one('#vllm-download-prepared', Input).value = str(Path(temporary) / 'prepared')
                await pilot.pause()
                assert panel.query_one('#vllm-prepare', Button).display
                assert not panel.query_one('#vllm-engram', Button).display
                assert '6 API' in panel.query_one('#vllm-download-amd-placement', Input).placeholder
                selected, rank, _ = panel._amd_acquisition(entry)
                assert rank == 1 and len([r for r in selected['download']['files'] if r['path'].endswith('.safetensors')]) == 24
                panel.prepare_pressed()
                await pilot.pause()
                assert isinstance(app.screen, ConfirmModal)
                assert 'amd_reap_prepare' in app.screen.message and '--rank 1' in app.screen.message
                assert 'projection' not in app.screen.message and 'Engram' not in app.screen.message
                await app.pop_screen()
                selector.value = 'vllm-amd-glm53-reap25-dspark-bf16'
                await pilot.pause()
                draft = panel.selected_artifact()
                assert draft['artifact_role'] == 'draft'
                assert {r['path'] for r in draft['download']['files']} == {'config.json', 'config.py', 'model.safetensors'}
                assert not panel.query_one('#vllm-prepare', Button).display
                assert not panel.query_one('#vllm-engram', Button).display

    async def test_reap_controls_prefill_saved_drafter_but_preserve_server_override(self):
        from ai_toolbox_cockpit.backends.vllm.amd_server import AmdPairControls
        from ai_toolbox_cockpit.settings import save_backend_settings
        class Form(App):
            def compose(self):
                yield AmdPairControls()
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            save_backend_settings('vllm', {'artifact_paths': {'vllm-amd-glm53-reap25-dspark-bf16': {'source': '/models/drafter'}}})
            for override in (None, '/explicit/drafter'):
                if override:
                    save_backend_settings('vllm', {'amd_nodes': {'vllm-amd-glm53-reap25-mlx4': {'draft_directory': override}}})
                app = Form()
                async with app.run_test(size=(120, 50)) as pilot:
                    controls = app.query_one(AmdPairControls)
                    controls.select_model('vllm-amd-glm53-reap25-mlx4')
                    await pilot.pause()
                    assert controls.values()['draft_directory'] == (override or '/models/drafter')

    async def test_reap_server_visited_before_download_fills_blank_path_on_return(self):
        from ai_toolbox_cockpit.backends.vllm.amd_server import AmdPairControls
        from ai_toolbox_cockpit.settings import save_backend_settings
        class Form(App):
            def compose(self):
                yield AmdPairControls()
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            app = Form()
            async with app.run_test(size=(120, 50)) as pilot:
                controls = app.query_one(AmdPairControls)
                controls.select_model('vllm-amd-glm53-reap25-mlx4')
                await pilot.pause()
                controls._save()
                assert controls.values()['draft_directory'] == ''
                save_backend_settings('vllm', {'artifact_paths': {'vllm-amd-glm53-reap25-dspark-bf16': {'source': '/newly/downloaded'}}})
                controls.select_model('vllm-amd-glm53-reap25-mlx4')
                await pilot.pause()
                assert controls.values()['draft_directory'] == '/newly/downloaded'
                controls.query_one('#vllm-amd-draft_directory', Input).value = '/explicit'
                controls.select_model('vllm-amd-glm53-reap25-mlx4')
                await pilot.pause()
                assert controls.values()['draft_directory'] == '/explicit'

    async def test_worker_prepare_and_engram_preview_use_real_selected_role_and_pin(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            source = Path(temporary) / 'original'
            source.mkdir()
            app = ModelsApp()
            async with app.run_test(size=(80, 24)) as pilot:
                panel = app.query_one(VllmModelPanel)
                panel.select_engine('strix-vllm-amd-usb4', 'vLLM-AMD')
                await pilot.pause()
                panel.query_one('#vllm-download-artifact', SearchableSelect).value = 'vllm-amd-deepseek41-flash1017-native'
                await pilot.pause()
                entry = panel.selected_artifact()
                assert entry['id'] == 'vllm-amd-deepseek41-flash1017-native'
                for item in download_entry(entry, 1)['download']['files']:
                    with (source / item['path']).open('wb') as stream:
                        stream.truncate(item['size_bytes'])
                panel.query_one('#vllm-download-amd-role', SearchableSelect).value = '1'
                panel.query_one('#vllm-download-directory', Input).value = str(source)
                panel.query_one('#vllm-download-prepared', Input).value = str(Path(temporary) / 'prepared')
                await pilot.pause()
                prepare = panel.query_one('#vllm-prepare', Button)
                engram = panel.query_one('#vllm-engram', Button)
                assert prepare.display and not prepare.disabled
                assert engram.display and not engram.disabled
                assert not panel.query_one('#vllm-download-engine', SearchableSelect).parent.display
                assert engram.region.right <= engram.parent.content_region.right
                panel.prepare_pressed()
                await pilot.pause()
                assert isinstance(app.screen, ConfirmModal)
                assert 'worker node' in app.screen.message and '--rank 1' in app.screen.message
                assert 'amd_native_prepare' in app.screen.message
                await app.pop_screen()
                panel.engram_pressed()
                await pilot.pause()
                assert isinstance(app.screen, ConfirmModal)
                assert 'worker node Engram' in app.screen.message
                assert load_bundle()['revision'] in app.screen.message
                assert '--rank 1' in app.screen.message

    async def test_worker_download_keeps_selection_across_anonymous_dialog(self):
        from contextlib import nullcontext
        from ai_toolbox_cockpit.widgets import HfTokenModal
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            app = ModelsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                panel = app.query_one(VllmModelPanel)
                panel.select_engine('strix-vllm-amd-usb4', 'vLLM-AMD')
                await pilot.pause()
                panel.query_one('#vllm-download-artifact', SearchableSelect).value = 'vllm-amd-deepseek41-flash1017-native'
                await pilot.pause()
                panel.query_one('#vllm-download-amd-role', SearchableSelect).value = '1'
                panel.query_one('#vllm-download-directory', Input).value = temporary + '/worker'
                await pilot.pause()
                with patch.object(app, 'suspend', return_value=nullcontext()), patch('ai_toolbox_cockpit.backends.vllm.models.subprocess.run') as run, patch('ai_toolbox_cockpit.backends.vllm.models.incomplete_files', return_value=[]):
                    panel.download_pressed()
                    await pilot.pause()
                    app.screen.dismiss(True)
                    await pilot.pause()
                    assert isinstance(app.screen, HfTokenModal)
                    # A later form change must not broaden the confirmed worker download.
                    panel.query_one('#vllm-download-amd-role', SearchableSelect).value = '0'
                    app.screen.dismiss(False)
                    await pilot.pause()
                    run.assert_called_once()
                    command = run.call_args.args[0]
                    assert not any(value.endswith('.safetensors') for value in command)
                    assert 'config.json' in command and 'tokenizer.json' in command
                    environment = run.call_args.kwargs['env']
                    assert environment['HF_HUB_DISABLE_IMPLICIT_TOKEN'] == '1'
                    assert 'HF_TOKEN' not in environment
                    panel.download_pressed()
                    await pilot.pause()
                    app.screen.dismiss(True)
                    await pilot.pause()
                    app.screen.dismiss(None)
                    await pilot.pause()
                    run.assert_called_once()

    async def test_engram_anonymous_and_cancel_keep_pinned_worker_command(self):
        from contextlib import nullcontext
        from ai_toolbox_cockpit.widgets import HfTokenModal
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            app = ModelsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                panel = app.query_one(VllmModelPanel)
                panel.select_engine('strix-vllm-amd-usb4', 'vLLM-AMD')
                await pilot.pause()
                panel.query_one('#vllm-download-artifact', SearchableSelect).value = 'vllm-amd-deepseek41-flash1017-native'
                await pilot.pause()
                panel.query_one('#vllm-download-amd-role', SearchableSelect).value = '1'
                panel.query_one('#vllm-download-prepared', Input).value = temporary + '/prepared'
                await pilot.pause()
                with patch.object(app, 'suspend', return_value=nullcontext()), patch('ai_toolbox_cockpit.backends.vllm.models.subprocess.run') as run:
                    for token in (None, False):
                        panel.engram_pressed()
                        await pilot.pause()
                        app.screen.dismiss(True)
                        await pilot.pause()
                        assert isinstance(app.screen, HfTokenModal)
                        app.screen.dismiss(token)
                        await pilot.pause()
                        if token is None:
                            run.assert_not_called()
                    run.assert_called_once()
                    command = run.call_args.args[0]
                    assert command[command.index('--rank')+1] == '1'
                    assert run.call_args.kwargs['env']['HF_HUB_DISABLE_IMPLICIT_TOKEN'] == '1'


class DeepSeek1214FlowTests(IsolatedAsyncioTestCase):
    async def test_worker_download_uses_pinned_rank_and_automatic_draft(self):
        from ai_toolbox_cockpit.backends.vllm import amd_1214
        with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', {'XDG_CONFIG_HOME': temp}):
            app = ModelsApp()
            async with app.run_test(size=(105, 44)) as pilot:
                panel = app.query_one(VllmModelPanel)
                panel.select_engine('strix-vllm-amd-usb4', 'vLLM-AMD USB4')
                await pilot.pause()
                self.assertEqual(panel.selected_artifact()['id'], amd_1214.MODEL)
                panel.query_one('#vllm-download-amd-role', SearchableSelect).value = '1'
                await pilot.pause()
                selected, rank, placement = panel._amd_acquisition(panel.selected_artifact())
                self.assertEqual((rank, placement), (1, None))
                self.assertEqual(sum(item['path'].startswith('strix-') for item in selected['download']['files']), 40)
                self.assertFalse(panel.query_one('#vllm-prepare', Button).display)
                self.assertFalse(panel.query_one('#vllm-engram', Button).display)
                box = app.toolbox_catalog.toolboxes['strix-vllm-amd-usb4']
                with patch.object(amd_1214.subprocess, 'run') as run:
                    path = amd_1214.prepare(Path(temp)/'model', 1, box.image)
                    self.assertEqual(path.name, 'rank1')
                    commands = [c.args[0] for c in run.call_args_list]
                    self.assertEqual(len(commands), 4)
                    self.assertTrue(all(box.image in c and '--device' not in c for c in commands))
                    self.assertTrue(all(selected['revision'] in c for c in commands[:3]))
                    self.assertIn('12-23', commands[1])
                    self.assertIn('/models/dspark', commands[3])
                    with self.assertRaises(ValueError):
                        amd_1214.prepare(path.parent, 0, box.image)
