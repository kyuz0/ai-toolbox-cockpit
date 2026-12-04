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
    async def test_worker_prepare_and_engram_preview_use_real_selected_role_and_pin(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict('os.environ', {'XDG_CONFIG_HOME': temporary}):
            source = Path(temporary) / 'original'
            source.mkdir()
            app = ModelsApp()
            async with app.run_test(size=(80, 24)) as pilot:
                panel = app.query_one(VllmModelPanel)
                panel.select_engine('strix-vllm-amd-usb4', 'vLLM-AMD')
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
