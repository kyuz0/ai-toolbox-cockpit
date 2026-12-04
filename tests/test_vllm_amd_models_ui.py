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
