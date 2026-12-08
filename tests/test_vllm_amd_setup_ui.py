import json
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from textual.app import App
from textual.containers import VerticalScroll
from textual.widgets import Input, Collapsible

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.vllm.amd_discovery import LanAddress, LocalSetup
from ai_toolbox_cockpit.backends.vllm.amd_server import AmdPairControls
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect

MODEL = 'vllm-amd-deepseek41-flash1017-native'
LAYOUT = {f'{i//2}-2.0/data{i%2}': {'device': f'/dev/tbstream{i}', 'openable': True} for i in range(4)}
SETUP = LocalSetup((LanAddress('eth0', '192.0.2.10'),), LAYOUT, '2 links, 4 streams')


class SetupApp(App):
    CSS = AiToolboxCockpitApp.CSS
    def compose(self):
        with VerticalScroll():
            yield AmdPairControls()


class SetupTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.env = patch.dict('os.environ', {'XDG_CONFIG_HOME': self.directory.name})
        self.env.start()
        self.discovery = patch('ai_toolbox_cockpit.backends.vllm.amd_server.discover_local_setup', return_value=SETUP)
        self.mock_discovery = self.discovery.start()

    def tearDown(self):
        self.discovery.stop()
        self.env.stop()
        self.directory.cleanup()

    async def open_controls(self, app, pilot):
        controls = app.query_one(AmdPairControls)
        controls.select_model(MODEL)
        await app.workers.wait_for_complete()
        await pilot.pause()
        return controls

    async def test_head_detection_layout_copy_and_readable_controls(self):
        app = SetupApp()
        async with app.run_test(size=(80, 24)) as pilot:
            controls = await self.open_controls(app, pilot)
            values = controls.values()
            self.assertEqual((values['role'], values['coordinator'], values['local_address'], values['control_interface']), ('head','192.0.2.10','192.0.2.10','eth0'))
            self.assertEqual(json.loads(Path(values['layout']).read_text()), LAYOUT)
            self.assertTrue(Path(values['layout']).is_relative_to(self.directory.name))
            controls.copy_address()
            self.assertEqual(app.clipboard, '192.0.2.10')
            self.assertEqual(app.query_one('#vllm-amd-coordinator', Input).outer_size.height, 1)
            self.assertEqual(app.query_one('#vllm-amd-detect').outer_size.height, 1)
            self.assertLess(app.query_one('#vllm-amd-detect').outer_size.width, 30)
            self.assertTrue(controls.query_one('#vllm-amd-connection', Collapsible).collapsed)
            app.save_screenshot('/tmp/cockpit-amd-setup-80.svg')

    async def test_worker_role_from_preparation_and_explicit_peer_persists(self):
        prepared = Path(self.directory.name)/'prepared'
        prepared.mkdir()
        (prepared/'vllm-amd-storage.json').write_text('{"rank":1}')
        save_backend_settings('vllm', {'artifact_paths': {MODEL: {'prepared': str(prepared)}}})
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            self.assertEqual(controls.values()['role'],'worker')
            self.assertEqual(controls.values()['coordinator'],'')
            controls.query_one('#vllm-amd-coordinator',Input).value='192.0.2.99'
            await pilot.pause()
            controls.detect_local_setup()
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(controls.values()['coordinator'],'192.0.2.99')
            self.assertTrue(controls.query_one('#vllm-amd-api_host',Input).disabled)

    async def test_detected_values_refresh_manual_overrides_and_context_survive_restart(self):
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            controls.query_one('#vllm-amd-context',Input).value='2097152'
            await pilot.pause()
            self.mock_discovery.return_value = LocalSetup((LanAddress('eth0','192.0.2.20'),),LAYOUT,'ready')
            controls.detect_local_setup()
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(controls.values()['local_address'],'192.0.2.20')
            self.assertEqual(controls.values()['coordinator'],'192.0.2.20')
            controls.query_one('#vllm-amd-local_address',Input).value='192.0.2.99'
            await pilot.pause()
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            self.assertEqual(controls.values()['local_address'],'192.0.2.99')
            self.assertEqual(controls.values()['context'],'2097152')

    async def test_ambiguous_lan_requires_choice_and_role_change_clears_automatic_peer(self):
        self.mock_discovery.return_value=LocalSetup((LanAddress('eth0','192.0.2.10'),LanAddress('eth1','192.0.2.11')),None,'Connect both cables.')
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            self.assertEqual(controls.values()['local_address'],'')
            controls.query_one('#vllm-amd-lan',SearchableSelect).value='eth1|192.0.2.11'
            await pilot.pause()
            self.assertEqual(controls.values()['coordinator'],'192.0.2.11')
            controls.query_one('#vllm-amd-role',SearchableSelect).value='worker'
            await pilot.pause()
            self.assertEqual(controls.values()['coordinator'],'')
            self.assertEqual(get_backend_settings('vllm')['amd_nodes'][MODEL]['role'],'worker')

    async def test_failed_refresh_clears_automatic_layout_and_preserves_manual_lan(self):
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            controls.query_one('#vllm-amd-lan',SearchableSelect).value='eth0|192.0.2.10'
            await pilot.pause()
            self.mock_discovery.return_value=LocalSetup((LanAddress('eth1','192.0.2.11'),),None,'Connect both cables.')
            controls.detect_local_setup()
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(controls.values()['local_address'],'192.0.2.10')
            self.assertEqual(controls.values()['control_interface'],'eth0')
            self.assertEqual(controls.values()['layout'],'')
            self.assertFalse(controls.query_one('#vllm-amd-connection',Collapsible).collapsed)

    async def test_preparation_refreshes_automatic_role_and_manual_role_survives(self):
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            self.assertEqual(controls.values()['role'],'head')
            save_backend_settings('vllm', {'amd_acquisition': {MODEL: {'rank': 1}}})
            controls.select_model(MODEL)
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(controls.values()['role'],'worker')
            self.assertEqual(controls.values()['coordinator'],'')
            controls.query_one('#vllm-amd-role',SearchableSelect).value='head'
            await pilot.pause()
            controls.select_model(MODEL)
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(controls.values()['role'],'head')

    async def test_start_rechecks_live_mapping_even_when_device_numbers_are_reused(self):
        from types import SimpleNamespace
        from ai_toolbox_cockpit.backends.vllm.amd_server import prepare_amd_launch
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            command=['podman','run',*[v for i in range(4) for v in ('--device',f'/dev/tbstream{i}')]]
            with patch('ai_toolbox_cockpit.backends.vllm.amd_discovery.usb4_layout',return_value=(LAYOUT,'ready')) as live, patch('ai_toolbox_cockpit.backends.vllm.amd_readiness.validate_amd_node'), patch('ai_toolbox_cockpit.backends.vllm.amd_readiness.validate_amd_checkpoint',return_value=SimpleNamespace(external_engram_required=False)), patch('ai_toolbox_cockpit.backends.vllm.amd.build_amd_server_cmd',return_value=command):
                plan=prepare_amd_launch('podman','example/image',Path('/prepared'),controls)
                plan.preflight()
                live.return_value=({key.replace('0-2','2-2'):value for key,value in LAYOUT.items()},'changed')
                with self.assertRaisesRegex(ValueError,'Detect local setup'):
                    plan.preflight()
                live.return_value=(None,'missing')
                with self.assertRaisesRegex(ValueError,'Detect local setup'):
                    prepare_amd_launch('podman','example/image',Path('/prepared'),controls)

    async def test_reopening_with_new_worker_preparation_clears_previous_automatic_head_address(self):
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            self.assertEqual(controls.values()['coordinator'],'192.0.2.10')
        save_backend_settings('vllm', {'amd_acquisition': {MODEL: {'rank': 1}}})
        app = SetupApp()
        async with app.run_test() as pilot:
            controls = await self.open_controls(app,pilot)
            self.assertEqual(controls.values()['role'],'worker')
            self.assertEqual(controls.values()['coordinator'],'')
