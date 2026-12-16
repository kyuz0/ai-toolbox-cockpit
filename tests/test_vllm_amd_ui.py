from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Input, Label

from ai_toolbox_cockpit.backends.vllm.amd_server import AmdPairControls
from ai_toolbox_cockpit.settings import get_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect
from ai_toolbox_cockpit.backends.vllm.server import VllmServerPanel
from types import SimpleNamespace
from contextlib import nullcontext


class ControlsApp(App):
    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield AmdPairControls(id="controls")


class ServerApp(App):
    def __init__(self):
        super().__init__()
        self.toolbox_catalog = SimpleNamespace(toolboxes={
            "native": SimpleNamespace(image="localhost/vllm-amd:qualified", backend_config={
                "engine_selector": {"id": "vllm-amd"}, "supported_model_ids": ["vllm-amd-deepseek41-flash1017-native"]}),
            "generic": SimpleNamespace(image="example/vllm:latest", backend_config={}),
        })

    def compose(self):
        yield VllmServerPanel()


class AmdParentPanelTests(IsolatedAsyncioTestCase):
    async def test_native_preview_context_and_owned_launch_bypass_generic_paths(self):
        import tempfile
        from pathlib import Path
        from ai_toolbox_cockpit.widgets import CockpitCheckbox, ConfirmModal
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}), patch.object(VllmServerPanel, "on_mount"):
            app = ServerApp()
            async with app.run_test(size=(120, 50)) as pilot:
                panel = app.query_one(VllmServerPanel)
                panel._policy_by_id = {"vllm-amd-deepseek41-flash1017-native": {"id": "vllm-amd-deepseek41-flash1017-native", "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "requires_local_model": True}}
                for selector, values in (("#vllm-engine", [("Podman", "podman")]), ("#vllm-image", [("Native", "native"), ("Generic", "generic")])):
                    widget = panel.query_one(selector, SearchableSelect)
                    widget.set_options(values)
                    widget.value = values[0][1]
                await pilot.pause()
                controls = panel.query_one(AmdPairControls)
                self.assertTrue(controls.display)
                self.assertFalse(panel.query_one("#vllm-standard-limits").display)
                self.assertFalse(panel.query_one("#vllm-standard-speculation").display)
                # An old generic model event may arrive during the engine switch.
                panel._apply_model_policy('vllm-meta-llama-meta-llama-3-1-8b-instruct')
                self.assertEqual(controls.model_id, 'vllm-amd-deepseek41-flash1017-native')
                model_select = panel.query_one('#vllm-model', SearchableSelect)
                with patch.object(panel, '_apply_model_policy') as policy:
                    panel.model_changed(SearchableSelect.Changed('obsolete-model', model_select))
                    policy.assert_not_called()
                controls.query_one("#vllm-amd-context", Input).value = "2097152"
                panel._apply_model_policy("vllm-amd-deepseek41-flash1017-native")
                self.assertEqual(controls.query_one("#vllm-amd-context", Input).value, "2097152")
                for key, value in {"coordinator": "192.0.2.10", "local_address": "192.0.2.10", "control_interface": "eth0", "layout": "/layout.json", "cache": "/cache"}.items():
                    controls.query_one("#vllm-amd-" + key, Input).value = value
                panel.query_one("#vllm-local-model", Input).value = "/prepared"
                # A stale generic cache-reset selection must not affect this engine.
                panel.query_one("#vllm-reset-caches", CockpitCheckbox).value = True
                devices = tuple(f'/dev/tbstream{i}' for i in range(4))
                argv = ["podman", "run", *[arg for device in devices for arg in ('--device', device)], "--max-model-len", "2097152"]
                with patch("ai_toolbox_cockpit.backends.vllm.amd.usb4_devices", return_value=devices), patch("ai_toolbox_cockpit.backends.vllm.amd_readiness.validate_amd_node") as node, patch("ai_toolbox_cockpit.backends.vllm.amd_readiness.validate_amd_checkpoint") as checkpoint, patch("ai_toolbox_cockpit.backends.vllm.amd.build_amd_server_cmd", return_value=argv) as build, patch("ai_toolbox_cockpit.backends.vllm.server.checkpoint_ready", side_effect=AssertionError("generic readiness")), patch("ai_toolbox_cockpit.backends.vllm.server.run_amd_server") as run, patch.object(app, "suspend", return_value=nullcontext()):
                    panel._prepare_start()
                    await pilot.pause()
                    self.assertIsInstance(app.screen, ConfirmModal)
                    self.assertIn("2097152", app.screen.message)
                    self.assertNotIn("\\n", app.screen.message)
                    self.assertEqual(build.call_args.kwargs["options"].context, 2097152)
                    self.assertEqual(build.call_args.kwargs["model_directory"], Path("/prepared"))
                    panel._start_confirmed(True)
                    run.assert_called_once()
                    run.call_args.kwargs["preflight"]()
                    self.assertEqual(node.call_count, 2)
                    self.assertEqual(checkpoint.call_count, 2)
                    await app.pop_screen()
                panel.query_one("#vllm-image", SearchableSelect).value = "generic"
                await pilot.pause()
                self.assertFalse(controls.display)
                self.assertTrue(panel.query_one("#vllm-standard-limits").display)
                panel.query_one("#vllm-local-model", Input).value = ""
                panel.query_one("#vllm-custom-model", Input).value = "example/model"
                panel._prepare_start()
                await pilot.pause()
                from ai_toolbox_cockpit.widgets import HfTokenModal
                self.assertIsInstance(app.screen, HfTokenModal)
                self.assertIsNone(panel._pending_amd)
                app.screen.dismiss(None)
                await pilot.pause()


class AmdControlTests(IsolatedAsyncioTestCase):
    async def test_context_above_native_survives_refresh_and_restart(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}):
            app = ControlsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                controls = app.query_one(AmdPairControls)
                controls.select_model("vllm-amd-deepseek41-flash1017-native")
                await pilot.pause()
                controls.query_one("#vllm-amd-context", Input).value = "2097152"
                await pilot.pause()
                controls.select_model("vllm-amd-deepseek41-flash1017-native")
                self.assertEqual(controls.query_one("#vllm-amd-context", Input).value, "2097152")
                saved = get_backend_settings("vllm")["amd_nodes"]["vllm-amd-deepseek41-flash1017-native"]
                self.assertEqual(saved["context"], "2097152")
            app = ControlsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                controls = app.query_one(AmdPairControls)
                controls.select_model("vllm-amd-deepseek41-flash1017-native")
                await pilot.pause()
                self.assertEqual(controls.query_one("#vllm-amd-context", Input).value, "2097152")

    async def test_qfn_tested_context_default_and_saved_override_reach_command(self):
        import tempfile
        import json
        from pathlib import Path
        from ai_toolbox_cockpit.backends.vllm.amd import build_amd_server_cmd
        from ai_toolbox_cockpit.backends.vllm.amd_profiles import runtime_profile
        self.assertEqual(runtime_profile("qwen38")["args"][runtime_profile("qwen38")["args"].index("--max-model-len")+1], "131072")
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}):
            layout_path=Path(config)/"layout.json"
            layout_path.write_text(json.dumps({f"1-{2+i//2}.0/{i%2}":{"device":f"/dev/tbstream{i}","openable":True} for i in range(4)}))
            for restarted in (False, True):
                app=ControlsApp()
                async with app.run_test(size=(110,50)) as pilot:
                    controls=app.query_one(AmdPairControls)
                    controls.select_model("vllm-amd-qwen38-flash-next-fp8")
                    await pilot.pause()
                    self.assertEqual(controls.values()["context"], "4194304" if restarted else "262144")
                    for key,value in {"context":"4194304","coordinator":"192.0.2.10","local_address":"192.0.2.10","control_interface":"eth0"}.items():
                        controls.query_one("#vllm-amd-"+key,Input).value=value
                    await pilot.pause()
                    controls.select_model("vllm-amd-qwen38-flash-next-fp8")
                    argv=build_amd_server_cmd(engine="podman",image="localhost/test:qualified",model_directory=Path("/data/main"),cache_directory=Path("/cache"),layout=layout_path,options=controls.options())
                    self.assertEqual(argv[argv.index("--max-model-len")+1],"4194304")

    async def test_deepseek_image_override_survives_refresh_and_restart(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME":config}):
            for restarted in (False,True):
                app=ControlsApp()
                async with app.run_test(size=(110,50)) as pilot:
                    controls=app.query_one(AmdPairControls)
                    controls.select_model("vllm-amd-deepseek41-flash1017-native")
                    await pilot.pause()
                    field=controls.query_one("#vllm-amd-image_limit",Input)
                    self.assertTrue(field.parent.display)
                    self.assertEqual(field.value,"0" if restarted else "128")
                    field.value="0"
                    await pilot.pause()
                    controls.select_model("vllm-amd-deepseek41-flash1017-native")
                    self.assertEqual(controls.values()["image_limit"],"0")

    async def test_qfn_image_control_preserves_explicit_text_only(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}):
            for restarted in (False, True):
                app=ControlsApp()
                async with app.run_test(size=(110,50)) as pilot:
                    controls=app.query_one(AmdPairControls)
                    controls.select_model("vllm-amd-qwen38-flash-next-fp8")
                    await pilot.pause()
                    field=controls.query_one("#vllm-amd-image_limit",Input)
                    self.assertTrue(field.parent.display)
                    self.assertEqual(field.value,"0" if restarted else "32")
                    field.value="0"
                    await pilot.pause()
                    controls.select_model("vllm-amd-qwen38-flash-next-fp8")
                    self.assertEqual(controls.values()["image_limit"],"0")
                    controls.select_model("vllm-amd-glm53-reap25-mlx4")
                    await pilot.pause()
                    self.assertFalse(field.parent.display)

    async def test_cache_usage_setting_survives_model_refresh_and_restart(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}):
            for restarted in (False, True):
                app = ControlsApp()
                async with app.run_test(size=(110, 50)) as pilot:
                    controls = app.query_one(AmdPairControls)
                    controls.select_model("vllm-amd-qwen38-flash-next-fp8")
                    await pilot.pause()
                    field = controls.query_one("#vllm-amd-prompt_token_details", SearchableSelect)
                    self.assertEqual(field.value, "on" if restarted else "off")
                    field.value = "on"
                    await pilot.pause()
                    controls.select_model("vllm-amd-qwen38-flash-next-fp8")
                    self.assertEqual(controls.values()["prompt_token_details"], "on")
                    self.assertIn("Report cache usage", str(controls.query_one("#vllm-amd-prompt_token_details-label", Label).render()))

    async def test_modes_and_roles_keep_visible_labels(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}):
            app = ControlsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                controls = app.query_one(AmdPairControls)
                controls.select_model("vllm-amd-deepseek41-flash1017-native")
                await pilot.pause()
                self.assertIn("Speculative decoding", str(controls.query_one("#vllm-amd-speculation-label", Label).render()))
                self.assertIn("Concurrent requests", str(controls.query_one("#vllm-amd-concurrent_requests-label", Label).render()))
                self.assertEqual(controls.query_one("#vllm-amd-speculation", SearchableSelect).value, "dspark")
                self.assertFalse(controls.query_one("#vllm-amd-draft_tokens", Input).disabled)
                controls.query_one("#vllm-amd-speculation", SearchableSelect).value = "baseline"
                await pilot.pause()
                self.assertTrue(controls.query_one("#vllm-amd-draft_tokens", Input).disabled)
                controls.query_one("#vllm-amd-speculation", SearchableSelect).value = "dspark"
                controls.query_one("#vllm-amd-role", SearchableSelect).value = "worker"
                await pilot.pause()
                self.assertFalse(controls.query_one("#vllm-amd-draft_tokens", Input).disabled)
                self.assertTrue(controls.query_one("#vllm-amd-api_port", Input).disabled)

    async def test_saved_controls_reach_typed_options_without_context_ceiling(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config}):
            app = ControlsApp()
            async with app.run_test(size=(100, 40)) as pilot:
                controls = app.query_one(AmdPairControls)
                controls.select_model("vllm-amd-deepseek41-flash1017-native")
                values = {"coordinator": "192.0.2.10", "local_address": "192.0.2.10",
                          "control_interface": "eth0", "context": "4194304"}
                for name, value in values.items():
                    controls.query_one("#vllm-amd-" + name, Input).value = value
                await pilot.pause()
                self.assertEqual(controls.options().context, 4194304)
                controls.query_one("#vllm-amd-context", Input).value = "1e6"
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    controls.options()


class AmdCatalogueUiTests(IsolatedAsyncioTestCase):
    async def test_named_engine_worker_acquisition_survives_restart(self):
        import tempfile
        from ai_toolbox_cockpit.app import AiToolboxCockpitApp
        from ai_toolbox_cockpit.backends.vllm.amd_discovery import LocalSetup, LanAddress
        from textual.widgets import TabbedContent, Button
        from ai_toolbox_cockpit.backends.vllm.models import VllmModelPanel
        layout={f'{i//2}-2.0/data{i%2}': {'device': f'/dev/tbstream{i}', 'openable': True} for i in range(4)}
        setup=LocalSetup((LanAddress('eth0','192.0.2.11'),),layout,'Local USB4: 2 links, 4 accessible streams detected.')
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", {"XDG_CONFIG_HOME": root}), patch("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed"), patch("ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update"), patch("ai_toolbox_cockpit.app.available_update", return_value=None), patch("ai_toolbox_cockpit.backends.ds4.server.scan_local_models", return_value=[]), patch('ai_toolbox_cockpit.backends.vllm.amd_server.discover_local_setup',return_value=setup):
            for restart in (False, True):
                app = AiToolboxCockpitApp()
                size = (80, 24) if restart else (100, 40)
                async with app.run_test(size=size) as pilot:
                    app.query_one("#platform-select", SearchableSelect).value = "strix-halo"
                    await pilot.pause()
                    view = app.query_one("#toolboxes-view")
                    view.collapsed_channels.discard("experimental")
                    view.refresh_rows()
                    rows = app.query_one("#toolbox-catalog-table").rows
                    self.assertEqual([key.value for key in rows if key.value.startswith("strix-vllm-amd")],
                                     ["strix-vllm-amd-usb4"])
                    for selector in ("#model-backend-select", "#server-backend-select"):
                        choices = app.query_one(selector, SearchableSelect)._options
                        self.assertEqual([(label, value) for label, value in choices if value.startswith("vllm-amd")],
                                         [("vLLM-AMD USB4", "vllm-amd")])
                    app.query_one(TabbedContent).active = "tab-models"
                    app.query_one("#model-backend-select", SearchableSelect).value = "vllm-amd"
                    await pilot.pause()
                    panel = app.query_one(VllmModelPanel)
                    self.assertEqual([item["id"] for item in panel.engine_entries()], ["vllm-amd-deepseek41-flash1214-native", "vllm-amd-deepseek41-flash1017-native", "vllm-amd-glm53-reap25-mlx4", "vllm-amd-glm53-reap25-dspark-bf16", "vllm-amd-qwen38-flash-next-fp8", "vllm-amd-glm53-flash-nvfp4"])
                    self.assertEqual(panel.selected_artifact()["id"], "vllm-amd-deepseek41-flash1214-native")
                    panel.query_one("#vllm-download-artifact", SearchableSelect).value = "vllm-amd-deepseek41-flash1017-native"
                    await pilot.pause()
                    self.assertEqual(str(panel.query_one("#vllm-prepare", Button).label), "Prepare checkpoint")
                    role = panel.query_one("#vllm-download-amd-role", SearchableSelect)
                    if not restart:
                        role.value = "1"
                        await pilot.pause()
                    self.assertEqual(role.value, "1")
                    selected, rank, _ = panel._amd_acquisition(panel.selected_artifact())
                    self.assertEqual(rank, 1)
                    self.assertEqual(len(selected["download"]["files"]), 5)
                    app.query_one(TabbedContent).active = "tab-servers"
                    app.query_one("#server-backend-select", SearchableSelect).value = "vllm-amd"
                    await pilot.pause()
                    server = app.query_one(VllmServerPanel)
                    self.assertEqual(server.query_one("#vllm-model", SearchableSelect).value, "vllm-amd-deepseek41-flash1214-native")
                    server.query_one("#vllm-model", SearchableSelect).value = "vllm-amd-deepseek41-flash1017-native"
                    await pilot.pause()
                    self.assertTrue(server.query_one(AmdPairControls).display)
                    self.assertEqual(server.query_one("#vllm-amd-role", SearchableSelect).value, "worker")
                    self.assertEqual(server.query_one("#vllm-model", SearchableSelect).value, "vllm-amd-deepseek41-flash1017-native")
                    app.set_focus(None)
                    server.query_one(VerticalScroll).scroll_home(animate=False)
                    await pilot.pause()
                    self.assertTrue(app.has_class('compact-amd-server'))
                    self.assertFalse(app.query_one('#title-banner').display)
                    fields = [server.query_one(selector).region for selector in (
                        '#vllm-engine', '#vllm-model', '#vllm-local-model', '#vllm-amd-role',
                        '#vllm-amd-context', '#vllm-amd-concurrent_requests', '#vllm-amd-speculation',
                    )]
                    for previous, current in zip(fields, fields[1:]):
                        self.assertEqual(current.x, previous.x)
                        self.assertGreaterEqual(current.y - previous.bottom, 1)
                    viewport = server.query_one(VerticalScroll)
                    start = server.query_one('#vllm-start', Button)
                    viewport.scroll_end(animate=False)
                    await pilot.pause()
                    self.assertTrue(viewport.content_region.contains_region(start.region))
                    app.query_one(TabbedContent).active='tab-models'
                    await pilot.pause()
                    self.assertFalse(app.has_class('compact-amd-server'))
                    self.assertEqual(app.query_one('#title-banner').display, not app.has_class('short-terminal'))


class AmdCompactUiTests(IsolatedAsyncioTestCase):
    async def test_worker_baseline_ignores_disabled_fields_and_preserves_values(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict('os.environ', {'XDG_CONFIG_HOME': config}):
            app = ControlsApp()
            async with app.run_test(size=(80, 24)) as pilot:
                controls = app.query_one(AmdPairControls)
                controls.select_model('vllm-amd-deepseek41-flash1017-native')
                for key, value in {'coordinator':'192.0.2.10','local_address':'192.0.2.11','control_interface':'eth0','api_host':'invalid','api_port':'invalid','draft_tokens':'invalid','kv_cache_gib':'7.3125','context':'2097152'}.items():
                    controls.query_one('#vllm-amd-'+key, Input).value = value
                controls.query_one('#vllm-amd-role', SearchableSelect).value = 'worker'
                controls.query_one('#vllm-amd-speculation', SearchableSelect).value = 'baseline'
                await pilot.pause()
                options = controls.options()
                self.assertEqual(options.context, 2097152)
                self.assertEqual(options.kv_cache_bytes, 7851737088)
                self.assertFalse(controls.query_one('#vllm-amd-draft_tokens-row').display)
                self.assertEqual(controls.values()['api_port'], 'invalid')
                self.assertEqual(controls.values()['draft_tokens'], 'invalid')
                controls.query_one('#vllm-amd-speculation', SearchableSelect).value = 'dspark'
                await pilot.pause()
                with self.assertRaisesRegex(ValueError, 'Draft tokens'):
                    controls.options()

    async def test_invalid_advanced_input_opens_its_group(self):
        import tempfile
        from textual.widgets import Collapsible
        with tempfile.TemporaryDirectory() as config, patch.dict('os.environ', {'XDG_CONFIG_HOME': config}):
            app = ControlsApp()
            async with app.run_test(size=(80,24)) as pilot:
                controls=app.query_one(AmdPairControls)
                controls.select_model('vllm-amd-deepseek41-flash1017-native')
                controls.query_one('#vllm-amd-api_port',Input).value='bad'
                self.assertTrue(controls.query_one('#vllm-amd-advanced',Collapsible).collapsed)
                with self.assertRaisesRegex(ValueError,'API port'):
                    controls.options()
                await pilot.pause()
                self.assertFalse(controls.query_one('#vllm-amd-advanced',Collapsible).collapsed)
                self.assertEqual(app.focused,controls.query_one('#vllm-amd-api_port'))
                controls.query_one('#vllm-amd-advanced',Collapsible).collapsed=True
                controls.query_one('#vllm-amd-api_port',Input).value='70000'
                with self.assertRaisesRegex(ValueError,'API port.*65535'):
                    controls.options()
                await pilot.pause()
                self.assertFalse(controls.query_one('#vllm-amd-advanced',Collapsible).collapsed)
                controls.query_one('#vllm-amd-layout',Input).value='/layout.json'
                controls.query_one('#vllm-amd-cache',Input).value=''
                controls.query_one('#vllm-amd-advanced',Collapsible).collapsed=True
                with self.assertRaisesRegex(ValueError,'runtime cache directory'):
                    controls.paths()
                await pilot.pause()
                self.assertFalse(controls.query_one('#vllm-amd-advanced',Collapsible).collapsed)

    async def test_compact_confirmation_actions_fit_with_long_command_at_80x24(self):
        from ai_toolbox_cockpit.app import AiToolboxCockpitApp
        from ai_toolbox_cockpit.backends.vllm.amd_server import AmdLaunchConfirmModal
        from textual.widgets import Button,Collapsible
        class ModalApp(App):
            CSS=AiToolboxCockpitApp.CSS
        app=ModalApp()
        result=[]
        async with app.run_test(size=(80,24)) as pilot:
            modal=AmdLaunchConfirmModal('Start API node?\nCoordinator 192.0.2.10:29500\nContext 262144 · Concurrent requests 2\nSpeculative decoding: DSpark (4 draft tokens)',copy_text='podman run '+('--long-option abcdefghijklmnopqrstuvwxyz '*80))
            app.push_screen(modal,result.append)
            await pilot.pause()
            for expanded in (False,True):
                modal.query_one(Collapsible).collapsed=not expanded
                await pilot.pause()
                for selector in ('#btn_yes','#btn_copy','#btn_no'):
                    region=modal.query_one(selector,Button).region
                    self.assertGreater(region.width,0)
                    self.assertGreaterEqual(region.x,0)
                    self.assertLessEqual(region.right,80)
                    self.assertGreaterEqual(region.y,0)
                    self.assertLessEqual(region.bottom,24)
            await pilot.press('escape')
            await pilot.pause()
            self.assertEqual(result,[False])

class AmdSelectedProfileTests(IsolatedAsyncioTestCase):
    async def test_model_changes_use_own_defaults_preserve_overrides_and_show_supported_mode(self):
        import tempfile
        with tempfile.TemporaryDirectory() as config, patch.dict('os.environ', {'XDG_CONFIG_HOME': config}):
            app=ControlsApp()
            async with app.run_test(size=(100,40)) as pilot:
                controls=app.query_one(AmdPairControls)
                for model_id,profile,mode,count,context in (
                    ('vllm-amd-deepseek41-flash1017-native','ds41','dspark',4,262144),
                    ('vllm-amd-glm53-reap25-mlx4','glm53reap','dspark',8,65536),
                    ('vllm-amd-qwen38-flash-next-fp8','qwen38','mtp',5,262144),
                    ('vllm-amd-glm53-flash-nvfp4','glm53','mtp',5,1048576),
                ):
                    controls.select_model(model_id)
                    for key,value in {'coordinator':'192.0.2.10','local_address':'192.0.2.10','control_interface':'eth0'}.items():
                        controls.query_one('#vllm-amd-'+key,Input).value=value
                    await pilot.pause()
                    selected=controls.options()
                    self.assertEqual((selected.profile_id,selected.speculation,selected.draft_tokens,selected.context),(profile,mode,count,context))
                    self.assertEqual(controls.query_one('#vllm-amd-draft_directory-row').display,profile=='glm53reap')
                    self.assertEqual(controls.query_one('#vllm-amd-engram_source-row').display,profile=='ds41')
                    controls.query_one('#vllm-amd-context',Input).value='4194304'
                    await pilot.pause()
                controls.select_model('vllm-amd-glm53-flash-nvfp4')
                await pilot.pause()
                self.assertEqual(controls.options().context,4194304)
                controls.select_model('vllm-amd-glm53-reap25-mlx4')
                await pilot.pause()
                self.assertEqual(controls.options().context,4194304)
                controls.query_one('#vllm-amd-speculation',SearchableSelect).value='baseline'
                await pilot.pause()
                self.assertFalse(controls.query_one('#vllm-amd-draft_directory-row').display)
                self.assertFalse(controls.query_one('#vllm-amd-draft_tokens-row').display)


class DeepSeek1214ServerTests(IsolatedAsyncioTestCase):
    async def test_installed_worker_uses_real_catalogue_and_preserves_context(self):
        import tempfile
        from pathlib import Path
        from ai_toolbox_cockpit.catalog.loader import load_model_catalog, load_toolbox_catalog
        from ai_toolbox_cockpit.backends.vllm.amd_1214 import MODEL

        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"XDG_CONFIG_HOME": config, "HOME": config}), patch.object(VllmServerPanel, "on_mount"):
            app = ServerApp()
            app.toolbox_catalog = load_toolbox_catalog()
            box = "strix-vllm-amd-usb4"
            entry, = (e for e in load_model_catalog().backends["vllm"].entries if e["id"] == MODEL)
            path = Path(entry["download"]["directory"]).expanduser() / "rank1"
            path.mkdir(parents=True)
            (path / "strix_shard.json").write_text('{"rank": 1}')
            async with app.run_test(size=(105, 44)) as pilot:
                panel = app.query_one(VllmServerPanel)
                panel._policy_by_id = {MODEL: entry}
                for selector, values in (("#vllm-engine", [("Podman", "podman")]), ("#vllm-image", [("vLLM-AMD USB4", box)])):
                    widget = panel.query_one(selector, SearchableSelect)
                    widget.set_options(values)
                    widget.value = values[0][1]
                await pilot.pause()
                panel._apply_model_policy(MODEL)
                controls = panel.query_one(AmdPairControls)
                self.assertTrue(controls.display)
                self.assertEqual(panel.query_one("#vllm-local-model", Input).value, str(path))
                for key, value in (("role", "worker"), ("speculation", "dspark"), ("prompt_token_details", "on")):
                    self.assertEqual(controls.query_one("#vllm-amd-" + key, SearchableSelect).value, value)
                context = controls.query_one("#vllm-amd-context", Input)
                self.assertEqual(context.value, entry["ctx"])
                self.assertEqual(context.value, "1048576")
                self.assertEqual(float(controls.query_one("#vllm-amd-kv_cache_gib", Input).value), 3)
                context.value = "2097152"
                panel._apply_model_policy(MODEL)
                self.assertEqual(context.value, "2097152")
