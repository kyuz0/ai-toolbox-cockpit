"""Standalone Loom catalogue, download layout and serving contracts."""
from contextlib import ExitStack
import copy
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import pytest
from textual.widgets import Button, Input, TabbedContent
from textual.containers import VerticalScroll
from ai_toolbox_cockpit.backends.loom import model_manager as manager
from ai_toolbox_cockpit.backends.loom.server_runner import build_server_cmd
from ai_toolbox_cockpit.catalog import load_model_catalog, load_toolbox_catalog
from ai_toolbox_cockpit.widgets import SearchableSelect


def fixture(tmp_path):
    bundle = copy.deepcopy(manager.load_bundles()[0])
    for f in bundle["files"]:
        f["size_bytes"] = 4
        target = tmp_path / bundle["directory"] / f["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"GGUF" if target.suffix == ".gguf" else b"test")
    return bundle


def test_catalogue_maps_standalone_loom_separately_from_hrx_llama():
    tools = load_toolbox_catalog()
    assert tools.toolboxes["strix-halo-loom-rocm-10-0"].backend == "loom"
    assert tools.toolboxes["strix-halo-llama-hrx-staging"].backend == "llama_cpp"
    model = load_model_catalog().backends["loom"].entries[0]
    manager.LoomModel.from_entry(model)
    repos = {f["source"]["repo"] for f in model["files"]}
    assert repos == {"loom-fun/unsloth-Inkling-2-Mini-loom", "unsloth/Inkling-2-Mini-GGUF"}


@pytest.mark.parametrize("context", [1048576, 1048577, 4194304])
@pytest.mark.parametrize("mode", ["disabled", "dspark"])
def test_context_overrides_and_native_modes_reach_command_unchanged(tmp_path, context, mode):
    bundle = fixture(tmp_path)
    with patch("ai_toolbox_cockpit.backends.loom.server_runner.get_bundle", return_value=bundle):
        cmd = build_server_cmd(engine="podman", image="example/loom:tag", engine_args=[],
                               platform_id="strix-halo", model_id=bundle["id"], models_dir=tmp_path,
                               context_size=context, speculation=mode)
    assert cmd[cmd.index("--context") + 1] == str(context)
    assert cmd[cmd.index("--speculation") + 1] == mode
    assert cmd[cmd.index("--pool-backing") + 1] == "elastic"
    assert "loom-server" in cmd
    assert str(tmp_path) + ":/models:ro" in cmd


def test_downloads_preserve_each_repository_layout_and_reuse_existing_weights(tmp_path):
    bundle = fixture(tmp_path)
    weights = next(f for f in bundle["files"] if f["path"].endswith(".gguf"))
    target = tmp_path / bundle["directory"] / weights["path"]
    target.unlink()
    shared = tmp_path / "existing" / target.name
    shared.parent.mkdir(); shared.write_bytes(b"GGUF")
    manager.reuse_local_weights(bundle, tmp_path)
    assert target.is_symlink() and target.resolve() == shared
    assert manager.incomplete_files(bundle, tmp_path) == []
    program = next(f for f in bundle["files"] if f["path"].endswith("program/llm.loom"))
    (tmp_path / bundle["directory"] / program["path"]).unlink()
    commands = manager.get_download_commands(bundle, tmp_path)
    assert len(commands) == 1 and "program/llm.loom" in commands[0]
    assert Path(commands[0][-1]) == tmp_path / bundle["directory"] / "package"


def test_model_manifest_rejects_paths_outside_package():
    bundle = copy.deepcopy(manager.load_bundles()[0])
    bundle["files"][0]["path"] = "../escape"
    with pytest.raises(ValueError): manager.LoomModel.from_entry(bundle)


class LoomUITests(IsolatedAsyncioTestCase):
    async def test_native_controls_and_saved_large_context_survive_refresh(self):
        from ai_toolbox_cockpit.app import AiToolboxCockpitApp
        from ai_toolbox_cockpit.settings import save_backend_settings
        Path("/tmp/loom-cockpit-ui").mkdir(exist_ok=True)
        save_backend_settings("loom", {"context": "4194304", "speculation": "disabled"})
        with ExitStack() as stack:
            for name, value in [
                ("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed", None),
                ("ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update", None),
                ("ai_toolbox_cockpit.app.available_update", None),
                ("ai_toolbox_cockpit.app.load_active_platform", "strix-halo"),
                ("ai_toolbox_cockpit.app.save_active_platform", None),
                ("ai_toolbox_cockpit.backends.llama_cpp.server.scan_local_models", [])]:
                stack.enter_context(patch(name, return_value=value))
            app = AiToolboxCockpitApp()
            async with app.run_test(size=(150, 55)) as pilot:
                app.query_one(TabbedContent).active = "tab-servers"
                app.query_one("#server-backend-select", SearchableSelect).value = "loom"
                await pilot.pause()
                panel = app.query_one("#server-panel-loom")
                assert app.query_one("#loom-context", Input).value == "4194304"
                panel.refresh_model_inventory(); await pilot.pause()
                assert app.query_one("#loom-context", Input).value == "4194304"
                assert app.query_one("#loom-speculation", SearchableSelect).value == "disabled"
                assert {v for _,v in app.query_one("#loom-speculation", SearchableSelect)._options} == {"disabled", "dspark"}
                panel.query_one(VerticalScroll).scroll_end(animate=False)
                await pilot.pause()
                assert app.query_one("#loom-start", Button).region.bottom <= app.size.height
                app.save_screenshot(filename="loom-server.svg", path="/tmp/loom-cockpit-ui")
                app.query_one(TabbedContent).active = "tab-models"
                app.query_one("#model-backend-select", SearchableSelect).value = "loom"
                await pilot.pause()
                assert len(app.query_one("#loom-download-model", SearchableSelect)._options) == 1
                app.save_screenshot(filename="loom-models.svg", path="/tmp/loom-cockpit-ui")


def test_repair_never_writes_through_an_external_package_directory(tmp_path):
    bundle = copy.deepcopy(manager.load_bundles()[0])
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    (tmp_path / bundle["directory"]).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="inside the models directory"):
        manager.get_download_commands(bundle, tmp_path)
    with pytest.raises(ValueError, match="inside the models directory"):
        manager.reuse_local_weights(bundle, tmp_path)
