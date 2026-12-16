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
from ai_toolbox_cockpit.backends.loom.server_runner import build_server_cmd, effective_image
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
    loom = tools.toolboxes["strix-halo-loom-rocm-10-0"]
    assert loom.backend == "loom"
    assert loom.channel == loom.maturity == "stable"
    assert set(loom.features.values()) == {"supported"}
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
                app.query_one("#loom-model", SearchableSelect).value = "loom-qwen4-35b-a3b-q4km"
                await pilot.pause()
                assert app.query_one("#loom-speculation", SearchableSelect).value == "mtp"
                assert app.query_one("#loom-draft-tokens", Input).value == "3"
                assert "Text + images" in str(app.query_one("#loom-vision").render())
                app.query_one("#loom-speculation", SearchableSelect).value = "disabled"
                panel.refresh_model_inventory(); await pilot.pause()
                assert app.query_one("#loom-speculation", SearchableSelect).value == "disabled"
                assert app.query_one("#loom-context", Input).value == "4194304"
                app.query_one("#loom-model", SearchableSelect).value = "loom-qwen4-35b-a3b-q4km-188cdd6e"
                await pilot.pause()
                assert app.query_one("#loom-speculation", SearchableSelect).value == "mtp"
                assert app.query_one("#loom-draft-tokens", Input).value == "2"
                assert app.query_one("#loom-pool-backing", SearchableSelect).value == "elastic"
                assert app.query_one("#loom-context", Input).placeholder == "1048576"
                assert "581b8e99" in str(app.query_one("#loom-image-ref").render())
                panel.query_one(VerticalScroll).scroll_end(animate=False)
                await pilot.pause()
                assert app.query_one("#loom-start", Button).region.bottom <= app.size.height
                app.save_screenshot(filename="loom-server.svg", path="/tmp/loom-cockpit-ui")
                app.query_one(TabbedContent).active = "tab-models"
                app.query_one("#model-backend-select", SearchableSelect).value = "loom"
                await pilot.pause()
                assert "loom-qwen4-35b-a3b-q4km" in {v for _, v in app.query_one("#loom-download-model", SearchableSelect)._options}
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


def test_qwen4_author_package_and_default_mtp3(tmp_path):
    bundle = copy.deepcopy(manager.get_bundle("loom-qwen4-35b-a3b-q4km"))
    assert bundle["vision"] is True
    assert len(bundle["files"]) == 18
    assert {f["source"]["revision"] for f in bundle["files"]} == {"6c7babeb14c4bfebce51378b4c9342c3cc344891", "900d704785a9c33062361bf7d773655f99d30fe6"}
    for f in bundle["files"]:
        f["size_bytes"] = 4
        target = tmp_path / bundle["directory"] / f["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test")
    with patch("ai_toolbox_cockpit.backends.loom.server_runner.get_bundle", return_value=bundle):
        kwargs = dict(engine="podman", image="own/loom:tested", engine_args=[], platform_id="strix-halo", model_id=bundle["id"], models_dir=tmp_path)
        cmd = build_server_cmd(**kwargs, context_size=4194304)
        assert cmd[cmd.index("--pool-backing") + 1] == "fixed"
        assert "--active-completion" in cmd
        custom = build_server_cmd(**kwargs, pool_backing="elastic", active_completion=False)
        assert custom[custom.index("--pool-backing") + 1] == "elastic"
        assert "--active-completion" not in custom
        assert cmd[cmd.index("--model-name") + 1] == "Qwen4-35B-A3B"
        assert cmd[cmd.index("--preset") + 1] == "chat"
        assert cmd[cmd.index("--rows") + 1] == "4"
        assert cmd[cmd.index("--speculation") + 1] == "mtp"
        assert cmd[cmd.index("--draft-tokens") + 1] == "3"
        assert cmd[cmd.index("--context") + 1] == "4194304"
        disabled = build_server_cmd(**kwargs, speculation="disabled")
        assert "--draft-tokens" not in disabled
        with pytest.raises(ValueError):
            build_server_cmd(**kwargs, speculation="dspark")


def test_qwen4_image_pin_does_not_replace_an_explicit_custom_image():
    model = manager.get_bundle("loom-qwen4-35b-a3b-q4km")
    assert effective_image(model["image_pin"]["toolbox_image"], model) == model["image_pin"]["image"]
    assert effective_image("example/custom:testing", model) == "example/custom:testing"


def test_current_qwen4_budget_and_isolated_defaults(tmp_path):
    model = copy.deepcopy(manager.get_bundle("loom-qwen4-35b-a3b-q4km-188cdd6e"))
    assert model["context_size"] == 1048576
    assert model["draft_tokens"] == 2
    assert model["pool_backing"] == "elastic"
    assert model["memory_bytes"] == 83000000000
    assert model["vision"]
    assert any(f["source"]["revision"] == "06c1bf24df22f0045948928730f4ac8169a81f30" and f["size_bytes"] == 2006806176 for f in model["files"])
    for f in model["files"]:
        f["size_bytes"] = 4
        path = tmp_path / model["directory"] / f["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    with patch("ai_toolbox_cockpit.backends.loom.server_runner.get_bundle", return_value=model):
        kwargs = dict(engine="podman", image="own/loom:tested", engine_args=[], platform_id="strix-halo", model_id=model["id"], models_dir=tmp_path)
        cmd = build_server_cmd(**kwargs)
        assert cmd[cmd.index("--memory-bytes") + 1] == "83000000000"
        assert cmd[cmd.index("--draft-tokens") + 1] == "2"
        assert cmd[cmd.index("--pool-backing") + 1] == "elastic"
        assert cmd[cmd.index("--context") + 1] == "1048576"
        custom = build_server_cmd(**kwargs, memory_bytes=84000000000, context_size=4194304, pool_backing="fixed")
        assert custom[custom.index("--memory-bytes") + 1] == "84000000000"
        assert custom[custom.index("--context") + 1] == "4194304"
        with pytest.raises(ValueError):
            build_server_cmd(**kwargs, memory_bytes=0)


def test_ciru_masterclass_default_profile_and_complete_pinned_download(tmp_path):
    bundle = manager.get_bundle("loom-qwen4-35b-a3b-ciru-masterclass-6afb5820")
    assert bundle["vision"] is True
    assert len(bundle["files"]) == 159
    assert {f["source"]["revision"] for f in bundle["files"]} == {"6afb5820bab98345ab5a0db69c84ff0c073388b3"}
    with patch("ai_toolbox_cockpit.backends.loom.server_runner.incomplete_files", return_value=[]):
        command = build_server_cmd(engine="podman", image="docker.io/kyuz0/amd-strix-halo-toolboxes:rocm-10.0-loom", engine_args=[],
                                   platform_id="strix-halo", model_id=bundle["id"], models_dir=tmp_path)
        larger = build_server_cmd(engine="podman", image="docker.io/kyuz0/amd-strix-halo-toolboxes:rocm-10.0-loom", engine_args=[],
                                  platform_id="strix-halo", model_id=bundle["id"], models_dir=tmp_path, context_size=4194304)
    for flag, value in [("--context", "1048576"), ("--speculation", "mtp"), ("--draft-tokens", "3"),
                        ("--rows", "8"), ("--memory-bytes", "110000000000"), ("--pool-backing", "elastic"),
                        ("--preset", "vision-mtp-1m-c8")]:
        assert command[command.index(flag) + 1] == value
    assert larger[larger.index("--context") + 1] == "4194304"
