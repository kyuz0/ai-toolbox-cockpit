import asyncio
from copy import deepcopy
from unittest.mock import patch

import pytest
from textual.widgets import Input, TabbedContent

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.xestrata.model_manager import Profile, profiles
from ai_toolbox_cockpit.backends.xestrata.server_runner import build_server_cmd
from ai_toolbox_cockpit.catalog import load_toolbox_catalog, load_model_catalog
from ai_toolbox_cockpit.views.engine_choices import engine_choices
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect


def test_image_bundle_and_server(tmp_path):
    catalog = load_toolbox_catalog()
    toolbox, = [t for t in catalog.platform_toolboxes("intel-b70") if t.backend == "xestrata"]
    assert toolbox.id == catalog.platform("intel-b70").defaults["xestrata"]
    assert toolbox.image == "docker.io/kyuz0/intel-b70-ai-toolboxes:xestrata-sycl"
    assert engine_choices(catalog, "intel-b70")["xestrata"].label == "XeStrata"
    model, = profiles()
    assert model.size == 18184919696
    assert len(model.bundles) == 3
    args = dict(engine="podman", image=toolbox.image, platform_id="intel-b70",
                engine_args=catalog.runtime_profiles[toolbox.runtime_profile].engine_args,
                model=model, directory=tmp_path, port=8093, gpu=0)
    root = tmp_path / "qwen-image-2.1-turbo"
    for bundle in model.bundles:
        cmd = bundle.command(tmp_path)
        assert cmd[1:3] == ["download", bundle.repo]
        assert cmd[3:cmd.index("--revision")] == [p for p, _ in bundle.files]
        assert cmd[cmd.index("--revision") + 1] == bundle.revision
        assert cmd[cmd.index("--local-dir") + 1] == str(root)
        for name, size in bundle.files:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                stream.truncate(size - 1)
                with pytest.raises(ValueError, match="Download"):
                    build_server_cmd(**args)
                stream.truncate(size)
    command = build_server_cmd(**args)
    assert f"{root}:/models/{model.id}:ro" in command
    assert command[-6:] == [toolbox.image, "xestrata-images", "--models", "/models", "--port", "8093"]
    assert "/dev/dri" in command and "ONEAPI_DEVICE_SELECTOR=level_zero:0" in command
    assert "keep-groups" in command and "--userns=keep-id" in command
    for change in (dict(gpu=-1), dict(port=65536), dict(platform_id="amd")):
        with pytest.raises(ValueError):
            build_server_cmd(**{**args, **change})


def test_invalid_sources():
    entry, = load_model_catalog().backends["xestrata"].entries
    for change in (dict(revision="main"), dict(files=[]), dict(files=[dict(path="../x", size_bytes=1)])):
        bad = deepcopy(entry)
        bad["sources"][0].update(change)
        with pytest.raises(ValueError):
            Profile.from_entry(bad)


def test_xestrata_navigation(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    async def check():
        with (
            patch("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed"),
            patch("ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update"),
            patch("ai_toolbox_cockpit.app.available_update", return_value=None),
            patch("ai_toolbox_cockpit.backends.ds4.server.scan_local_models", return_value=[]),
        ):
            app = AiToolboxCockpitApp()
            async with app.run_test(size=(140, 52)) as pilot:
                def select(key):
                    return app.query_one("#" + key, SearchableSelect)
                select("platform-select").value = "intel-b70"
                await pilot.pause()
                for key in ("toolbox-backend-filter", "server-backend-select", "model-backend-select"):
                    assert [v for _, v in select(key)._options].count("xestrata") == 1
                select("toolbox-backend-filter").value = "xestrata"
                await pilot.pause()
                table = app.query_one("#toolbox-catalog-table")
                table.focus()
                await pilot.press("enter")
                await pilot.pause()
                assert [key.value for key in table.rows].count("intel-b70-xestrata") == 1
                app.save_screenshot(str(tmp_path / "toolboxes.svg"))
                app.query_one(TabbedContent).active = "tab-servers"
                await pilot.pause()
                select("server-backend-select").value = "xestrata"
                await pilot.pause()
                assert select("xestrata-image").value == "intel-b70-xestrata"
                assert app.query_one("#xestrata-port", Input).value == "8093"
                assert app.query_one("#xestrata-gpu", Input).value == "0"
                assert select("xestrata-model").value == "qwen-image-2.1-turbo"
                app.save_screenshot(str(tmp_path / "server.svg"))
                app.query_one(TabbedContent).active = "tab-models"
                await pilot.pause()
                select("model-backend-select").value = "xestrata"
                await pilot.pause()
                assert select("xestrata-download-model").value == "qwen-image-2.1-turbo"
                app.query_one("#xestrata-models-dir", Input).value = str(tmp_path)
                app.save_screenshot(str(tmp_path / "models.svg"))
                await pilot.click("#xestrata-download")
                await pilot.pause()
                assert isinstance(app.screen, ConfirmModal)
                await pilot.click("#btn_no")
    asyncio.run(check())
