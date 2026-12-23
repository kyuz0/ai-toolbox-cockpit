import asyncio
from dataclasses import replace
from unittest.mock import patch

import pytest
from textual.widgets import Input, TabbedContent

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.bline.model_manager import Bundle, profiles
from ai_toolbox_cockpit.backends.bline.server_runner import build_server_cmd
from ai_toolbox_cockpit.catalog import load_toolbox_catalog
from ai_toolbox_cockpit.views.engine_choices import engine_choices
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect


def test_bline_download_and_serve(tmp_path):
    catalog = load_toolbox_catalog()
    items = [t for t in catalog.platform_toolboxes("intel-b70") if t.backend == "bline"]
    assert len(items) == 1
    toolbox = items[0]
    assert toolbox.id == catalog.platform("intel-b70").defaults["bline"]
    assert toolbox.image == "docker.io/kyuz0/intel-b70-ai-toolboxes:bline-sycl"
    assert engine_choices(catalog, "intel-b70")["bline"].label == "B-Line"
    assert profiles()[0].id == "bline-nano"
    for model in profiles():
        for bundle in model.bundles:
            command = bundle.command(tmp_path)
            assert command[1:3] == ["download", bundle.repo]
            assert command[3:command.index("--revision")] == [name for name, _ in bundle.files]
            assert command[command.index("--revision") + 1] == bundle.revision
            assert command[command.index("--local-dir") + 1] == str(tmp_path / bundle.folder)
        small = replace(model, model=replace(model.model, files=(("main.safetensors", 1),)),
                        vision=replace(model.vision, files=(("vision.safetensors", 1),)) if model.vision else None,
                        draft=replace(model.draft, files=(("draft.safetensors", 1),)))
        args = dict(engine="podman", image=toolbox.image, platform_id="intel-b70",
                    engine_args=catalog.runtime_profiles[toolbox.runtime_profile].engine_args,
                    model=small, directory=tmp_path, port=8000, context=16777216)
        for path in list(small.incomplete(tmp_path)):
            with pytest.raises(ValueError, match="drafter"):
                build_server_cmd(**args)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")
        command = build_server_cmd(**args)
        assert "127.0.0.1:8000:8000" in command
        assert len([arg for arg in command if arg.endswith(":ro")]) == len(model.bundles)
        if model.id == "bline-nano":
            assert model.context == 327680 and model.kv == "fp16"
            assert command[command.index("--served-model-name") + 1] == "mistral-5-nano"
            assert command[command.index("--vision") + 1] == "1"
            assert "--vision-cpu" not in command
            assert command[command.index("--drafter") + 1] == "1"
            assert command[command.index("--drafter-model") + 1].endswith("/hf-dflash2-v2-step4000")
            assert command[command.index("--context") + 1] == "16777216"
            assert command[command.index("--tp") + 1] == "2"
        else:
            assert "XEN_DRAFTER=1" in command
            assert "XEN_SERVED_NAME=qwen4-35b-a3b" in command
            assert "XEN_CONTEXT=16777216" in command
            assert "DRAFTER=/models/Qwen4-35B-A3B-Dflash2" in command
        with pytest.raises(ValueError):
            build_server_cmd(**{**args, "context": 0})


@pytest.mark.parametrize("path", ["../main.safetensors", "/tmp/test.safetensors", "--flag", "a/../b"])
def test_invalid_path(path):
    with pytest.raises(ValueError):
        Bundle.parse(dict(repo="a/b", revision="a" * 40, files=[dict(path=path, size_bytes=1)]))


def test_bline_navigation(tmp_path, monkeypatch):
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
                    assert [v for _, v in select(key)._options].count("bline") == 1
                select("toolbox-backend-filter").value = "bline"
                await pilot.pause()
                table = app.query_one("#toolbox-catalog-table")
                table.focus()
                await pilot.press("enter")
                await pilot.pause()
                assert [key.value for key in table.rows].count("intel-b70-bline") == 1
                app.save_screenshot(str(tmp_path / "toolboxes.svg"))
                app.query_one(TabbedContent).active = "tab-servers"
                select("server-backend-select").value = "bline"
                await pilot.pause()
                assert select("bline-image").value == "intel-b70-bline"
                context = app.query_one("#bline-context", Input)
                assert context.value == "327680"
                assert app.query_one("#bline-port", Input).value == "8000"
                assert "mistral-5-nano" in str(app.query_one("#bline-api-model").render())
                app.save_screenshot(str(tmp_path / "server.svg"))
                context.value = "2000000"
                for item in profiles()[1:]:
                    select("bline-model").value = item.id
                    await pilot.pause()
                    assert context.value == str(item.context)
                    assert item.served_name in str(app.query_one("#bline-api-model").render())
                select("bline-model").value = "bline-nano"
                await pilot.pause()
                assert context.value == "2000000"
                app.query_one(TabbedContent).active = "tab-models"
                select("model-backend-select").value = "bline"
                await pilot.pause()
                assert select("bline-download-model").value == "bline-nano"
                app.query_one("#bline-models-dir", Input).value = str(tmp_path)
                app.save_screenshot(str(tmp_path / "models.svg"))
                await pilot.click("#bline-download")
                await pilot.pause()
                assert isinstance(app.screen, ConfirmModal)
                await pilot.press("escape")
    asyncio.run(check())
