import asyncio
import copy
from pathlib import Path
from unittest.mock import patch

import pytest
from textual.widgets import Input, Label, TabbedContent
from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.gufo.model_manager import get_model, get_download_commands, resolved_files
from ai_toolbox_cockpit.backends.gufo.server_runner import build_server_cmd
from ai_toolbox_cockpit.widgets import SearchableSelect

MODEL = "gufo-qwen3-tts-voicedesign-npu"

def bundle(tmp_path):
    model = copy.deepcopy(get_model(MODEL))
    for f in model["files"]:
        f["size_bytes"] = 2
        p = tmp_path / model["directory"] / f["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
    return model

def test_complete_speech_bundle_and_pinned_download(tmp_path):
    model = bundle(tmp_path)
    with patch("ai_toolbox_cockpit.backends.gufo.model_manager.search_roots", return_value=(tmp_path,)):
        files = resolved_files(model)
        assert all(files["targets"].values())
        commands = get_download_commands(model, tmp_path, missing_only=True)
        assert commands == []
        commands = get_download_commands(model, tmp_path)
    command = commands[0]
    assert command[command.index("--revision")+1] == "5ecdb67327fd37bb2e042aab12ff7391903235d3"
    assert "speech_tokenizer/model.safetensors" in command
    assert len(command[3:command.index("--revision")]) == 11

def test_speech_discovery_cannot_mix_tokenizers_or_bundles(tmp_path):
    model = bundle(tmp_path / "a")
    bundle(tmp_path / "b")
    (tmp_path / "a" / model["directory"] / "speech_tokenizer/model.safetensors").unlink()
    (tmp_path / "b" / model["directory"] / "model.safetensors").unlink()
    with patch("ai_toolbox_cockpit.backends.gufo.model_manager.search_roots",
               return_value=(tmp_path/"a", tmp_path/"b")):
        assert any(p is None for p in resolved_files(model)["targets"].values())

@pytest.mark.parametrize("engine", ["podman", "docker"])
def test_speech_command_has_npu_only_nested_mount_and_unlimited_context_override(tmp_path, engine):
    model = bundle(tmp_path)
    with patch("ai_toolbox_cockpit.backends.gufo.model_manager.search_roots", return_value=(tmp_path,)), patch(
        "ai_toolbox_cockpit.backends.gufo.server_runner.get_model", return_value=model
    ):
        command = build_server_cmd(engine=engine, image="example/gufo", platform_id="strix-halo",
            engine_args=["--device", "/dev/dri", "--device=/dev/kfd", "--group-add", "render"],
            model_id=MODEL, context_size=2097152, port=18081)
    assert command[command.index("--model")+1] == "/models/speech"
    assert command[command.index("--context")+1] == "2097152"
    assert "--npu" in command and "/dev/accel/accel0" in command
    assert "/dev/dri" not in command and "--device=/dev/kfd" not in command
    assert command[command.index("--name")+1] == "gufo-cockpit-tts-server"
    assert "tts" in command and "llm" not in command and "--think" not in command
    assert "--max-tokens" not in command
    assert f"{tmp_path / model['directory']}:/models/speech:ro" in command

@pytest.mark.parametrize("extra", ["--npu", "--npu=false"])
def test_speech_device_cannot_be_overridden_in_extra_args(extra):
    from ai_toolbox_cockpit.backends.gufo.server_runner import _extra_arguments
    with pytest.raises(ValueError, match="dedicated Gufo control"):
        _extra_arguments(extra)

def test_speech_selection_controls_and_context_survive_refresh(tmp_path):
    asyncio.run(_speech_ui(tmp_path))

async def _speech_ui(tmp_path):
    with patch("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed"), patch(
        "ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update"
    ), patch("ai_toolbox_cockpit.app.load_active_platform", return_value="strix-halo"), patch(
        "ai_toolbox_cockpit.app.save_active_platform"
    ):
        app=AiToolboxCockpitApp()
        async with app.run_test(size=(140,60)) as pilot:
            app.query_one("#server-backend-select", SearchableSelect).value="gufo"
            await pilot.pause()
            app.query_one("#gufo-model", SearchableSelect).value=MODEL
            await pilot.pause()
            assert app.query_one("#gufo-port", Input).value=="18081"
            assert not app.query_one("#gufo-think-row").display
            assert not app.query_one("#gufo-max-tokens-field").display
            assert app.query_one("#gufo-speech-info").display
            app.query_one("#gufo-context",Input).value="2097152"
            panel=app.query_one("#server-panel-gufo")
            panel.refresh_model_inventory()
            await pilot.pause()
            assert app.query_one("#gufo-context",Input).value=="2097152"
            with patch("ai_toolbox_cockpit.backends.gufo.server.build_server_cmd",return_value=["podman","run","--name","gufo-cockpit-tts-server"]) as build:
                panel.start_pressed()
                assert build.call_args.kwargs["speculation_mode"]=="baseline"
                assert not build.call_args.kwargs["vision_enabled"]
                assert build.call_args.kwargs["context_size"]==2097152
            app.pop_screen()
            app.query_one("#gufo-model",SearchableSelect).value="gufo-qwen38-27b-ud-q4-k-xl"
            await pilot.pause()
            assert app.query_one("#gufo-think-row").display


def test_speech_download_confirmation_uses_complete_pinned_bundle():
    asyncio.run(_speech_download_ui())

async def _speech_download_ui():
    with patch("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed"), patch(
        "ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update"
    ), patch("ai_toolbox_cockpit.app.load_active_platform", return_value="strix-halo"), patch(
        "ai_toolbox_cockpit.app.save_active_platform"
    ):
        app=AiToolboxCockpitApp()
        async with app.run_test(size=(140,60)) as pilot:
            app.query_one(TabbedContent).active="tab-models"
            app.query_one("#model-backend-select",SearchableSelect).value="gufo"
            await pilot.pause()
            app.query_one("#gufo-download-model",SearchableSelect).value=MODEL
            await pilot.pause()
            assert not app.query_one("#gufo-download-vision-row").display
            panel=app.query_one("#model-panel-gufo")
            panel._hf_token="test-token"
            panel.download_pressed()
            await pilot.pause()
            app.pop_screen()
            panel._confirm_download()
            await pilot.pause()
            message=str(app.screen.query_one("#confirm_message",Label).render())
            assert "speech_tokenizer/model.safetensors" in message
            assert "5ecdb67327fd37bb2e042aab12ff7391903235d3" in message
            assert "mtp-" not in message
            app.pop_screen()
