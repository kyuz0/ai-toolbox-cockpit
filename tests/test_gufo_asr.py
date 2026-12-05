import asyncio
import copy
from unittest.mock import patch

import pytest
from textual.widgets import Input, Label, TabbedContent

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.gufo.model_manager import get_model, get_download_commands, resolved_files
from ai_toolbox_cockpit.backends.gufo.server_runner import build_server_cmd
from ai_toolbox_cockpit.widgets import SearchableSelect

MODEL = "gufo-qwen3-asr-1-7b"


def bundle(root):
    model = copy.deepcopy(get_model(MODEL))
    for item in model["files"]:
        item["size_bytes"] = 2
        path = root / model["directory"] / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ok")
    return model


def test_asr_download_pins_both_shards_and_all_companions(tmp_path):
    model = get_model(MODEL)
    command, = get_download_commands(model, tmp_path)
    assert command[command.index("--revision") + 1] == "7278e1e70fe206f11671096ffdd38061171dd6e5"
    assert {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json", "preprocessor_config.json"} <= set(command)
    assert model["speech_device"] == "npu"
    assert model["context_size"] == 1024
    assert sum(item["size_bytes"] for item in model["files"]) == 4703114308


def test_asr_discovery_does_not_combine_incomplete_bundles(tmp_path):
    model = bundle(tmp_path / "a")
    bundle(tmp_path / "b")
    (tmp_path / "a" / model["directory"] / "config.json").unlink()
    (tmp_path / "b" / model["directory"] / "model-00001-of-00002.safetensors").unlink()
    with patch("ai_toolbox_cockpit.backends.gufo.model_manager.search_roots", return_value=(tmp_path / "a", tmp_path / "b")):
        assert any(path is None for path in resolved_files(model)["targets"].values())


@pytest.mark.parametrize("device", ["gpu", "npu"])
@pytest.mark.parametrize("engine", ["podman", "docker"])
def test_asr_command_uses_selected_device_and_preserves_context(tmp_path, device, engine):
    model = bundle(tmp_path)
    with patch("ai_toolbox_cockpit.backends.gufo.model_manager.search_roots", return_value=(tmp_path,)), patch("ai_toolbox_cockpit.backends.gufo.server_runner.get_model", return_value=model):
        command = build_server_cmd(engine=engine, image="example/gufo", platform_id="strix-halo", engine_args=["--device", "/dev/dri", "--device=/dev/kfd", "--group-add", "render"], model_id=MODEL, port=18082, speech_device=device, context_size=2048)
    assert command[command.index("--context") + 1] == "2048"
    assert command[command.index("--name") + 1] == "gufo-cockpit-asr-server"
    assert "asr" in command and "llm" not in command and "tts" not in command
    assert not {"--think", "--sessions", "--max-tokens", "--speculative", "--max-pending-per-client"} & set(command)
    assert ("--npu" in command) == (device == "npu")
    assert ("/dev/accel/accel0" in command) == (device == "npu")
    assert ("/dev/dri" in command) == (device == "gpu")
    assert ("--device=/dev/kfd" in command) == (device == "gpu")
    assert f"{tmp_path / model['directory']}:/models/speech:ro" in command


def test_asr_device_controls_download_and_saved_overrides():
    asyncio.run(_asr_ui())


async def _asr_ui():
    with patch("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed"), patch("ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update"), patch("ai_toolbox_cockpit.app.load_active_platform", return_value="strix-halo"), patch("ai_toolbox_cockpit.app.save_active_platform"), patch("ai_toolbox_cockpit.backends.gufo.server.get_backend_settings", return_value={"model_id": MODEL, "context": "2048", "speech_device": "npu", "port": "18082"}):
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(140, 60)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "gufo"
            await pilot.pause()
            app.query_one("#gufo-model", SearchableSelect).value = MODEL
            await pilot.pause()
            app.save_screenshot("gufo-asr-server.svg", path="/tmp")
            panel = app.query_one("#server-panel-gufo")
            assert app.query_one("#gufo-speech-device-row").display
            assert app.query_one("#gufo-speech-device", SearchableSelect).value == "npu"
            assert app.query_one("#gufo-context", Input).value == "2048"
            assert not app.query_one("#gufo-think-row").display
            assert not app.query_one("#gufo-max-tokens-field").display
            panel.refresh_model_inventory()
            await pilot.pause()
            assert app.query_one("#gufo-context", Input).value == "2048"
            assert app.query_one("#gufo-speech-device", SearchableSelect).value == "npu"
            with patch("ai_toolbox_cockpit.backends.gufo.server.build_server_cmd", return_value=["podman", "run", "--name", "gufo-cockpit-asr-server"]) as build:
                panel.start_pressed()
                assert build.call_args.kwargs["speech_device"] == "npu"
                assert build.call_args.kwargs["context_size"] == 2048
                assert panel._pending_settings["speech_device"] == "npu"
            app.pop_screen()
            app.query_one(TabbedContent).active = "tab-models"
            app.query_one("#model-backend-select", SearchableSelect).value = "gufo"
            await pilot.pause()
            app.query_one("#gufo-download-model", SearchableSelect).value = MODEL
            await pilot.pause()
            app.save_screenshot("gufo-asr-download.svg", path="/tmp")
            assert not app.query_one("#gufo-download-vision-row").display
            panel = app.query_one("#model-panel-gufo")
            panel.download_pressed()
            await pilot.pause()
            app.pop_screen()
            panel._confirm_download()
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            assert "7278e1e70fe206f11671096ffdd38061171dd6e5" in message
            assert "model-00002-of-00002.safetensors" in message
