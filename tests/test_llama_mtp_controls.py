"""Explicit decoding and context choices survive inventory/profile refreshes."""
import asyncio
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.app import App
from textual.widgets import Input, TextArea

from ai_toolbox_cockpit.backends.llama_cpp.config import get_model_config
from ai_toolbox_cockpit.backends.llama_cpp.server import LlamaCppServerPanel
from ai_toolbox_cockpit.catalog import load_toolbox_catalog
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect


@pytest.mark.parametrize("saved", [None, "baseline", "mtp"])
def test_mtp_and_large_context_survive_inventory_and_profile_refresh(tmp_path, saved):
    target = tmp_path / "Example-Q4-00001-of-00002.gguf"
    target.touch()
    config = {"id": "example", "repo": "example/Example-GGUF", "name": "Example",
              "mtp": {"supported": True, "default_draft_n": 2, "default_np": 1},
              "server_defaults": {"context_size": 1048576}}
    if saved:
        save_backend_settings("llama_cpp", {"model_path": str(target), "context": "16777216",
                                            "mtp_mode": saved, "mtp_draft_tokens": "3"})

    class TestApp(App):
        active_platform_id = "strix-halo"
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield LlamaCppServerPanel(id="server")

    async def check():
        with patch("ai_toolbox_cockpit.backends.llama_cpp.server.scan_local_models", return_value=[{"name": target.name, "path": str(target)}]), patch("ai_toolbox_cockpit.backends.llama_cpp.server.get_model_config", return_value=config), patch("ai_toolbox_cockpit.backends.llama_cpp.server.detect_container_engines", return_value=[SimpleNamespace(value="podman")]):
            app = TestApp()
            async with app.run_test(size=(140, 65)) as pilot:
                await pilot.pause()
                panel = app.query_one("#server", LlamaCppServerPanel)
                mode = app.query_one("#llama-mtp-mode", SearchableSelect)
                assert mode.value == (saved or "mtp")
                if saved:
                    assert app.query_one("#llama-context", Input).value == "16777216"
                    assert app.query_one("#llama-mtp-draft", Input).value == "3"
                panel._apply_selected_launch_profile()
                await pilot.pause()
                mode.value = "baseline"
                app.query_one("#llama-context", Input).value = "16777216"
                app.query_one("#llama-mtp-draft", Input).value = "4"
                await pilot.pause()
                panel.refresh_model_inventory()
                await pilot.pause()
                # Same-profile refresh must not replace an unsaved user choice.
                with patch.object(panel, "_refresh_toolbox_guidance"), patch.object(panel, "_select_recommended_model_for_toolbox", return_value=False), patch("ai_toolbox_cockpit.backends.llama_cpp.server.get_recommended_use", return_value={"model_id": "example"}):
                    panel._apply_selected_launch_profile()
                await pilot.pause()
                assert mode.value == "baseline"
                assert app.query_one("#llama-context", Input).value == "16777216"
                assert app.query_one("#llama-mtp-draft", Input).value == "4"
                assert "--spec-type" not in app.query_one("#llama-extra-args", TextArea).text
                mode.value = "mtp"
                await pilot.pause()
                assert "--spec-draft-n-max 4" in app.query_one("#llama-extra-args", TextArea).text
                if saved is None and os.environ.get("COCKPIT_SCREENSHOTS_DIR"):
                    app.save_screenshot("llama-mtp-controls.svg", os.environ["COCKPIT_SCREENSHOTS_DIR"])
    asyncio.run(check())


def test_restricted_quant_entries_cannot_match_another_quant_or_group():
    entries = [{"id": "q4", "repo": "example/Example-GGUF", "match_filename_patterns": ["Example-Q4-*-of-*.gguf"]},
               {"id": "q8", "repo": "example/Example-GGUF", "match_filename_patterns": ["Example-Q8-*-of-*.gguf"]}]
    with patch("ai_toolbox_cockpit.backends.llama_cpp.config.load_models", return_value=entries):
        assert get_model_config("/models/Example-GGUF/Q4/Example-Q4-00001-of-00002.gguf")["id"] == "q4"
        assert get_model_config("/models/Example-GGUF/Q8/Example-Q8-*-of-*.gguf")["id"] == "q8"
        assert get_model_config("/models/Example-GGUF/Q6/Example-Q6-*-of-*.gguf") is None


def test_engram_selection_survives_scan_and_reaches_actual_command(tmp_path):
    from ai_toolbox_cockpit.backends.llama_cpp.server_runner import build_server_cmd
    root = tmp_path / "models"
    quant = root / "Example-GGUF/Q4"
    tables = root / "Example-GGUF/engram"
    quant.mkdir(parents=True)
    tables.mkdir()
    target = quant / "Example-Q4-00001-of-00002.gguf"
    target.write_bytes(b"main")
    first = tables / "table-a.gguf_file"
    second = tables / "table-b.gguf_file"
    first.write_bytes(b"table")
    second.write_bytes(b"table")
    config = {"id": "example-engram", "repo": "example/Example-GGUF", "name": "Example",
              "mtp": {"supported": True, "default_draft_n": 2, "default_np": 1},
              "engram": {"required": True, "patterns": ["table-*.gguf_file"], "size_bytes": 5,
                         "replaceable_last_shards": ["Example-Q4-00002-of-00002.gguf"]}}

    class TestApp(App):
        active_platform_id = "strix-halo"
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield LlamaCppServerPanel(id="server")

    async def check():
        with patch("ai_toolbox_cockpit.backends.llama_cpp.server.scan_local_models", return_value=[{"name": target.name, "path": str(target)}]), patch("ai_toolbox_cockpit.backends.llama_cpp.server.get_model_config", return_value=config), patch("ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config", return_value=config), patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=root), patch("ai_toolbox_cockpit.backends.llama_cpp.server.detect_container_engines", return_value=[SimpleNamespace(value="podman")]):
            app = TestApp()
            async with app.run_test(size=(140, 85)) as pilot:
                await pilot.pause()
                panel = app.query_one("#server", LlamaCppServerPanel)
                select = app.query_one("#llama-engram-model", SearchableSelect)
                assert select.value == str(first)
                assert app.query_one("#llama-engram-zone").display
                select.value = str(second)
                app.query_one("#llama-mtp-mode", SearchableSelect).value = "baseline"
                app.query_one("#llama-context", Input).value = "16777216"
                await pilot.pause()
                panel.refresh_model_inventory()
                await pilot.pause()
                assert select.value == str(second)
                assert app.query_one("#llama-context", Input).value == "16777216"
                with patch("ai_toolbox_cockpit.backends.llama_cpp.server.build_server_cmd", wraps=build_server_cmd) as build, patch.object(app, "push_screen"):
                    panel.start_pressed()
                assert build.call_args.kwargs["engram_model_path"] == str(second)
                command = panel._pending_command
                assert command[command.index("--ple") + 1] == "/run/cockpit/engram/" + second.name
                assert f"{second}:/run/cockpit/engram/{second.name}:ro" in command
                assert command[command.index("-c") + 1] == "16777216"
                assert "--spec-type" not in command
                if os.environ.get("COCKPIT_SCREENSHOTS_DIR"):
                    app.save_screenshot("llama-engram-controls.svg", os.environ["COCKPIT_SCREENSHOTS_DIR"])
    asyncio.run(check())
