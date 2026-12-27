"""Speech downloads and launch previews without starting a GPU server."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from textual.widgets import Input, TabbedContent, TextArea

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.llama_cpp.config import get_model_config
from ai_toolbox_cockpit.backends.llama_cpp.model_manager import scan_local_models
from ai_toolbox_cockpit.backends.llama_cpp.server import LlamaCppServerPanel
from ai_toolbox_cockpit.backends.llama_cpp.server_runner import build_server_cmd
from ai_toolbox_cockpit.widgets import SearchableSelect

ASR = "Qwen3-ASR-1.7B-Q8_0.gguf"
TTS = "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf"
IMAGE = "intel-b70-b70-llama-sycl"


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    def test_projector_required(self):
        for model in (ASR, TTS):
            for wrong in ("", "mmproj-other.gguf"):
                with self.assertRaisesRegex(ValueError, "audio projector"):
                    build_server_cmd("podman", "image", model, 4096, False, False, "",
                                     vision_projector_path=wrong)

    async def test_speech_downloads_and_server(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed"),
            patch("ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update"),
            patch("ai_toolbox_cockpit.app.available_update", return_value=None),
            patch("ai_toolbox_cockpit.app.load_active_platform", return_value="intel-b70"),
            patch("ai_toolbox_cockpit.app.save_active_platform"),
            patch("ai_toolbox_cockpit.backends.llama_cpp.server.detect_container_engines", return_value=[]),
            patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=Path(tmp)),
        ):
            root = Path(tmp)
            (root / "weights").mkdir()
            (root / "plain.gguf").touch()
            for model in (ASR, TTS):
                (root / "weights" / model).touch()
                (root / get_model_config(model)["audio_projector"]).touch()
            self.assertEqual(len(scan_local_models()), 3)
            app = AiToolboxCockpitApp()
            async with app.run_test(size=(140, 65)) as pilot:
                def select(name):
                    return app.query_one("#llama-" + name, SearchableSelect)

                app.query_one(TabbedContent).active = "tab-models"
                await pilot.pause()
                downloads = app.query_one("#model-panel-llama_cpp")
                self.assertEqual(select("download-scope").value, "tested")
                for model in (ASR, TTS):
                    cfg = get_model_config(model)
                    repo, audio = cfg["repo"], cfg["audio_projector"]
                    self.assertIn(repo, downloads._download_sources)
                    source = downloads._download_sources[repo]
                    files = source["download_bundles"][model]
                    downloads._show_quants(repo, [model], {model: sum(f["size_bytes"] for f in files)})
                    await pilot.pause()
                    self.assertEqual(downloads._download_quants, [model])
                    self.assertEqual(downloads._download_sizes[model], 1482388192 if model == TTS else 2520744608)
                    command = downloads._download_command(source, model)
                    self.assertIn(model, command)
                    self.assertIn(audio, command)
                    self.assertEqual(command[command.index("--revision") + 1], cfg["revision"])
                    app.pop_screen()
                    await pilot.pause()
                app.query_one(TabbedContent).active = "tab-servers"
                await pilot.pause()
                select("engine").set_options([("podman", "podman")])
                select("engine").value = "podman"
                select("image").value = IMAGE
                await pilot.pause()
                panel = app.query_one(LlamaCppServerPanel)
                for model, port, ctx, slots, alias in (
                    (TTS, "8092", "2048", "1", "qwen3-tts"),
                    (ASR, "8091", "8192", "2", "qwen3-asr"),
                ):
                    select("model").value = str(root / "weights" / model)
                    await pilot.pause()
                    self.assertEqual(select("allocation").value, "everyday")
                    select("allocation").value = "speech-pair"
                    await pilot.pause()
                    panel.start_pressed()
                    await pilot.pause()
                    full = panel._pending_command
                    self.assertEqual(full[full.index("--name") + 1], "llama-" + get_model_config(model)["server_mode"] + "-cockpit-server")
                    self.assertIn("ONEAPI_DEVICE_SELECTOR=level_zero:0,1", full)
                    self.assertIn('source /opt/intel/oneapi/setvars.sh >/dev/null; exec "$@"', full)
                    cmd = full[full.index("llama-server"):]
                    for flag, value in (("-a", alias), ("--port", port), ("-c", ctx), ("-np", slots),
                                        ("--device", "SYCL0,SYCL1" if model == TTS else "SYCL1")):
                        self.assertEqual(cmd[cmd.index(flag) + 1], value)
                    self.assertNotIn("--jinja", cmd)
                    self.assertEqual(cmd[cmd.index("--mmproj") + 1], "/models/" + get_model_config(model)["audio_projector"])
                    if model == TTS:
                        self.assertIn("--no-mmproj-offload", cmd)
                        self.assertEqual(cmd[cmd.index("-ub") + 1], "128")
                        self.assertEqual(cmd[cmd.index("-ts") + 1], "45,55")
                    else:
                        self.assertEqual(cmd[cmd.index("--mmproj-device") + 1], "SYCL0")
                    app.pop_screen()
                    await pilot.pause()
                    app.query_one("#llama-context", Input).value = "131072"
                    panel.refresh_models()
                    await pilot.pause()
                    panel.start_pressed()
                    self.assertIn("131072", panel._pending_command)
                    self.assertIn("--device", panel._pending_command[panel._pending_command.index("llama-server"):])
                    app.pop_screen()
                    await pilot.pause()
                select("model").value = str(root / "plain.gguf")
                await pilot.pause()
                self.assertEqual(select("projector").value, "")
                self.assertEqual(app.query_one("#llama-port", Input).value, "8080")
                self.assertEqual(app.query_one("#llama-extra-args", TextArea).text, "--jinja")
