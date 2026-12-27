"""Download pinned repositories for a XeStrata profile."""
from pathlib import Path
import shlex
import subprocess

from textual import on
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendModelPanel
from ai_toolbox_cockpit.huggingface import huggingface_environment
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.storage import disk_space_text
from ai_toolbox_cockpit.widgets import ConfirmModal, HfTokenModal, SearchableSelect
from .model_manager import Profile, models_dir


class XeStrataModelPanel(BackendModelPanel):
    backend_label = "XeStrata Models"
    DEFAULT_CSS = "XeStrataModelPanel .inline-label { width: 23; margin-right: 1; }"

    def compose(self):
        with VerticalScroll():
            yield Static("Download the image model, text encoder, vision projector and VAE for Intel B70.", classes="panel-copy")
            with Horizontal(classes="inline-row"):
                yield Label("Model / quantization", id="xestrata-download-model-label", classes="inline-label")
                yield SearchableSelect("Select model", id="xestrata-download-model")
            with Horizontal(classes="inline-row"):
                yield Label("Models directory", id="xestrata-models-dir-label", classes="inline-label")
                yield Input(value=str(models_dir()), id="xestrata-models-dir")
                yield Button("Save Path", id="xestrata-save-path")
            yield Static("", id="xestrata-state", classes="panel-copy")
            yield Static("", id="xestrata-space", classes="storage-copy")
            with Horizontal(classes="inline-row"):
                yield Button("Download / Repair", id="xestrata-download", variant="success")
                yield Button("Scan Local", id="xestrata-scan")

    def on_mount(self):
        self.items = {e["id"]: Profile.from_entry(e) for e in self.catalog.entries}
        control = self.query_one("#xestrata-download-model", SearchableSelect)
        control.set_options([(p.name, p.id) for p in self.items.values()])
        control.value = next(iter(self.items), "")
        self.refresh_inventory()

    def selection(self):
        path = self.query_one("#xestrata-models-dir", Input).value.strip()
        item = self.items.get(self.query_one("#xestrata-download-model", SearchableSelect).value)
        if not path or not item:
            raise ValueError("Select a model and enter a models directory")
        return item, Path(path).expanduser().resolve()

    @on(SearchableSelect.Changed, "#xestrata-download-model")
    @on(Input.Changed, "#xestrata-models-dir")
    def refresh_inventory(self):
        if not self.is_mounted or not hasattr(self, "items"):
            return
        state = self.query_one("#xestrata-state", Static)
        try:
            item, root = self.selection()
            missing = len(list(item.incomplete(root)))
            status = f"{missing} missing or incomplete files" if missing else "Ready"
            state.update(f"{status} · Image generation and editing · {item.size / 2**30:.2f} GiB total")
            self.query_one("#xestrata-space", Static).update(disk_space_text(root))
        except (OSError, ValueError) as error:
            state.update(str(error))

    @on(Button.Pressed, "#xestrata-save-path")
    def save(self):
        try:
            _, root = self.selection()
            root.mkdir(parents=True, exist_ok=True)
            if not save_backend_settings("xestrata", {"models_dir": str(root)}):
                raise OSError("Cannot save models directory")
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")
            return False
        self.scan()
        return True

    @on(Button.Pressed, "#xestrata-scan")
    def scan(self):
        self.refresh_inventory()
        self.app.refresh_server_model_inventory("xestrata")

    @on(Button.Pressed, "#xestrata-download")
    def download(self):
        try:
            item, root = self.selection()
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")
            return
        self.commands = [bundle.command(root) for bundle in item.bundles]
        sources = "\n".join(f"{b.repo}\n{b.revision}" for b in item.bundles)
        message = f"Download {item.name}?\n{sources}\n{item.size / 2**30:.2f} GiB to {root}"
        copy = " && ".join(map(shlex.join, self.commands))
        self.app.push_screen(ConfirmModal(message, yes_text="Download", copy_text=copy), self.confirmed)

    def confirmed(self, ok):
        if ok:
            self.app.push_screen(HfTokenModal(), self.run_download)

    def run_download(self, token):
        if token is None or not self.save():
            return
        with self.app.suspend():
            try:
                env = huggingface_environment(token)
                for command in self.commands:
                    subprocess.run(command, env=env, check=True)
            except (OSError, subprocess.SubprocessError) as error:
                pause_after_failure(f"XeStrata download failed. {error}")
            except KeyboardInterrupt:
                pass
        self.scan()
