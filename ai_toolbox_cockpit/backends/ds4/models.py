"""DS4 exact-file model manager."""

import shlex
import subprocess

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendModelPanel
from ai_toolbox_cockpit.huggingface import (
    HubTokenChoice,
    huggingface_environment,
)
from ai_toolbox_cockpit.storage import (
    disk_space_for_path,
    disk_space_text,
    download_space_note,
)
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from ai_toolbox_cockpit.widgets import ConfirmModal, HfTokenModal, SearchableSelect

from .config import TQ2_PRIORITY, recommendation_priority
from .model_manager import (
    get_download_cmd,
    get_models_dir,
    is_model_downloaded,
    save_models_dir,
    scan_local_models,
)


class Ds4ModelPanel(BackendModelPanel):
    backend_label = "DwarfStar (ds4) Models"

    def __init__(self, catalog, **kwargs) -> None:
        super().__init__(catalog, **kwargs)
        self._default_download = ""
        self._pending_repo = ""
        self._pending_filename = ""
        self._pending_revision = ""
        self._hf_token: HubTokenChoice = ""
        self._download_sizes: dict[str, int] = {}
        self._download_revisions: dict[str, str] = {}

    def compose(self) -> ComposeResult:
        yield Static("", id="ds4-download-guide", classes="panel-copy")
        with Vertical(classes="model-zone"):
            yield Label("Curated DwarfStar (ds4) artifacts", classes="zone-title")
            with Horizontal(classes="inline-row"):
                yield Label("Artifact", id="ds4-download-model-label", classes="inline-label")
                yield SearchableSelect("Search DwarfStar (ds4) model files", id="ds4-download-model")
                yield Button("Download", id="ds4-download", variant="success")
        with Vertical(classes="model-zone"):
            yield Label("Local DwarfStar (ds4) directory", classes="zone-title")
            with Horizontal(classes="inline-row"):
                yield Label("Directory", id="ds4-models-dir-label", classes="inline-label")
                yield Input(value=str(get_models_dir()), id="ds4-models-dir")
                yield Button("Save Path", id="ds4-save-models-dir")
                yield Button("Scan Local", id="ds4-models-scan", variant="primary")
            yield Static("", id="ds4-disk-space", classes="storage-copy")
            yield DataTable(id="ds4-local-models", cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        entries = [entry for entry in self.catalog.entries if entry.get("filename")]
        self._download_sizes = {
            f"{entry.get('repo', self.catalog.config.get('default_repo', ''))}::{entry['filename']}":
            int(float(entry["size_gb"]) * 1_000_000_000)
            for entry in entries
            if entry.get("size_gb")
        }
        self._download_revisions = {
            f"{entry.get('repo', self.catalog.config.get('default_repo', ''))}::{entry['filename']}":
            str(entry.get("revision", ""))
            for entry in entries
        }
        self.set_platform(self.app.active_platform_id)
        table = self.query_one("#ds4-local-models", DataTable)
        table.add_columns("Filename", "Path")
        self.refresh_local_models()

    def set_platform(self, platform_id: str) -> None:
        guide = self.query_one("#ds4-download-guide", Static)
        if platform_id == "strix-halo":
            guide.update(
                "On 192 GB Strix Halo, prefer TQ2/TQ2_5 for DeepSeek 1214 and NemoChonk Flash or Nano. "
                "In DwarfStar tests, TQ2 had lower perplexity and matched MXFP4 predictions more often "
                "than older two-bit files. TQ2 can be slower. Older GGUFs still work. "
                "For higher precision on Nano, choose MXFP4."
            )
        else:
            guide.update(
                "DwarfStar (ds4) consumes exact curated GGUF artifacts. "
                "Downloads use the repository and filename declared in the catalog."
            )
        select = self.query_one("#ds4-download-model", SearchableSelect)
        promoted = []
        options = []
        preferred = ""
        for entry in self.catalog.entries:
            priority = recommendation_priority(entry, platform_id)
            key = f"{entry['repo']}::{entry['filename']}"
            label = f"{entry['name']} — {entry['size_gb']} GB"
            if priority == TQ2_PRIORITY:
                name, _, quant = entry["name"].partition(" — ")
                quant = quant.removesuffix(" (192 GB, resident)")
                label = f"{quant} · {name} · Recommended · {entry['size_gb']:.1f} GB"
                promoted.append((label, key))
            else:
                options.append((label, key))
                if priority and not preferred:
                    preferred = key
        if promoted:
            promoted.sort(key=lambda option: option[1])
            preferred = promoted[0][1]
        previous = select.value
        select.set_options(promoted + options)
        select.value = preferred if not previous or previous == self._default_download else previous
        self._default_download = preferred

    def refresh_local_models(self) -> None:
        table = self.query_one("#ds4-local-models", DataTable)
        table.clear()
        for model in scan_local_models():
            table.add_row(model["name"], model["path"], key=model["path"])
        self.query_one("#ds4-disk-space", Static).update(
            disk_space_text(get_models_dir())
        )

    def refresh_all_model_controls(self) -> None:
        self.refresh_local_models()
        self.app.refresh_server_model_inventory("ds4")

    def refresh_inventory(self) -> None:
        self.refresh_local_models()

    @on(Button.Pressed, "#ds4-save-models-dir")
    def save_path_pressed(self) -> None:
        value = self.query_one("#ds4-models-dir", Input).value.strip()
        if value and save_models_dir(value):
            self.refresh_all_model_controls()
            self.notify("DwarfStar (ds4) model directory saved.")
        else:
            self.notify("Could not create or save that directory.", severity="error")

    @on(Button.Pressed, "#ds4-models-scan")
    def scan_pressed(self) -> None:
        self.refresh_all_model_controls()

    @on(Button.Pressed, "#ds4-download")
    def download_pressed(self) -> None:
        value = self.query_one("#ds4-download-model", SearchableSelect).value
        if "::" not in value:
            self.notify("Select a curated DwarfStar (ds4) artifact.", severity="warning")
            return
        repo, filename = value.split("::", 1)
        self._pending_repo, self._pending_filename = repo, filename
        self._pending_revision = self._download_revisions.get(value, "")
        self.app.push_screen(HfTokenModal(), self._hf_token_received)

    def _hf_token_received(self, choice: HubTokenChoice | None) -> None:
        if choice is None:
            return
        self._hf_token = choice
        self._confirm_download()

    def _confirm_download(self) -> None:
        repo, filename = self._pending_repo, self._pending_filename
        installed = is_model_downloaded(filename)
        space = disk_space_for_path(get_models_dir())
        required = self._download_sizes.get(f"{repo}::{filename}")
        capacity_note = download_space_note(
            required,
            space.free if space else None,
        )
        prompt = (
            f"{filename} appears to be installed. Download it again?"
            if installed
            else f"Download {repo} / {filename}?"
        )
        if capacity_note:
            prompt = f"{prompt}\n\n{capacity_note}"
        command = shlex.join(get_download_cmd(repo, filename, self._pending_revision))
        self.app.push_screen(
            ConfirmModal(
                f"{prompt}\n\n{command}",
                yes_text="Download Again" if installed else "Download",
                copy_text=command,
            ),
            self._download_confirmed,
        )

    def _download_confirmed(self, confirmed: bool) -> None:
        if confirmed:
            self._download_model()

    def _download_model(self) -> None:
        command = get_download_cmd(
            self._pending_repo, self._pending_filename, self._pending_revision
        )
        download_error: OSError | subprocess.SubprocessError | None = None
        with self.app.suspend():
            try:
                print(f"Downloading {self._pending_repo} / {self._pending_filename}…")
                subprocess.run(
                    command,
                    env=huggingface_environment(self._hf_token),
                    check=True,
                )
            except (OSError, subprocess.SubprocessError) as error:
                download_error = error
                pause_after_failure(
                    f"DwarfStar (ds4) model download failed: {error}"
                )
        if download_error is not None:
            self.notify(
                f"DwarfStar (ds4) model download failed: {download_error}",
                severity="error",
                timeout=8,
            )
        else:
            self.refresh_all_model_controls()
            self.notify("DwarfStar (ds4) model download complete.", timeout=5)
