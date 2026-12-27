"""llama.cpp GGUF catalogue, local inventory, and download workflow."""

import shlex
import subprocess
from fnmatch import fnmatchcase

from textual import on, work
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
    format_bytes,
)
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from ai_toolbox_cockpit.widgets import (
    ConfirmModal,
    HfTokenModal,
    SearchableSelect,
    SelectModal,
)

from .model_manager import (
    get_download_cmd,
    get_hf_quants_with_sizes,
    get_models_dir,
    is_quant_downloaded,
    is_download_bundle_installed,
    save_models_dir,
    scan_local_models,
)


def get_download_sources(entries: tuple[dict, ...] | list[dict]) -> list[dict]:
    """Flatten primary GGUF repositories and their auxiliary download sources."""
    sources: list[dict] = []
    for entry in entries:
        sources.append({
            "name": entry.get("name", entry["id"]),
            "repo": entry["repo"],
            "description": entry.get("description", "Primary model GGUFs."),
            "role": "model",
            "revision": entry.get("revision", ""),
            "source_model_id": entry["id"],
            "recommended_pattern": entry.get("recommended_pattern", ""),
            **({"speech_allocations": entry["speech_allocations"]} if entry.get("speech_allocations") else {}),
            **({"allowed_patterns": entry["allowed_patterns"]} if entry.get("allowed_patterns") else {}),
            **({"download_bundles": entry["download_bundles"]} if entry.get("download_bundles") else {}),
        })
        for download in entry.get("auxiliary_downloads", []):
            sources.append({
                "name": f"{entry.get('name', entry['id'])} — {download['name']}",
                **download,
                "source_model_id": entry["id"],
            })
    return sources


class LlamaCppModelPanel(BackendModelPanel):
    backend_label = "llama.cpp Models"

    def __init__(self, catalog, **kwargs) -> None:
        super().__init__(catalog, **kwargs)
        self._platform_id = ""
        self._download_repo = ""
        self._download_quants: list[str] = []
        self._download_sizes: dict[str, int] = {}
        self._download_sources: dict[str, dict] = {}
        self._hf_token: HubTokenChoice = ""

    def compose(self) -> ComposeResult:
        yield Static(
            "Search curated Hugging Face GGUF repositories, download a quantization, and inventory local GGUF files and shards.",
            classes="panel-copy",
        )
        with Vertical(classes="model-zone"):
            yield Label("Curated Hugging Face downloader", classes="zone-title")
            with Horizontal(classes="inline-row", id="llama-download-scope-row"):
                yield Label("Model list", id="llama-download-scope-label", classes="inline-label")
                yield SearchableSelect("Choose curated collection", id="llama-download-scope")
            with Horizontal(classes="inline-row"):
                yield Label("Repository", id="llama-download-repo-label", classes="inline-label")
                yield SearchableSelect("Search curated GGUF repositories", id="llama-download-repo")
                yield Button("Choose GGUF", id="llama-download", variant="success")
            yield Static("", id="llama-download-note")
        with Vertical(classes="model-zone"):
            yield Label("Local GGUF directory", classes="zone-title")
            with Horizontal(classes="inline-row"):
                yield Label("Directory", id="llama-models-dir-label", classes="inline-label")
                yield Input(value=str(get_models_dir()), id="llama-models-dir")
                yield Button("Save Path", id="llama-save-models-dir")
                yield Button("Scan Local", id="llama-models-scan", variant="primary")
            yield Static("", id="llama-disk-space", classes="storage-copy")
            yield DataTable(id="llama-local-models", cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        scope = self.query_one("#llama-download-scope", SearchableSelect)
        scope.set_options([("Tested R9700 models", "tested"), ("All curated repositories", "all")])
        self.set_platform(self.app.active_platform_id)
        table = self.query_one("#llama-local-models", DataTable)
        table.add_columns("Model / shard pattern", "Path")
        self.refresh_local_models()

    def set_platform(self, platform_id: str) -> None:
        self._platform_id = platform_id
        if not self.is_mounted:
            return
        scope = self.query_one("#llama-download-scope", SearchableSelect)
        label = "Tested B70 models" if platform_id == "intel-b70" else "Tested R9700 models"
        scope.set_options([(label, "tested"), ("All curated repositories", "all")])
        self.query_one("#llama-download-scope-row").display = platform_id in {"r9700", "intel-b70"}
        self.query_one("#llama-download-scope", SearchableSelect).value = "tested" if platform_id in {"r9700", "intel-b70"} else "all"
        self.refresh_download_sources()

    @on(SearchableSelect.Changed, "#llama-download-scope")
    def download_scope_changed(self) -> None:
        self.refresh_download_sources()

    def refresh_download_sources(self) -> None:
        sources = get_download_sources(self.catalog.entries)
        if self._platform_id == "r9700" and self.query_one("#llama-download-scope", SearchableSelect).value == "tested":
            recommendations = {}
            for toolbox in self.app.toolbox_catalog.platform_toolboxes("r9700"):
                for profile in (toolbox.backend_config or {}).get("launch_profiles", {}).values():
                    recommended = profile["recommended_use"]
                    recommendations.setdefault(recommended["model_id"], recommended)
            by_repo = {entry["repo"]: recommendations[entry["id"]] for entry in self.catalog.entries if entry["id"] in recommendations}
            sources = [dict(source, name=by_repo[source["repo"]]["model_display_name"],
                            recommended_pattern=by_repo[source["repo"]]["model_filename_pattern"],
                            description="Tested R9700 quantization. Choose GGUF lists the measured quant first; sharded weights download as a complete set.")
                       for source in sources if source["repo"] in by_repo and source["role"] == "model"]
        if self._platform_id == "intel-b70" and self.query_one("#llama-download-scope", SearchableSelect).value == "tested":
            recommendations = {}
            for toolbox in self.app.toolbox_catalog.platform_toolboxes("intel-b70"):
                recommended = (toolbox.backend_config or {}).get("recommended_use")
                if recommended:
                    recommendations[recommended["model_id"]] = recommended
            toolbox_ids = {toolbox.id for toolbox in self.app.toolbox_catalog.platform_toolboxes("intel-b70")}
            speech = [source for source in sources if toolbox_ids.intersection(source.get("speech_allocations", {}))]
            sources = [source for source in sources if source.get("source_model_id") in recommendations and (source["role"] == "model" or source["repo"] == recommendations[source["source_model_id"]].get("sidecar", {}).get("repo"))]
            for source in sources:
                if source["role"] == "model":
                    recommended = recommendations[source["source_model_id"]]
                    pattern = recommended["model_filename_pattern"].removesuffix(".gguf")
                    source.update(recommended_pattern=pattern, allowed_patterns=[pattern], description="Tested B70 quantization; sharded weights download as a complete set.")
                else:
                    source["allowed_patterns"] = [source["recommended_filename"]]
            sources.extend(speech)
        # A target and its auxiliary files may share one Hub repository.
        def source_key(source):
            if source["role"] == "model" and sum(other["repo"] == source["repo"] and other["role"] == "model" for other in sources) > 1:
                return f"{source['repo']}#{source['source_model_id']}:model"
            if source["role"] != "model" and any(other["repo"] == source["repo"] and other["role"] == "model" for other in sources):
                return f"{source['repo']}#{source['source_model_id']}:{source['role']}"
            return source["repo"]
        self._download_sources = {source_key(source): source for source in sources}
        select = self.query_one("#llama-download-repo", SearchableSelect)
        previous = select.value
        select.set_options([(f"{source['name']} — {source['repo']}", source_key(source)) for source in sources])
        if self._platform_id in {"r9700", "intel-b70"}:
            select.value = previous if previous in self._download_sources else (source_key(sources[0]) if sources else "")
        elif previous not in self._download_sources:
            select.value = ""

    @on(SearchableSelect.Changed, "#llama-download-repo")
    def download_repo_changed(self, event: SearchableSelect.Changed) -> None:
        source = self._download_sources.get(str(event.value or ""), {})
        note = source.get("description", "")
        recommended = source.get("recommended_filename", source.get("recommended_pattern", ""))
        if recommended:
            note = f"{note} Recommended file: {recommended}"
        self.query_one("#llama-download-note", Static).update(note)

    def refresh_local_models(self) -> None:
        table = self.query_one("#llama-local-models", DataTable)
        table.clear()
        for model in scan_local_models():
            table.add_row(model["name"], model["path"], key=model["path"])
        self.query_one("#llama-disk-space", Static).update(
            disk_space_text(get_models_dir())
        )

    def refresh_all_model_controls(self) -> None:
        self.refresh_local_models()
        self.app.refresh_server_model_inventory("llama_cpp")

    def refresh_inventory(self) -> None:
        self.refresh_local_models()

    @on(Button.Pressed, "#llama-save-models-dir")
    def save_path_pressed(self) -> None:
        path = self.query_one("#llama-models-dir", Input).value.strip()
        if not path:
            self.notify("Enter a model directory.", severity="error")
            return
        if save_models_dir(path):
            self.refresh_all_model_controls()
            self.notify("llama.cpp model directory saved.")
        else:
            self.notify("Could not save or create that directory.", severity="error")

    @on(Button.Pressed, "#llama-models-scan")
    def scan_pressed(self) -> None:
        self.refresh_all_model_controls()
        self.notify("Local GGUF directory scanned.")

    @on(Button.Pressed, "#llama-download")
    def download_pressed(self) -> None:
        repo = self.query_one("#llama-download-repo", SearchableSelect).value
        if not repo:
            self.notify("Select a curated repository first.", severity="warning")
            return
        self.app.push_screen(
            HfTokenModal(),
            lambda choice: self._hf_token_received(repo, choice),
        )

    def _hf_token_received(self, repo: str, choice: HubTokenChoice | None) -> None:
        if choice is None:
            return
        self._hf_token = choice
        self._load_repo_quants(repo)

    def _load_repo_quants(self, repo: str) -> None:
        self.notify("Reading repository files from Hugging Face…")
        self.load_quants(repo, self._hf_token)

    @work(thread=True, exclusive=True, group="llama-hf-quants")
    def load_quants(self, repo: str, token: HubTokenChoice = "") -> None:
        source = self._download_sources.get(repo, {"repo": repo})
        if bundles := source.get("download_bundles"):
            quants = list(bundles)
            sizes = {name: sum(file["size_bytes"] for file in files) for name, files in bundles.items()}
        else:
            quants, sizes = get_hf_quants_with_sizes(source.get("repo", repo), token, source.get("revision", ""))
        self.app.call_from_thread(self._show_quants, repo, quants, sizes)

    def _is_downloaded(self, source: dict, quant: str) -> bool:
        files = source.get("download_bundles", {}).get(quant)
        return is_download_bundle_installed(source["repo"], files) if files else is_quant_downloaded(source["repo"], quant)

    def _download_command(self, source: dict, quant: str) -> list[str]:
        files = source.get("download_bundles", {}).get(quant)
        if files:
            return get_download_cmd(source["repo"], quant, source.get("revision", ""), files=[file["path"] for file in files])
        return get_download_cmd(source["repo"], quant, source.get("revision", ""))

    def _show_quants(
        self, repo: str, quants: list[str], sizes: dict[str, int]
    ) -> None:
        if not quants:
            self.notify("No GGUF files were found or Hugging Face could not be reached.", severity="error")
            return
        source = self._download_sources.get(repo, {"repo": repo})
        allowed = source.get("allowed_patterns", [])
        if allowed:
            quants = [quant for quant in quants if any(fnmatchcase(quant, pattern) for pattern in allowed)]
            if not quants:
                self.notify("The pinned repository does not contain the qualified files.", severity="error")
                return
        pattern = source.get("recommended_pattern", "")
        if pattern:
            quants = sorted(quants, key=lambda quant: (not fnmatchcase(quant, pattern), quant))
        self._download_repo = repo
        self._download_quants = quants
        self._download_sizes = sizes
        recommended_label = "Recommended"
        if self._platform_id in {"r9700", "intel-b70"} and self.query_one("#llama-download-scope", SearchableSelect).value == "tested":
            recommended_label = "Tested B70 quant" if self._platform_id == "intel-b70" else "Tested R9700 quant"
        options = [
            (
                f"{'✓ Installed  ' if self._is_downloaded(source, quant) else ''}"
                f"{quant}{' · ' + recommended_label if pattern and fnmatchcase(quant, pattern) else ''}"
                f"{' — ' + format_bytes(sizes[quant]) if sizes.get(quant) else ''}"
            )
            for quant in quants
        ]
        source = self._download_sources.get(repo, {"repo": repo})
        title = (
            "Select auxiliary GGUF"
            if source.get("role") != "model"
            else "Select GGUF quantization"
        )
        self.app.push_screen(SelectModal(title, options), self._quant_selected)

    def _quant_selected(self, index: int | None) -> None:
        if index is None or not 0 <= index < len(self._download_quants):
            return
        quant = self._download_quants[index]
        source = self._download_sources.get(self._download_repo, {"repo": self._download_repo})
        repo = source.get("repo", self._download_repo)
        installed = self._is_downloaded(source, quant)
        command = self._download_command(source, quant)
        space = disk_space_for_path(get_models_dir())
        capacity_note = download_space_note(
            self._download_sizes.get(quant),
            space.free if space else None,
        )
        prompt = (
            f"{quant} appears to be installed. Download it again?"
            if installed
            else f"Download {repo} / {quant}?"
        )
        if capacity_note:
            prompt = f"{prompt}\n\n{capacity_note}"
        self.app.push_screen(
            ConfirmModal(
                f"{prompt}\n\n{shlex.join(command)}",
                yes_text="Download Again" if installed else "Download",
                copy_text=shlex.join(command),
            ),
            lambda confirmed: self._download_quant(quant) if confirmed else None,
        )

    def _download_quant(self, quant: str) -> None:
        source = self._download_sources.get(self._download_repo, {"repo": self._download_repo})
        command = self._download_command(source, quant)
        download_error: OSError | subprocess.SubprocessError | None = None
        with self.app.suspend():
            try:
                print(f"Downloading {source['repo']} / {quant} with Hugging Face…")
                subprocess.run(
                    command,
                    env=huggingface_environment(self._hf_token),
                    check=True,
                )
            except (OSError, subprocess.SubprocessError) as error:
                download_error = error
                pause_after_failure(f"Model download failed: {error}")
        if download_error is not None:
            self.notify(
                f"Model download failed: {download_error}",
                severity="error",
                timeout=8,
            )
        else:
            self.refresh_all_model_controls()
            self.notify("Model download complete.", timeout=5)
