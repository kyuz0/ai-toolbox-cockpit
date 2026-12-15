"""vLLM Hugging Face catalogue, cache inventory, and artifact downloader and explorer."""

from functools import partial
from . import amd_1214
import hashlib
from pathlib import Path
import json
import shlex
import subprocess
import sys

from huggingface_hub import HfApi
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendModelPanel
from ai_toolbox_cockpit.huggingface import HubTokenChoice, huggingface_environment, usable_hf_token
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from ai_toolbox_cockpit.storage import disk_space_for_path, download_space_note
from ai_toolbox_cockpit.widgets import ConfirmModal, HfTokenModal, SearchableSelect
from .runner import apply_toolbox_policy_overrides
from .model_manager import build_prepare_cmd, checkpoint_ready, get_download_cmd, incomplete_files, requires_preparation
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings
from .amd_acquisition import PREPARATION as AMD_PREPARATION, download_entry


def cache_directory_for_repo(cache_root: Path, repo_id: str) -> Path:
    return cache_root / f"models--{repo_id.replace('/', '--')}"


class VllmModelPanel(BackendModelPanel):
    backend_label = "vLLM Models"

    def __init__(self, catalog, **kwargs):
        super().__init__(catalog, **kwargs)
        self._engine_toolbox_id = ""

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(self.backend_label, id="vllm-models-title", classes="panel-title")
            yield Static(
                "Download exact curated artifacts or explore Hugging Face repositories. Model-specific preparation appears when required; scans verify the required files and checkpoint contents.",
                classes="panel-copy",
            )
            with Vertical(classes="model-zone"):
                yield Label("Curated artifact acquisition", classes="zone-title")
                for key, label in (("artifact", "Model artifact"), ("engine", "Container engine"), ("image", "Preparation toolbox")):
                    with Horizontal(classes="inline-row"):
                        yield Label(label, id=f"vllm-download-{key}-label", classes="inline-label")
                        yield SearchableSelect(f"Select {label.lower()}", id=f"vllm-download-{key}")
                for key, label in (("directory", "Original snapshot directory"), ("prepared", "Prepared checkpoint directory")):
                    with Horizontal(classes="inline-row"):
                        yield Label(label, id=f"vllm-download-{key}-label", classes="inline-label")
                        yield Input(id=f"vllm-download-{key}")
                with Vertical(id="vllm-amd-acquisition"):
                    with Horizontal(classes="inline-row"):
                        yield Label("Node role", id="vllm-download-amd-role-label", classes="inline-label")
                        yield SearchableSelect("Select node role", id="vllm-download-amd-role")
                    with Horizontal(classes="inline-row"):
                        yield Label("Shard placement file", id="vllm-download-amd-placement-label", classes="inline-label")
                        yield Input(placeholder="Optional JSON; default stores main weights on the API node", id="vllm-download-amd-placement")
                yield Static("", id="vllm-download-details", classes="panel-copy")
                with Horizontal(classes="inline-row"):
                    yield Button("Download / Repair", id="vllm-download", variant="success")
                    yield Button("Prepare MXFP4", id="vllm-prepare", variant="primary")
                    yield Button("Download Engram tables", id="vllm-engram", disabled=True)
            with Vertical(classes="model-zone"):
                yield Label("Hugging Face cache", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Cache directory", id="vllm-model-cache-label", classes="inline-label")
                    yield Input(id="vllm-model-cache")
                    yield Button("Save Path", id="vllm-save-model-cache")
                    yield Button("Refresh", id="vllm-refresh-cache", variant="primary")
                yield DataTable(id="vllm-curated-models", cursor_type="row", zebra_stripes=True)
            with Vertical(classes="model-zone", id="vllm-hub-zone"):
                yield Label("Hugging Face Hub explorer", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Model search", id="vllm-hub-query-label", classes="inline-label")
                    yield Input(placeholder="Search model IDs, e.g. Qwen3.6", id="vllm-hub-query")
                    yield Button("Search Hub", id="vllm-hub-search")
                yield DataTable(id="vllm-hub-results", cursor_type="row", zebra_stripes=True)

    def on_mount(self) -> None:
        settings = get_backend_settings("vllm")
        self.query_one("#vllm-model-cache", Input).value = str(settings.get("hf_cache", "~/.cache/huggingface"))
        curated = self.query_one("#vllm-curated-models", DataTable)
        curated.add_columns("Model repository", "Cached", "TP", "Context", "Attention", "Eager")
        results = self.query_one("#vllm-hub-results", DataTable)
        results.add_columns("Repository", "Pipeline", "Downloads", "Private/Gated")
        results.styles.height = 8
        entries = [entry for entry in self.catalog.entries if "download" in entry]
        artifact = self.query_one("#vllm-download-artifact", SearchableSelect)
        artifact.set_options([(entry["name"], entry["id"]) for entry in entries])
        artifact.value = entries[0]["id"] if entries else ""
        role = self.query_one("#vllm-download-amd-role", SearchableSelect)
        role.set_options([("API node", "0"), ("Worker", "1")])
        with role.prevent(SearchableSelect.Changed):
            role.value = "0"
        self.query_one("#vllm-amd-acquisition").display = False
        engines = [item.value for item in detect_container_engines()]
        engine = self.query_one("#vllm-download-engine", SearchableSelect)
        engine.set_options([(item, item) for item in engines])
        engine.value = engines[0] if engines else ""
        self.set_platform(self.app.active_platform_id)
        self.refresh_curated()

    def cache_root(self) -> Path:
        return Path(self.query_one("#vllm-model-cache", Input).value).expanduser()

    def refresh_curated(self) -> None:
        root = self.cache_root()
        table = self.query_one("#vllm-curated-models", DataTable)
        table.clear()
        for entry in self.engine_entries():
            repo = str(entry.get("repo", ""))
            local_directory = entry.get("local_directory")
            if "download" in entry:
                paths = get_backend_settings("vllm").get("artifact_paths", {}).get(entry["id"], {})
                paths = amd_1214.local_paths(entry, paths)
                original = Path(paths.get("source", entry["download"]["directory"])).expanduser()
                local_directory = paths.get("prepared", local_directory) if requires_preparation(entry) else paths.get("source", local_directory)
                if entry.get("preparation") == AMD_PREPARATION:
                    try:
                        selected, rank, placement = self._amd_acquisition(entry)
                        complete = not incomplete_files(selected, original / f"rank{rank}" if entry["id"] == amd_1214.MODEL else original)
                        cached = complete and bool(local_directory and self._amd_ready(Path(local_directory).expanduser(), rank, placement, model_id=entry["id"]))
                    except (OSError, ValueError):
                        cached = False
                elif entry.get('id') == 'vllm-amd-glm53-reap25-dspark-bf16':
                    complete = not incomplete_files(entry, original)
                    cached = complete and self._amd_draft_ready(original)
                else:
                    complete = not incomplete_files(entry, original)
                    cached = complete and (not requires_preparation(entry) or bool(local_directory and checkpoint_ready(Path(local_directory).expanduser())))
            else:
                cached = bool(local_directory and checkpoint_ready(Path(local_directory).expanduser()))
            toolbox = self.app.toolbox_catalog.toolboxes.get(self._engine_toolbox_id)
            policy = apply_toolbox_policy_overrides(entry, toolbox.backend_config if toolbox else None)
            if toolbox and toolbox.backend_config.get("gpu_profiles"):
                policy["valid_tp"] = sorted({n for profile in toolbox.backend_config["gpu_profiles"].values() for n in profile["policy_overrides"]["valid_tp"]})
            attention = policy.get("attention_backend")
            if attention is None:
                attention = policy.get("attention_backend_label", "model-specific")
            table.add_row(
                repo,
                "Yes" if cached else "No",
                ", ".join(str(value) for value in policy.get("valid_tp", [1])),
                str(policy.get("ctx", "auto")),
                str(attention or "TRITON_ATTN"),
                "Yes" if policy.get("enforce_eager") else "No",
                key=entry["id"],
            )

        table.styles.height = min(max(table.row_count + 1, 3), 8)

    def refresh_inventory(self) -> None:
        self.refresh_curated()

    @on(Button.Pressed, "#vllm-save-model-cache")
    def save_path_pressed(self) -> None:
        try:
            root = self.cache_root().resolve()
            root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.notify(f"Could not create Hugging Face cache: {error}", severity="error")
            return
        if save_backend_settings("vllm", {"hf_cache": str(root)}):
            self.refresh_curated()
            self.notify("Hugging Face cache path saved.")
        else:
            self.notify("Could not save Hugging Face cache path.", severity="error")

    @on(Button.Pressed, "#vllm-refresh-cache")
    def refresh_pressed(self) -> None:
        self.refresh_curated()

    @on(Button.Pressed, "#vllm-hub-search")
    def search_pressed(self) -> None:
        query = self.query_one("#vllm-hub-query", Input).value.strip()
        if not query:
            self.notify("Enter a Hugging Face search term.", severity="warning")
            return
        self.notify("Searching Hugging Face Hub…")
        self.search_hub(query)

    @work(thread=True, exclusive=True, group="vllm-hub-search")
    def search_hub(self, query: str) -> None:
        try:
            models = list(
                HfApi(token=usable_hf_token()).list_models(
                    search=query,
                    sort="downloads",
                    direction=-1,
                    limit=50,
                )
            )
        except Exception as error:
            self.app.call_from_thread(self.notify, f"Hugging Face search failed: {error}", severity="error", timeout=8)
            return
        rows = [
            (
                str(model.id),
                str(model.pipeline_tag or ""),
                str(model.downloads or 0),
                "Private" if model.private else "Gated" if getattr(model, "gated", False) else "Open",
            )
            for model in models
        ]
        self.app.call_from_thread(self._apply_search_results, rows)

    def _apply_search_results(self, rows: list[tuple[str, str, str, str]]) -> None:
        table = self.query_one("#vllm-hub-results", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*row, key=row[0])
        self.notify(f"Found {len(rows)} repositories. Copy a repository ID into the vLLM server's Custom HF repo field to use it.")

    def set_platform(self, platform_id: str) -> None:
        if not self.is_mounted:
            return
        entries = [item for item in self.app.toolbox_catalog.platform_toolboxes(platform_id)
                   if item.backend == "vllm" and item.backend_config.get("checkpoint_preparation") in {"ggz14-mtp-fp8", AMD_PREPARATION}]
        image = self.query_one("#vllm-download-image", SearchableSelect)
        image.set_options([(item.name, item.id) for item in entries])
        image.value = entries[0].id if entries else ""

    def engine_entries(self) -> list[dict]:
        toolbox = self.app.toolbox_catalog.toolboxes.get(self._engine_toolbox_id)
        if not toolbox:
            return list(self.catalog.entries)
        supported = (toolbox.backend_config or {}).get("supported_model_ids", [])
        entries = []
        for entry in self.catalog.entries:
            if entry["id"] in supported:
                entries.append(entry)
            elif entry.get("artifact_role") == "draft" and self._engine_toolbox_id == "strix-vllm-amd-usb4":
                from .amd_profiles import runtime_profile
                reap = runtime_profile('glm53reap')
                if reap['model_id'] in supported and entry['id'] == reap.get('draft_model_id'):
                    entries.append(entry)
            elif entry.get("artifact_role") == "draft" and toolbox.backend_config.get("checkpoint_preparation"):
                # Only GGZ14 has a qualified external DFlash2 recipe.
                policy = toolbox.backend_config.get("policy_overrides", {})
                if "dflash2" in policy.get("speculation", {}) and entry["id"] == "vllm-qwen3-8-27b-dflash2-fp8":
                    entries.append(entry)
        return entries

    def select_engine(self, toolbox_id: str, label: str) -> None:
        self._engine_toolbox_id = toolbox_id
        self.query_one("#vllm-models-title", Label).update(f"{label} curated models")
        self.query_one("#vllm-hub-zone").display = not bool(toolbox_id)
        entries = [entry for entry in self.engine_entries() if "download" in entry]
        artifact = self.query_one("#vllm-download-artifact", SearchableSelect)
        previous = artifact.value
        artifact.set_options([(entry["name"], entry["id"]) for entry in entries])
        selected = previous if previous in {entry["id"] for entry in entries} else (entries[0]["id"] if entries else "")
        if artifact.value != selected:
            artifact.value = selected
        toolbox = self.app.toolbox_catalog.toolboxes.get(toolbox_id)
        image = self.query_one("#vllm-download-image", SearchableSelect)
        image.parent.display = not bool(toolbox_id)
        if toolbox and toolbox.backend_config.get("checkpoint_preparation"):
            image.value = toolbox_id
        self.query_one("#vllm-download", Button).disabled = not entries
        self.refresh_curated()

    def selected_artifact(self) -> dict:
        selected = self.query_one("#vllm-download-artifact", SearchableSelect).value
        return next((entry for entry in self.catalog.entries if entry["id"] == selected), {})

    def _amd_acquisition(self, entry):
        selected = self.selected_artifact().get("id") == entry["id"]
        saved = get_backend_settings("vllm").get("amd_acquisition", {}).get(entry["id"], {})
        rank_text = str(self.query_one("#vllm-download-amd-role", SearchableSelect).value or "0") if selected else str(saved.get("rank", 0))
        rank = int(rank_text)
        value = self.query_one("#vllm-download-amd-placement", Input).value.strip() if selected else saved.get("placement", "")
        placement = Path(value).expanduser().resolve() if value else None
        if entry["id"] == amd_1214.MODEL:
            return amd_1214.rank_entry(entry, rank), rank, None
        return download_entry(entry, rank, placement), rank, placement

    @staticmethod
    def _amd_ready(directory, rank, placement=None, *, model_id):
        from .amd import AmdNodeOptions
        from .amd_profiles import profile_for_model, checkpoint_profile
        from .amd_readiness import validate_amd_checkpoint
        profile = profile_for_model(model_id)
        options = AmdNodeOptions(role="head" if rank == 0 else "worker", coordinator="192.0.2.1",
                                 local_address="192.0.2.1" if rank == 0 else "192.0.2.2", control_interface="eth0",
                                 profile_id=profile["profile_id"], speculation="baseline")
        try:
            if model_id == amd_1214.MODEL:
                from dataclasses import replace
                validate_amd_checkpoint(directory, replace(options, speculation="dspark", draft_tokens=4))
                return True
            validate_amd_checkpoint(directory, options)
            from .amd_acquisition import shard_placement
            selected = set(shard_placement(placement, profile=checkpoint_profile(profile["profile_id"]))[f"rank{rank}"])
            if profile['profile_id'] == 'glm53reap':
                prepared = json.loads((directory / 'vllm-amd-reap-preparation.json').read_text())
                if prepared['placement'] != shard_placement(placement, profile=checkpoint_profile('glm53reap')) or prepared['rank'] != rank:
                    return False
            if profile['profile_id'] in {'qwen38','glm53'}:
                prepared = json.loads((directory / 'vllm-amd-pair-preparation.json').read_text())
                if prepared['profile_id'] != profile['profile_id'] or prepared['rank'] != rank or prepared['placement'] != shard_placement(placement, profile=checkpoint_profile(profile['profile_id'])):
                    return False
            present = {path.name for path in directory.glob("*.safetensors") if path.stat().st_size and not path.name.startswith("engram-projections-")}
            if selected != present:
                return False
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    @staticmethod
    def _amd_draft_ready(directory):
        from .amd_profiles import checkpoint_profile
        from .amd_readiness import validate_amd_draft
        try:
            validate_amd_draft(directory, checkpoint_profile('glm53reap')['draft'])
            return True
        except (OSError, ValueError):
            return False

    @on(SearchableSelect.Changed, "#vllm-download-artifact")
    def artifact_changed(self) -> None:
        if not self.is_mounted:
            return
        entry = self.selected_artifact()
        if not entry:
            self.query_one("#vllm-prepare", Button).disabled = True
            self.query_one("#vllm-engram", Button).display = False
            return
        paths = get_backend_settings("vllm").get("artifact_paths", {}).get(entry["id"], {})
        paths = amd_1214.local_paths(entry, paths)
        native = entry.get("preparation") == AMD_PREPARATION
        self.query_one("#vllm-amd-acquisition").display = native
        if native:
            self.query_one('#vllm-download-amd-placement', Input).placeholder = (
                'Optional JSON; default assigns 6 API shards and 24 worker shards'
                if entry['id'] == 'vllm-amd-glm53-reap25-mlx4'
                else 'Optional JSON; default stores main weights on the API node')
            saved = get_backend_settings("vllm").get("amd_acquisition", {}).get(entry["id"], {})
            role = self.query_one("#vllm-download-amd-role", SearchableSelect)
            placement = self.query_one("#vllm-download-amd-placement", Input)
            with role.prevent(SearchableSelect.Changed), placement.prevent(Input.Changed):
                detected = amd_1214.prepared_rank(paths) if entry["id"] == amd_1214.MODEL else None
                role.value = str(saved.get("rank", detected or 0))
                placement.value = saved.get("placement", "")
        self.query_one("#vllm-download-directory", Input).value = paths.get("source", entry["download"]["directory"])
        self.query_one("#vllm-download-prepared", Input).value = paths.get("prepared", entry.get("local_directory", "")) if requires_preparation(entry) else ""
        per_rank = entry["id"] == amd_1214.MODEL
        self.query_one("#vllm-download-amd-placement", Input).parent.display = not per_rank
        self.query_one("#vllm-download-directory-label", Label).update(
            "1214 installation directory" if per_rank else "Original snapshot directory")
        self.query_one("#vllm-download", Button).label = "Download and prepare" if per_rank else "Download / Repair"
        needs_preparation = requires_preparation(entry) and not per_rank
        native_supported = native and entry["id"] in {'vllm-amd-deepseek41-flash1017-native', 'vllm-amd-glm53-reap25-mlx4', 'vllm-amd-qwen38-flash-next-fp8', 'vllm-amd-glm53-flash-nvfp4'}
        self.query_one("#vllm-prepare", Button).disabled = (native and not native_supported) or not needs_preparation
        self.query_one("#vllm-prepare", Button).display = needs_preparation and (not native or native_supported)
        self.query_one("#vllm-prepare", Button).label = "Prepare checkpoint" if native else "Prepare MXFP4"
        self.query_one("#vllm-download-prepared", Input).parent.display = needs_preparation
        self.query_one("#vllm-download-engine", SearchableSelect).parent.display = needs_preparation and not native
        self.query_one("#vllm-download-image", SearchableSelect).parent.display = needs_preparation and not native and not bool(self._engine_toolbox_id)
        self.query_one("#vllm-engram", Button).display = entry["id"] == "vllm-amd-deepseek41-flash1017-native"
        self._acquisition_details()

    @on(SearchableSelect.Changed, "#vllm-download-amd-role")
    @on(Input.Changed, "#vllm-download-amd-placement")
    def _acquisition_details(self):
        entry = self.selected_artifact()
        if not entry:
            return
        native = entry.get("preparation") == AMD_PREPARATION
        extra = "MXFP4 preparation requires about 20 GB additional disk space." if requires_preparation(entry) else ""
        if native:
            settings = dict(get_backend_settings("vllm").get("amd_acquisition", {}))
            settings[entry["id"]] = {"rank": int(str(self.query_one("#vllm-download-amd-role", SearchableSelect).value or "0")),
                                    "placement": self.query_one("#vllm-download-amd-placement", Input).value.strip()}
            save_backend_settings("vllm", {"amd_acquisition": settings})
            try:
                entry, rank, _ = self._amd_acquisition(entry)
                extra = ("Includes this node’s shards, vision, Engram tables and DSpark. Requires Podman."
                         if entry["id"] == amd_1214.MODEL else "Select the prepared checkpoint for this node.")
                if entry["id"] == "vllm-amd-deepseek41-flash1017-native":
                    from .amd_engram import load_bundle
                    try:
                        load_bundle()
                        self.query_one("#vllm-engram", Button).disabled = False
                        extra = "Download weights, prepare the checkpoint, then download this node's Engram tables."
                    except ValueError:
                        self.query_one("#vllm-engram", Button).disabled = True
            except (OSError, ValueError) as error:
                self.query_one("#vllm-download-details", Static).update(str(error))
                return
        size = sum(item["size_bytes"] for item in entry["download"]["files"])
        self.query_one("#vllm-download-details", Static).update(
            f"{entry['repo']} @ {entry['revision']} — {size / 1024**3:.2f} GiB. "
            + extra)

    def _install_1214(self, directory, rank, image):
        try:
            with self.app.suspend():
                prepared = amd_1214.prepare(directory, rank, image)
                if not self._amd_ready(prepared, rank, model_id=amd_1214.MODEL):
                    raise ValueError("The prepared 1214 rank or DSpark files did not pass validation.")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.notify(str(error), severity="error")
            return
        paths = dict(get_backend_settings("vllm").get("artifact_paths", {}))
        paths[amd_1214.MODEL] = {"source": str(directory), "prepared": str(prepared)}
        save_backend_settings("vllm", {"artifact_paths": paths})
        self.refresh_curated()
        self.notify("DeepSeek 1214 and DSpark are ready.")

    @on(Button.Pressed, "#vllm-download")
    def download_pressed(self) -> None:
        entry = self.selected_artifact()
        if entry.get("preparation") == AMD_PREPARATION:
            try:
                entry, rank, _ = self._amd_acquisition(entry)
            except (OSError, ValueError) as error:
                self.notify(str(error), severity="error")
                return
        directory = Path(self.query_one("#vllm-download-directory", Input).value).expanduser().resolve()
        if entry["id"] == amd_1214.MODEL:
            image = self.app.toolbox_catalog.toolboxes[entry["toolbox_ids"][0]].image
            size = sum(f["size_bytes"] for f in entry["download"]["files"])
            self.app.push_screen(ConfirmModal(
                f"Download and prepare rank {rank} in {directory}? Allow {size / 1024**3:.1f} GiB plus toolbox and temporary space."),
                lambda confirmed: self._install_1214(directory, rank, image) if confirmed else None)
            return
        missing = incomplete_files(entry, directory)
        size = sum(item["size_bytes"] for item in entry["download"]["files"] if item["path"] in missing)
        space = disk_space_for_path(directory)
        command = get_download_cmd(entry, directory)

        def choose_token(confirmed: bool) -> None:
            if confirmed:
                self.app.push_screen(HfTokenModal(), partial(self._download, entry, directory, command))

        self.app.push_screen(ConfirmModal(
            f"Download / repair {entry['repo']} @ {entry['revision']} into {directory}?\n"
            + download_space_note(size, space.free if space else None)
            + "\n" + shlex.join(command)), choose_token)

    def _download(self, entry: dict, directory: Path, command: list[str], token: HubTokenChoice | None) -> None:
        if token is None:
            return
        paths = dict(get_backend_settings("vllm").get("artifact_paths", {}))
        paths[entry["id"]] = {**paths.get(entry["id"], {}), "source": str(directory)}
        save_backend_settings("vllm", {"artifact_paths": paths})
        try:
            with self.app.suspend():
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    subprocess.run(command, env=huggingface_environment(token), check=True)
                    missing = incomplete_files(entry, directory)
                    if missing:
                        raise ValueError(f"Download incomplete: {', '.join(missing)}")
                    if entry.get('id') == 'vllm-amd-glm53-reap25-dspark-bf16' and not self._amd_draft_ready(directory):
                        raise ValueError('Select the complete matching BF16 DSpark drafter checkpoint.')
                except (OSError, subprocess.SubprocessError, ValueError) as error:
                    pause_after_failure(str(error))
                    raise
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            self.notify(f"Download failed: {error}", severity="error")
            return
        self.refresh_curated()
        self.notify("All required artifact file sizes verified.")

    @on(Button.Pressed, "#vllm-engram")
    def engram_pressed(self) -> None:
        from .amd_engram import acquisition_command, load_bundle
        try:
            entry = self.selected_artifact()
            if entry["id"] != "vllm-amd-deepseek41-flash1017-native":
                raise ValueError("Select the native DeepSeek checkpoint.")
            _, rank, _ = self._amd_acquisition(entry)
            value = self.query_one("#vllm-download-prepared", Input).value.strip()
            if not value:
                raise ValueError("Select the prepared checkpoint directory first.")
            directory = Path(value).expanduser().resolve()
            command = acquisition_command(directory, rank)
            bundle = load_bundle()
            size = sum(row["bytes"] for row in bundle["ranks"][str(rank)]["files"].values())
            space = disk_space_for_path(directory)
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")
            return
        role = "API node" if rank == 0 else "worker node"
        def choose_token(confirmed: bool) -> None:
            if confirmed:
                self.app.push_screen(HfTokenModal(), partial(self._download_engram, command))

        self.app.push_screen(ConfirmModal(
            f"Download {role} Engram tables from {bundle['repository']} @ {bundle['revision']} into {directory / 'engram'}?\n"
            + download_space_note(size, space.free if space else None) + "\n" + shlex.join(command)),
            choose_token)

    def _download_engram(self, command: list[str], token: HubTokenChoice | None) -> None:
        if token is None:
            return
        try:
            with self.app.suspend():
                try:
                    subprocess.run(command, env=huggingface_environment(token), check=True)
                except (OSError, subprocess.SubprocessError) as error:
                    pause_after_failure(str(error))
                    raise
        except (OSError, subprocess.SubprocessError) as error:
            self.notify(f"Engram download failed: {error}", severity="error")
            return
        self.refresh_curated()
        self.notify("Engram tables installed for this node.")

    def prepare_native_pressed(self, entry: dict) -> None:
        from .amd_acquisition import shard_placement
        reap = entry['id'] == 'vllm-amd-glm53-reap25-mlx4'
        qfn = entry['id'] == 'vllm-amd-qwen38-flash-next-fp8'
        flash = entry['id'] == 'vllm-amd-glm53-flash-nvfp4'
        pair = qfn or flash
        if entry["id"] != "vllm-amd-deepseek41-flash1017-native" and not reap and not pair:
            raise ValueError("Select a supported native preparation profile.")
        selected, rank, placement = self._amd_acquisition(entry)
        if placement is not None and not (reap or pair):
            shape = {"expected_files": {row["path"]: row["size_bytes"] for row in entry["download"]["files"]
                                        if row["path"].endswith(".safetensors")}}
            if shard_placement(placement, profile=shape) != shard_placement(None, profile=shape):
                raise ValueError("Clear the shard placement override for this preparation profile; original shards belong on the API node.")
        source = Path(self.query_one("#vllm-download-directory", Input).value).expanduser().resolve()
        value = self.query_one("#vllm-download-prepared", Input).value.strip()
        if not value:
            raise ValueError("Choose a separate prepared checkpoint directory.")
        destination = Path(value).expanduser().resolve()
        if incomplete_files(selected, source):
            raise ValueError("Download / repair this node's original snapshot first.")
        module = 'amd_pair_prepare' if pair else 'amd_reap_prepare' if reap else 'amd_native_prepare'
        command = [sys.executable, "-m", "ai_toolbox_cockpit.backends.vllm." + module,
                   "--source", str(source), "--prepared", str(destination), "--rank", str(rank)]
        if (reap or pair) and placement is not None:
            command += ['--placement', str(placement), '--placement-sha256', hashlib.sha256(placement.read_bytes()).hexdigest()]
        if flash:
            command += ['--profile', 'glm53']
        role = "API node" if rank == 0 else "worker node"
        detail = "Downloads 315 MB of native projection data and reuses the original weight files." if rank == 0 else "Creates the worker checkpoint metadata."
        if reap:
            detail = 'Reuses this node’s original weights and prepares its peer-shard references.'
        if flash:
            detail = 'Reuses this node’s original weights and prepares its peer-shard references.'
        if qfn:
            detail = 'Reuses this node’s FP8 weights and prepares its peer-shard references.'
        self.app.push_screen(ConfirmModal(
            f"Prepare the {role} checkpoint from {source} into {destination}?\n{detail}\n" + shlex.join(command)),
            lambda confirmed: self._prepare_native(entry, destination, command) if confirmed else None)

    def _prepare_native(self, entry: dict, destination: Path, command: list[str]) -> None:
        try:
            with self.app.suspend():
                try:
                    subprocess.run(command, env=huggingface_environment(False), check=True)
                except (OSError, subprocess.SubprocessError) as error:
                    pause_after_failure(str(error))
                    raise
        except (OSError, subprocess.SubprocessError) as error:
            self.notify(f"Checkpoint preparation failed: {error}", severity="error")
            return
        paths = dict(get_backend_settings("vllm").get("artifact_paths", {}))
        paths[entry["id"]] = {**paths.get(entry["id"], {}), "prepared": str(destination)}
        save_backend_settings("vllm", {"artifact_paths": paths})
        self.refresh_curated()
        self.notify("Checkpoint prepared." if entry['id'] in {'vllm-amd-glm53-reap25-mlx4', 'vllm-amd-qwen38-flash-next-fp8', 'vllm-amd-glm53-flash-nvfp4'}
                    else "Native checkpoint prepared. Download this node's Engram tables.")

    @on(Button.Pressed, "#vllm-prepare")
    def prepare_pressed(self) -> None:
        try:
            entry = self.selected_artifact()
            if entry.get("preparation") == AMD_PREPARATION:
                self.prepare_native_pressed(entry)
                return
            if not requires_preparation(entry):
                raise ValueError("This artifact does not require preparation")
            source = Path(self.query_one("#vllm-download-directory", Input).value).expanduser().resolve()
            destination_value = self.query_one("#vllm-download-prepared", Input).value.strip()
            if not destination_value:
                raise ValueError("Choose a separate prepared checkpoint directory")
            destination = Path(destination_value).expanduser().resolve()
            if incomplete_files(entry, source):
                raise ValueError("Download / repair the complete original snapshot first")
            if destination.exists() and any(destination.iterdir()):
                raise ValueError("Choose an empty destination; existing checkpoints are preserved")
            item = self.app.toolbox_catalog.toolboxes.get(self.query_one("#vllm-download-image", SearchableSelect).value)
            if not item or item.backend_config.get("checkpoint_preparation") != "ggz14-mtp-fp8":
                raise ValueError("Choose an installed GGZ14 or Radiance preparation toolbox")
            engine = str(self.query_one("#vllm-download-engine", SearchableSelect).value)
            command = build_prepare_cmd(engine, item.image, source, destination)
            space = disk_space_for_path(destination)
            required = 20_000_000_000
            if space and space.free < required:
                raise ValueError("Preparation needs about 20 GB free disk space")
            self.app.push_screen(ConfirmModal(f"Prepare a separate checkpoint in {destination}?\n"
                + download_space_note(required, space.free if space else None) + "\n" + shlex.join(command)),
                lambda confirmed: self._prepare(entry, engine, item.image, source, destination, command) if confirmed else None)
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")


    def _prepare(self, entry: dict, engine: str, image: str, source: Path, destination: Path, command: list[str]) -> None:
        try:
            with self.app.suspend():
                try:
                    identity = json.loads(subprocess.check_output([engine, "image", "inspect", image], text=True))[0]
                    converter = subprocess.check_output([engine, "run", "--rm", "--network=none", "--entrypoint", "/bin/cat", image, "/opt/ggz14/converter.sha256"], text=True).split()[0]
                    destination.mkdir(parents=True, exist_ok=True)
                    subprocess.run(command, check=True)
                    if not checkpoint_ready(destination):
                        raise ValueError("Prepared checkpoint is incomplete")
                    receipt = {"repository": entry["repo"], "revision": entry["revision"], "image": image,
                               "image_id": identity.get("Id"), "converter_sha256": converter,
                               "files": [{"path": path.name, "size_bytes": path.stat().st_size} for path in destination.iterdir() if path.is_file()]}
                    (destination / "cockpit-preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
                except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                    pause_after_failure(str(error))
                    raise
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            self.notify(f"Preparation failed: {error}", severity="error")
            return
        paths = dict(get_backend_settings("vllm").get("artifact_paths", {}))
        paths[entry["id"]] = {"source": str(source), "prepared": str(destination)}
        save_backend_settings("vllm", {"artifact_paths": paths})
        self.refresh_curated()
        self.notify(f"Prepared checkpoint verified. Select {destination} in Server Mode.", timeout=10)
