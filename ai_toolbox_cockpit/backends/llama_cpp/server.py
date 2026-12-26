"""llama.cpp server UI and launch adapter."""

import os
import shlex
import subprocess

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Label, Static, TextArea

from ai_toolbox_cockpit.backends.base import BackendServerPanel
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from ai_toolbox_cockpit.runtime.server_process import redact_command, run_foreground_server
from ai_toolbox_cockpit.settings import load_default_toolbox, get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import CockpitCheckbox, ConfirmModal, SearchableSelect

from .config import (
    apply_launch_profile,
    get_calibrated_ubatch_defaults,
    get_default_inference_profile,
    get_dspark_config,
    get_effective_mtp_config,
    get_inference_profiles,
    get_model_config,
    get_mtp_server_args,
    get_recommended_server_defaults,
    get_recommended_use,
    get_toolbox_defaults,
    get_vision_projector_config,
    recommended_use_matches_model,
)
from .model_manager import (
    get_audio_projectors,
    get_local_dspark_models,
    get_local_mtp_models,
    get_local_vision_projectors,
    get_local_engram_models,
    scan_local_models,
)
from .server_runner import build_server_cmd


KV_TYPES = ("f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0")
LOAD_MODES = (
    ("Direct I/O (dio)", "dio"),
    ("Resident / no mmap (none)", "none"),
    ("Memory mapped (mmap)", "mmap"),
)


class LlamaCppServerPanel(BackendServerPanel):
    backend_label = "llama.cpp Server"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.platform_id = ""
        self._current_model_config: dict | None = None
        self._pending_command: list[str] = []
        self._expected_extra_args = "--jinja"
        self._active_recommended_toolbox_id = ""
        self._pending_launch_profile = ""
        self._selected_model_path = ""

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(self.backend_label, classes="panel-title")
            yield Static(
                "Launch llama-server directly from a platform image. The selected local GGUF directory is mounted read-only.",
                classes="panel-copy",
            )
            with Horizontal(classes="inline-row"):
                yield Label("Engine", id="llama-engine-label", classes="inline-label")
                yield SearchableSelect("Select Podman or Docker", id="llama-engine")
            with Horizontal(classes="inline-row"):
                yield Label("Image", id="llama-image-label", classes="inline-label")
                yield SearchableSelect("Search platform llama.cpp images", id="llama-image")
            with Horizontal(id="llama-launch-profile-row", classes="inline-row"):
                yield Label("Model / GPU profile", id="llama-launch-profile-label", classes="inline-label")
                yield SearchableSelect("Select model, card count and KV cache", id="llama-launch-profile")
            with Vertical(id="llama-toolbox-guidance", classes="model-zone"):
                yield Label("Validated profile", classes="zone-title")
                yield Static("", id="llama-toolbox-guidance-message")
            with Horizontal(classes="inline-row"):
                yield Label("Model", id="llama-model-label", classes="inline-label")
                yield SearchableSelect("Search local GGUF models", id="llama-model")
                yield Button("Scan", id="llama-scan-models")

            with Vertical(id="llama-engram-zone", classes="model-zone"):
                yield Label("Engram table", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Table", id="llama-engram-model-label", classes="inline-label")
                    yield SearchableSelect("Select a downloaded Engram table", id="llama-engram-model")
                yield Static("", id="llama-engram-note")

            with Vertical(id="llama-mtp-zone", classes="model-zone"):
                yield Label("Speculative decoding", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Method", id="llama-mtp-mode-label", classes="inline-label")
                    yield SearchableSelect("Select speculative decoding method", id="llama-mtp-mode")
                with Horizontal(id="llama-mtp-model-row", classes="inline-row"):
                    yield Label("MTP model", id="llama-mtp-model-label", classes="inline-label")
                    yield SearchableSelect("Select downloaded external MTP model", id="llama-mtp-model")
                yield Static("", id="llama-mtp-note")
                with Horizontal(classes="compact-fields"):
                    with Vertical(classes="compact-field"):
                        yield Label("Draft tokens", id="llama-mtp-draft-label", classes="field-label")
                        yield Input(value="2", id="llama-mtp-draft")
                    with Vertical(classes="compact-field"):
                        yield Label("Concurrent requests", id="llama-mtp-np-label", classes="field-label")
                        yield Input(value="1", id="llama-mtp-np")

            with Vertical(id="llama-dspark-zone", classes="model-zone"):
                yield Label("Speculative decoding", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Method", id="llama-dspark-mode-label", classes="inline-label")
                    yield SearchableSelect("Select speculative decoding method", id="llama-dspark-mode")
                with Horizontal(classes="inline-row"):
                    yield Label("Drafter model", id="llama-dspark-model-label", classes="inline-label")
                    yield SearchableSelect("Select downloaded DSpark drafter", id="llama-dspark-model")
                with Horizontal(classes="compact-fields"):
                    with Vertical(classes="compact-field"):
                        yield Label("Draft tokens", id="llama-dspark-draft-label", classes="field-label")
                        yield Input(value="3", id="llama-dspark-draft")
                    with Vertical(classes="compact-field"):
                        yield Label("Draft GPU layers", id="llama-dspark-ngl-label", classes="field-label")
                        yield Input(value="99", id="llama-dspark-ngl")
                yield Static("", id="llama-dspark-note")

            with Vertical(id="llama-projector-zone", classes="model-zone"):
                yield Label("Vision projector (optional)", id="llama-projector-title", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Projector", id="llama-projector-label", classes="inline-label")
                    yield SearchableSelect("Select downloaded mmproj", id="llama-projector")
                yield Static("", id="llama-projector-note")

            with Vertical(id="llama-profile-zone", classes="model-zone"):
                yield Label("Inference profile", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Profile", id="llama-profile-label", classes="inline-label")
                    yield SearchableSelect("Select a curated profile", id="llama-profile")
                yield Static("", id="llama-profile-note")

            with Horizontal(classes="inline-row"):
                yield Label("Server allocation", id="llama-allocation-label", classes="inline-label")
                yield SearchableSelect("Everyday or measured allocation", id="llama-allocation")
            yield Static("", id="llama-allocation-note", classes="panel-copy")
            with Horizontal(classes="compact-fields"):
                with Vertical(classes="compact-field"):
                    yield Label("Context", id="llama-context-label", classes="field-label")
                    yield Input(value="126976", id="llama-context")
                with Vertical(classes="compact-field"):
                    yield Label("GPU layers", id="llama-ngl-label", classes="field-label")
                    yield Input(value="999", id="llama-ngl")
                with Vertical(classes="compact-field"):
                    yield Label("Host", id="llama-host-label", classes="field-label")
                    yield Input(value="localhost", id="llama-host")
                with Vertical(classes="compact-field"):
                    yield Label("Port", id="llama-port-label", classes="field-label")
                    yield Input(value="8080", id="llama-port")
            with Horizontal(classes="compact-fields"):
                with Vertical(classes="compact-field"):
                    yield Label("Batch size", id="llama-batch-label", classes="field-label")
                    yield Input(placeholder="llama.cpp default", id="llama-batch")
                with Vertical(classes="compact-field"):
                    yield Label("Ubatch size", id="llama-ubatch-label", classes="field-label")
                    yield Input(placeholder="llama.cpp default", id="llama-ubatch")
                with Vertical(classes="compact-field"):
                    yield Label("Concurrent requests", id="llama-parallel-label", classes="field-label")
                    yield Input(placeholder="llama.cpp default", id="llama-parallel")
            with Horizontal(classes="options-row"):
                yield CockpitCheckbox("Flash Attention", id="llama-fa", value=True)
                yield CockpitCheckbox("No memory mapping", id="llama-no-mmap", value=True)
            with Horizontal(id="llama-load-mode-row", classes="inline-row"):
                yield Label("Load mode", id="llama-load-mode-label", classes="inline-label")
                yield SearchableSelect("Select model load mode", id="llama-load-mode")
            with Horizontal(id="llama-kv-row", classes="inline-row"):
                yield Label("KV cache", id="llama-kv-type-label", classes="inline-label")
                yield SearchableSelect("Select KV type", id="llama-kv-type")
            with Horizontal(classes="inline-row"):
                yield Label("GPU devices", id="llama-devices-label", classes="inline-label")
                yield Input(placeholder="Device indices for the selected backend", id="llama-devices")
                yield Button("Discover GPUs", id="llama-discover-devices")
            yield Static("", id="llama-device-inventory", classes="panel-copy")
            with Horizontal(classes="inline-row"):
                yield Label("API key", id="llama-api-key-label", classes="inline-label")
                yield Input(placeholder="Optional llama-server API key", password=True, id="llama-api-key")
            with Horizontal(classes="extra-args-row"):
                yield Label("Extra args", id="llama-extra-args-label", classes="inline-label")
                yield TextArea(
                    "--jinja",
                    soft_wrap=True,
                    compact=True,
                    highlight_cursor_line=False,
                    id="llama-extra-args",
                )
            with Horizontal(classes="action-row"):
                yield Button("Start Server", id="llama-start", variant="primary")

    def on_mount(self) -> None:
        self.platform_id = self.app.active_platform_id
        engine = self.query_one("#llama-engine", SearchableSelect)
        options = [(item.value, item.value) for item in detect_container_engines()]
        engine.set_options(options)
        if options:
            engine.value = options[0][1]
        kv = self.query_one("#llama-kv-type", SearchableSelect)
        kv.set_options([("Default (no quantization)", "")] + [(value, value) for value in KV_TYPES])
        kv.value = ""
        load_mode = self.query_one("#llama-load-mode", SearchableSelect)
        load_mode.set_options(list(LOAD_MODES))
        load_mode.value = "none"
        self.query_one("#llama-load-mode-row", Horizontal).styles.display = "none"
        self.query_one("#llama-toolbox-guidance", Vertical).styles.display = "none"
        self.refresh_platform(self.platform_id)
        self.refresh_models()

    def set_platform(self, platform_id: str) -> None:
        self.platform_id = platform_id
        if self.is_mounted:
            self.refresh_platform(platform_id)

    def refresh_platform(self, platform_id: str) -> None:
        toolboxes = [
            toolbox
            for toolbox in self.app.toolbox_catalog.platform_toolboxes(platform_id)
            if toolbox.backend == "llama_cpp" and toolbox.feature_state("server") != "unavailable"
        ]
        select = self.query_one("#llama-image", SearchableSelect)
        select.set_options([
            (
                f"{toolbox.name}{' [experimental]' if toolbox.feature_state('server') == 'experimental' else ''} — {toolbox.image}",
                toolbox.id,
            )
            for toolbox in toolboxes
        ])
        default = load_default_toolbox(
            "llama_cpp", platform_id,
            self.app.toolbox_catalog.platform(platform_id).defaults.get("llama_cpp", ""),
        )
        self._pending_launch_profile = default
        default = self.app.toolbox_catalog.resolve_toolbox_id(default)
        select.value = default if default in {toolbox.id for toolbox in toolboxes} else (toolboxes[0].id if toolboxes else "")

    def refresh_models(self) -> None:
        models = scan_local_models()
        select = self.query_one("#llama-model", SearchableSelect)
        previous = select.value or get_backend_settings("llama_cpp").get("model_path", "")
        select.set_options([(model["name"], model["path"]) for model in models])
        paths = {model["path"] for model in models}
        select.value = previous if previous in paths else (models[0]["path"] if models else "")

    def _selected_toolbox(self):
        toolbox_id = self.query_one("#llama-image", SearchableSelect).value
        toolbox = self.app.toolbox_catalog.toolboxes.get(toolbox_id)
        profile_id = str(self.query_one("#llama-launch-profile", SearchableSelect).value)
        profiles = (toolbox.backend_config or {}).get("launch_profiles", {}) if toolbox else {}
        return apply_launch_profile(toolbox, profile_id if profile_id in profiles else "")

    def refresh_launch_profiles(self) -> None:
        toolbox = self.app.toolbox_catalog.toolboxes.get(self.query_one("#llama-image", SearchableSelect).value)
        profiles = (toolbox.backend_config or {}).get("launch_profiles", {}) if toolbox else {}
        select = self.query_one("#llama-launch-profile", SearchableSelect)
        self.query_one("#llama-launch-profile-row").display = bool(profiles)
        select.set_options([("Model defaults / custom", "")] + [(p["name"], key) for key, p in profiles.items()])
        previous = str(select.value)
        model_path = str(self.query_one("#llama-model", SearchableSelect).value)
        def matches(profile):
            return recommended_use_matches_model(
                profile.get("recommended_use"), self._current_model_config,
                model_path, require_filename=True,
            )
        if self._pending_launch_profile in profiles:
            selected = self._pending_launch_profile
            self._pending_launch_profile = ""
        elif previous in profiles and matches(profiles[previous]):
            selected = previous
        else:
            selected = next((key for key, profile in profiles.items() if matches(profile)), "")
        if str(select.value) != selected:
            select.value = selected

    @on(SearchableSelect.Changed, "#llama-launch-profile")
    def launch_profile_changed(self) -> None:
        self._apply_selected_launch_profile()

    def _effective_mtp_config(self, model_config: dict | None = None) -> dict | None:
        return get_effective_mtp_config(
            self._current_model_config if model_config is None else model_config,
            self._selected_toolbox(),
        )

    def _select_recommended_model_for_toolbox(self) -> bool:
        recommended = get_recommended_use(self._selected_toolbox())
        if not recommended:
            return False
        for model in scan_local_models():
            config = get_model_config(model["path"])
            if recommended_use_matches_model(
                recommended, config, model["path"], require_filename=True
            ):
                select = self.query_one("#llama-model", SearchableSelect)
                if select.value != model["path"]:
                    select.value = model["path"]
                    return True
                return False
        return False

    def _toolbox_pairing_warning(
        self, model_config: dict | None, model_path: str
    ) -> str:
        recommended = get_recommended_use(self._selected_toolbox())
        if not recommended:
            return ""
        if recommended.get("platform_id") != self.platform_id:
            return (
                "This validated profile is supported only on platform "
                f"{recommended['platform_id']}."
            )
        if not recommended_use_matches_model(recommended, model_config):
            return (
                "This profile is validated for "
                f"{recommended['model_display_name']}, not the selected model."
            )
        if not recommended_use_matches_model(
            recommended, model_config, model_path, require_filename=True
        ):
            return (
                "This model family matches, but the tested quant is "
                f"{recommended['model_display_name']}."
            )
        return ""

    def _refresh_toolbox_guidance(self) -> None:
        zone = self.query_one("#llama-toolbox-guidance", Vertical)
        message = self.query_one("#llama-toolbox-guidance-message", Static)
        recommended = get_recommended_use(self._selected_toolbox())
        if not recommended:
            zone.styles.display = "none"
            message.update("")
            return
        zone.styles.display = "block"
        model_path = self.query_one("#llama-model", SearchableSelect).value
        warning = self._toolbox_pairing_warning(
            get_model_config(model_path), model_path
        )
        status = (
            f"WARNING: {warning}"
            if warning
            else "Recommended model and quant selected."
        )
        sidecar_status = ""
        sidecar = recommended.get("sidecar")
        if sidecar:
            sidecar_found = bool(
                get_local_mtp_models([sidecar["filename"]], sidecar["repo"])
            )
            sidecar_status = (
                f" MTP sidecar ready: {sidecar['filename']}."
                if sidecar_found
                else (
                    " MTP sidecar missing. Download "
                    f"{sidecar['repo']} / {sidecar['filename']} from Models."
                )
            )
        message.update(
            "\n".join([
                recommended["message"],
                f"{status}{sidecar_status}",
                "",
                *(f"• {note}" for note in recommended.get("notes", [])),
                f"Guide: {recommended['documentation_url']}",
            ])
        )

    def refresh_model_inventory(self) -> None:
        self.refresh_models()
        self._refresh_mtp_model_options(self._effective_mtp_config(), preserve=True)
        self._refresh_toolbox_guidance()

    @on(Button.Pressed, "#llama-scan-models")
    def scan_pressed(self) -> None:
        self.refresh_models()
        self._refresh_mtp_model_options(self._effective_mtp_config(), preserve=True)
        self._refresh_toolbox_guidance()
        self.notify("Local GGUF directory scanned.")

    def _refresh_mtp_controls(self, mtp: dict | None) -> None:
        mtp_zone = self.query_one("#llama-mtp-zone", Vertical)
        mtp_zone.styles.display = "block" if mtp else "none"
        mode = self.query_one("#llama-mtp-mode", SearchableSelect)
        control_key = (self._selected_model_path, mtp)
        preserve = getattr(self, "_mtp_control_key", None) == control_key
        previous = mode.value
        self._mtp_control_key = control_key
        mode.set_options([("Disabled", "baseline"), ("MTP", "mtp")])
        saved = get_backend_settings("llama_cpp")
        saved = saved if saved.get("model_path") == self._selected_model_path else {}
        if mtp and preserve:
            mode.value = previous
        elif mtp:
            mode.value = saved.get("mtp_mode") if saved.get("mtp_mode") in {"baseline", "mtp"} else "mtp"
            self.query_one("#llama-mtp-draft", Input).value = str(
                saved.get("mtp_draft_tokens", mtp.get("default_draft_n", 2))
            )
            self.query_one("#llama-mtp-np", Input).value = str(
                saved.get("mtp_concurrent_requests", mtp.get("default_np", 1))
            )
        else:
            mode.value = "baseline"
        self._refresh_mtp_model_options(mtp, preserve=preserve or "mtp_mode" in saved)

    def _refresh_mtp_model_options(self, mtp: dict | None, *, preserve: bool = False) -> None:
        mtp_model_row = self.query_one("#llama-mtp-model-row", Horizontal)
        mtp_select = self.query_one("#llama-mtp-model", SearchableSelect)
        previous = mtp_select.value
        external_mtp_filenames = list(mtp.get("draft_models", [])) if mtp else []
        mtp_model_row.styles.display = "block" if external_mtp_filenames else "none"
        if external_mtp_filenames:
            matches = get_local_mtp_models(
                external_mtp_filenames, str(mtp.get("sidecar_repo", ""))
            )
            if not preserve:
                self.query_one("#llama-mtp-mode", SearchableSelect).value = "mtp" if matches else "baseline"
            mtp_select.set_options([(item.name, str(item)) for item in matches])
            paths = {str(item) for item in matches}
            mtp_select.value = previous if preserve and previous in paths else (str(matches[0]) if matches else "")
            self.query_one("#llama-mtp-note", Static).update(
                (
                    f"Using sidecar from {mtp['sidecar_repo']}."
                    if mtp.get("sidecar_repo") and matches
                    else "Select the external MTP GGUF."
                )
                if matches
                else (
                    f"Download the MTP sidecar from {mtp['sidecar_repo']} first."
                    if mtp.get("sidecar_repo")
                    else "No supported external MTP GGUF found under the models directory."
                )
            )
        else:
            mtp_select.set_options([])
            mtp_select.value = ""
            self.query_one("#llama-mtp-note", Static).update("")

    def _refresh_engram_controls(self, config: dict | None, path: str, *, preserve: bool = False) -> None:
        engram = (config or {}).get("engram")
        self.query_one("#llama-engram-zone", Vertical).display = bool(engram)
        select = self.query_one("#llama-engram-model", SearchableSelect)
        previous = select.value
        matches = get_local_engram_models(path, engram["patterns"]) if engram else []
        if engram and engram.get("size_bytes"):
            matches = [file for file in matches if file.stat().st_size == engram["size_bytes"]]
        required = bool(engram and engram.get("required"))
        select.set_options(([] if required else [("Included table", "")]) + [(file.name, str(file)) for file in matches])
        saved = get_backend_settings("llama_cpp")
        saved = saved if saved.get("model_path") == path else {}
        preferred = previous if preserve else saved.get("engram_model_path")
        values = {str(file) for file in matches} | (set() if required else {""})
        select.value = preferred if preferred in values else (str(matches[0]) if required and matches else "")
        self.query_one("#llama-engram-note", Static).update(
            "Download the matching Engram table from Models." if required and not matches else ""
        )

    def _refresh_audio_projector(self, path: str, config: dict) -> None:
        audio = config["audio_projector"]
        matches = [str(item) for item in get_audio_projectors(path, audio)]
        select = self.query_one("#llama-projector", SearchableSelect)
        select.set_options([(item, item) for item in matches])
        if select.value not in matches:
            select.value = matches[0] if len(matches) == 1 else ""
        endpoint = "speech" if config["server_mode"] == "speech" else "transcriptions"
        self.query_one("#llama-projector-note", Static).update(
            f"{config['alias']} · /v1/audio/{endpoint}" if matches
            else f"Download {audio} in Models before starting."
        )

    def _refresh_projector_controls(self, config: dict | None, path: str, *, preserve: bool = False) -> None:
        if (config or {}).get("audio_projector"):
            self.query_one("#llama-projector-zone", Vertical).styles.display = "block"
            self.query_one("#llama-projector-title", Label).update("Audio projector (required)")
            self._refresh_audio_projector(path, config)
            return
        self.query_one("#llama-projector-title", Label).update(
            "Multimodal projector (optional)" if config and config.get("server_mode") == "embedding" else "Vision projector (optional)"
        )
        projector = get_vision_projector_config(config)
        projector_zone = self.query_one("#llama-projector-zone", Vertical)
        projector_select = self.query_one("#llama-projector", SearchableSelect)
        previous = projector_select.value
        projector_zone.styles.display = "block" if projector else "none"
        if projector:
            matches = get_local_vision_projectors(path, projector["patterns"], repo=projector.get("repo", ""))
            if projector.get("size_bytes"):
                matches = [item for item in matches if item.stat().st_size == projector["size_bytes"]]
            key = (path, projector)
            same_model = getattr(self, "_projector_control_key", None) == key
            saved = get_backend_settings("llama_cpp")
            choices = {"", *(str(item) for item in matches)}
            if same_model and previous in choices and (previous or getattr(self, "_projector_available", False)):
                choice = previous
            elif saved.get("model_path") == path and isinstance(saved.get("vision_projector_path"), str):
                choice = saved["vision_projector_path"] if saved["vision_projector_path"] in choices else ""
            else:
                choice = str(matches[0]) if matches and projector.get("default") else ""
            self._projector_control_key = key
            self._projector_available = bool(matches)
            projector_select.set_options([("None (text only)", "")] + [(item.name, str(item)) for item in matches])
            projector_select.value = choice
            self.query_one("#llama-projector-note", Static).update(
                "Select a projector to add --mmproj." if matches else "No matching projector is downloaded beside this model."
            )

        else:
            self._projector_control_key = None
            self._projector_available = False
            projector_select.set_options([])
            projector_select.value = ""

    def _effective_dspark_config(self, config: dict | None) -> dict | None:
        dspark = get_dspark_config(config)
        toolbox = self._selected_toolbox()
        if dspark and dspark.get("toolbox_ids") and (not toolbox or toolbox.id not in dspark["toolbox_ids"]):
            return None
        return dspark

    def _refresh_dspark_controls(self, config: dict | None, *, preserve: bool = False) -> None:
        dspark = self._effective_dspark_config(config)
        self.query_one("#llama-dspark-zone", Vertical).display = bool(dspark)
        select = self.query_one("#llama-dspark-model", SearchableSelect)
        method = self.query_one("#llama-dspark-mode", SearchableSelect)
        previous_model, previous_method = select.value, method.value
        matches = get_local_dspark_models(dspark["patterns"], dspark.get("default_pattern", "")) if dspark else []
        expected = dspark.get("size_bytes") if dspark else None
        if expected:
            matches = [p for p in matches if p.is_file() and p.stat().st_size == expected]
        select.set_options([(item.name, str(item)) for item in matches])
        paths = {str(item) for item in matches}
        select.value = previous_model if preserve and previous_model in paths else (str(matches[0]) if matches else "")
        method.set_options([("Disabled", "baseline"), ("DSpark", "dspark")])
        saved = get_backend_settings("llama_cpp")
        saved = saved if saved.get("model_path") == self._selected_model_path else {}
        preferred = previous_method if preserve else saved.get("dspark_mode")
        method.value = preferred if preferred in {"baseline", "dspark"} else ("dspark" if matches and dspark.get("default_enabled", True) else "baseline")
        if not preserve:
            self.query_one("#llama-dspark-draft", Input).value = str(saved.get("draft_tokens", (dspark or {}).get("default_draft_n", 3)))
            self.query_one("#llama-dspark-ngl", Input).value = str(saved.get("draft_gpu_layers", (dspark or {}).get("default_ngl", 99)))
        self.query_one("#llama-dspark-note", Static).update("Matching drafter available." if matches else "Download the matching DSpark drafter from Models.")

    @on(SearchableSelect.Changed, "#llama-model")
    def model_changed(self, event: SearchableSelect.Changed) -> None:
        path = str(event.value or "")
        config = get_model_config(path)
        if path and path == self._selected_model_path:
            self._current_model_config = config
            self._refresh_mtp_model_options(self._effective_mtp_config(config), preserve=True)
            self._refresh_dspark_controls(config, preserve=True)
            self._refresh_engram_controls(config, path, preserve=True)
            self._refresh_projector_controls(config, path, preserve=True)
            if not (config or {}).get("audio_projector"):
                self._rebuild_extra_args()
            return
        port = self.query_one("#llama-port", Input)
        if port.value == str((self._current_model_config or {}).get("port", 8080)):
            port.value = str((config or {}).get("port", 8080))
        self._selected_model_path = path
        self._current_model_config = config
        self.refresh_launch_profiles()
        embedding = bool(config and config.get("server_mode") == "embedding")
        base = "" if embedding or (config or {}).get("audio_projector") else ("--no-jinja" if config and config.get("no_jinja") else "--jinja")
        self._expected_extra_args = base
        self.query_one("#llama-extra-args", TextArea).text = base

        mtp = self._effective_mtp_config(config)
        self._refresh_mtp_controls(mtp)

        self._refresh_dspark_controls(config)

        self._refresh_projector_controls(config, path)
        self._refresh_engram_controls(config, path)

        profiles = get_inference_profiles(config)
        profile_zone = self.query_one("#llama-profile-zone", Vertical)
        profile_select = self.query_one("#llama-profile", SearchableSelect)
        profile_zone.styles.display = "block" if profiles else "none"
        if profiles:
            names = list(profiles)
            profile_select.set_options([(name, name) for name in names] + ([] if embedding else [("Default (empty)", "Default (empty)")]) + [("Custom", "Custom")])
            profile_select.value = get_default_inference_profile(config) or names[0]
        self.refresh_allocation_profiles()
        self._apply_toolbox_defaults()
        self._rebuild_extra_args()
        self._refresh_toolbox_guidance()

    @on(SearchableSelect.Changed, "#llama-image")
    def image_changed(self) -> None:
        self.refresh_launch_profiles()
        self._apply_selected_launch_profile()

    def _apply_selected_launch_profile(self) -> None:
        self._select_recommended_model_for_toolbox()
        model_path = self.query_one("#llama-model", SearchableSelect).value
        self._current_model_config = get_model_config(model_path)
        self._refresh_dspark_controls(self._current_model_config, preserve=True)
        toolbox = self._selected_toolbox()
        recommended = get_recommended_use(toolbox)
        recommended_is_active = recommended_use_matches_model(
            recommended, self._current_model_config
        )
        toolbox_id = toolbox.id if toolbox else ""
        reset_mtp_defaults = bool(
            recommended_is_active or self._active_recommended_toolbox_id
        )
        self._active_recommended_toolbox_id = (
            toolbox_id if recommended_is_active else ""
        )
        if reset_mtp_defaults:
            self._refresh_mtp_controls(self._effective_mtp_config())
        launch_key = (model_path, toolbox_id, self.query_one("#llama-launch-profile", SearchableSelect).value)
        if getattr(self, "_active_launch_key", None) != launch_key:
            self.refresh_allocation_profiles()
            self._apply_toolbox_defaults()
        self._active_launch_key = launch_key
        self._rebuild_extra_args()
        self._refresh_toolbox_guidance()

    @on(Button.Pressed, "#llama-discover-devices")
    def discover_devices(self) -> None:
        try:
            engine = str(self.query_one("#llama-engine", SearchableSelect).value)
            toolbox = self._selected_toolbox()
            if engine not in {"podman", "docker"} or not toolbox:
                raise ValueError("Select an engine and installed image")
            arguments = upgrade_groups_for_podman(engine, list(self.app.toolbox_catalog.runtime_profiles[toolbox.runtime_profile].engine_args))
            command = [engine, "run", "--rm", "--network=none", *arguments, toolbox.image, "llama-server", "--list-devices"]
            with self.app.suspend():
                output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
            self.query_one("#llama-device-inventory", Static).update(output.strip())
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.notify(f"Device discovery failed: {error}", severity="error")

    def _allocation_profiles(self) -> dict:
        toolbox = self._selected_toolbox()
        if not toolbox:
            return {}
        config = self._current_model_config or {}
        if config.get("audio_projector"):
            profile = config.get("speech_allocations", {}).get(toolbox.id)
            path = self.query_one("#llama-model", SearchableSelect).value
            if profile and os.path.basename(path) == config["recommended_pattern"]:
                return {"speech-pair": profile}
            return {}
        return toolbox.backend_config.get("performance_profiles", {})

    def refresh_allocation_profiles(self) -> None:
        profiles = self._allocation_profiles()
        select = self.query_one("#llama-allocation", SearchableSelect)
        select.set_options([("Everyday · one request at a time", "everyday")] + [(profile["name"], key) for key, profile in profiles.items()])
        select.value = "everyday"

    @on(SearchableSelect.Changed, "#llama-allocation")
    def allocation_changed(self) -> None:
        self._apply_toolbox_defaults()
        self._rebuild_extra_args()

    def _apply_toolbox_defaults(self) -> None:
        if not self.is_mounted:
            return
        toolbox_id = self.query_one("#llama-image", SearchableSelect).value
        toolbox = self._selected_toolbox()
        defaults = get_toolbox_defaults(self._current_model_config, toolbox_id)
        defaults.update(
            get_recommended_server_defaults(toolbox, self._current_model_config)
        )
        allocation = str(self.query_one("#llama-allocation", SearchableSelect).value)
        profile = self._allocation_profiles().get(allocation, {})
        defaults.update(profile.get("server_defaults", {}))
        self.query_one("#llama-allocation-note", Static).update(profile.get("note", "One request at a time for everyday serving."))
        context = defaults.get("context_size", 126976)
        saved = get_backend_settings("llama_cpp")
        if saved.get("model_path") == self._selected_model_path and str(saved.get("context", "")).isdigit() and int(saved["context"]) > 0:
            context = saved["context"]
        self.query_one("#llama-context", Input).value = str(context)
        for control_id, key in (
            ("#llama-batch", "batch_size"),
            ("#llama-ubatch", "ubatch_size"),
            ("#llama-parallel", "parallel_sequences"),
        ):
            value = defaults.get(key)
            self.query_one(control_id, Input).value = str(value) if value is not None else ""
        gpu_layers = defaults.get("gpu_layers", 999)
        self.query_one("#llama-ngl", Input).value = (
            str(gpu_layers) if gpu_layers is not None else ""
        )
        kv_cache_type = str(defaults.get("kv_cache_type", ""))
        self.query_one("#llama-kv-type", SearchableSelect).value = kv_cache_type
        self.query_one("#llama-fa", Checkbox).value = bool(
            defaults.get("flash_attention", True)
        )
        supports_load_mode = bool(toolbox and toolbox.supports_load_mode)
        self.query_one("#llama-load-mode-row", Horizontal).styles.display = (
            "block" if supports_load_mode else "none"
        )
        self.query_one("#llama-no-mmap", Checkbox).styles.display = (
            "none" if supports_load_mode else "block"
        )
        if not supports_load_mode and "load_mode" in defaults:
            self.query_one("#llama-no-mmap", Checkbox).value = defaults["load_mode"] == "none"
        self.query_one("#llama-load-mode", SearchableSelect).value = str(
            defaults.get("load_mode", "none")
        )
        self.query_one("#llama-devices", Input).value = str(
            defaults.get("hip_devices", "")
        )
        self._apply_calibrated_ubatch_defaults()

    def _current_serving_config(self, kv_cache_type: str) -> str:
        dspark = self._effective_dspark_config(self._current_model_config)
        if dspark and self.query_one("#llama-dspark-mode", SearchableSelect).value == "dspark":
            if kv_cache_type == "q8_0":
                return "dspark-vulkan-kv-q8"
            if kv_cache_type == "q4_0":
                return "dspark-vulkan-kv-q4"
            return "dspark"
        mtp = self._effective_mtp_config()
        if mtp and (self.query_one("#llama-mtp-mode", SearchableSelect).value == "mtp"):
            draft = self.query_one("#llama-mtp-draft", Input).value.strip()
            return f"mtp-{draft}" if draft else "mtp"
        return "baseline"

    def _apply_calibrated_ubatch_defaults(self) -> None:
        """Apply only a calibration matching model file and the active launch recipe."""
        if not self.is_mounted:
            return
        toolbox_id = self.query_one("#llama-image", SearchableSelect).value
        model_path = self.query_one("#llama-model", SearchableSelect).value
        toolbox = self._selected_toolbox()
        base_defaults = get_toolbox_defaults(self._current_model_config, toolbox_id)
        base_defaults.update(
            get_recommended_server_defaults(toolbox, self._current_model_config)
        )
        allocation = str(self.query_one("#llama-allocation", SearchableSelect).value)
        allocation_profile = self._allocation_profiles().get(allocation, {})
        base_defaults.update(allocation_profile.get("server_defaults", {}))
        kv_cache_type = (
            self.query_one("#llama-kv-type", SearchableSelect).value
            or "default"
        )
        calibrated = get_calibrated_ubatch_defaults(
            self._current_model_config,
            model_path,
            toolbox_id,
            self._current_serving_config(kv_cache_type),
            kv_cache_type,
        )
        for control_id, key in (
            ("#llama-batch", "batch_size"),
            ("#llama-ubatch", "ubatch_size"),
        ):
            value = calibrated.get(key, base_defaults.get(key))
            self.query_one(control_id, Input).value = str(value) if value is not None else ""

    @on(SearchableSelect.Changed, "#llama-profile")
    @on(SearchableSelect.Changed, "#llama-mtp-mode")
    @on(Input.Changed, "#llama-mtp-draft")
    @on(Input.Changed, "#llama-mtp-np")
    @on(SearchableSelect.Changed, "#llama-dspark-mode")
    @on(Input.Changed, "#llama-dspark-draft")
    @on(Input.Changed, "#llama-dspark-ngl")
    def profile_inputs_changed(self) -> None:
        self._apply_calibrated_ubatch_defaults()
        self._rebuild_extra_args()

    def _rebuild_extra_args(self) -> None:
        if not self.is_mounted:
            return
        config = self._current_model_config
        embedding = bool(config and config.get("server_mode") == "embedding")
        base = "" if embedding or (config or {}).get("audio_projector") else ("--no-jinja" if config and config.get("no_jinja") else "--jinja")
        if (config or {}).get("audio_projector"):
            allocation = self.query_one("#llama-allocation", SearchableSelect).value
            self._expected_extra_args = self._allocation_profiles().get(allocation, {}).get("args", "")
            self.query_one("#llama-extra-args", TextArea).text = self._expected_extra_args
            return
        profile_name = self.query_one("#llama-profile", SearchableSelect).value
        profiles = get_inference_profiles(config)
        toolbox = self._selected_toolbox()
        recommended_defaults = get_recommended_server_defaults(toolbox, config)
        args = " ".join(
            part for part in (base, recommended_defaults.get("extra_args", "")) if part
        )
        note = ""
        if profile_name in profiles:
            profile = profiles[profile_name]
            args = " ".join(
                part
                for part in (
                    base,
                    profile.get("args", ""),
                    recommended_defaults.get("extra_args", ""),
                )
                if part
            )
            note = profile.get("description", "")
        elif profile_name == "Default (empty)":
            note = "No curated sampling parameters."
        elif profile_name == "Custom":
            return
        mtp = self._effective_mtp_config(config)
        if mtp and (self.query_one("#llama-mtp-mode", SearchableSelect).value == "mtp"):
            draft = self.query_one("#llama-mtp-draft", Input).value or "2"
            sequences = self.query_one("#llama-mtp-np", Input).value or "1"
            args += f" {get_mtp_server_args(mtp, draft, sequences)}"
        dspark = self._effective_dspark_config(config)
        if dspark and self.query_one("#llama-dspark-mode", SearchableSelect).value == "dspark":
            draft = self.query_one("#llama-dspark-draft", Input).value or "3"
            draft_ngl = self.query_one("#llama-dspark-ngl", Input).value or "99"
            fit = dspark.get("fit", "off")
            args += (
                f" --spec-type draft-dspark --spec-draft-n-max {draft}"
                f" --fit {fit} -ngld {draft_ngl}"
            )
        self._expected_extra_args = args
        self.query_one("#llama-extra-args", TextArea).text = args
        self.query_one("#llama-profile-note", Static).update(note)

    @on(TextArea.Changed, "#llama-extra-args")
    def extra_args_changed(self, event: TextArea.Changed) -> None:
        if event.text_area is not self.query_one("#llama-extra-args", TextArea):
            return
        if event.text_area.text == self._expected_extra_args:
            return
        profile = self.query_one("#llama-profile", SearchableSelect)
        if get_inference_profiles(self._current_model_config) and profile.value != "Custom":
            profile.value = "Custom"

    @on(SearchableSelect.Changed, "#llama-kv-type")
    def kv_type_changed(self) -> None:
        self._apply_calibrated_ubatch_defaults()

    @on(Button.Pressed, "#llama-start")
    def start_pressed(self) -> None:
        engine = self.query_one("#llama-engine", SearchableSelect).value
        toolbox_id = self.query_one("#llama-image", SearchableSelect).value
        model = self.query_one("#llama-model", SearchableSelect).value
        context = self.query_one("#llama-context", Input).value
        if not engine or toolbox_id not in self.app.toolbox_catalog.toolboxes or not model:
            self.notify("Select an engine, platform image, and local model.", severity="error")
            return
        if not context.isdigit() or int(context) <= 0:
            self.notify("Context must be a positive integer.", severity="error")
            return
        optional_values: dict[str, int | None] = {}
        for key, control_id, label in (
            ("batch_size", "#llama-batch", "Batch size"),
            ("ubatch_size", "#llama-ubatch", "Ubatch size"),
            ("parallel_sequences", "#llama-parallel", "Concurrent requests"),
        ):
            value = self.query_one(control_id, Input).value.strip()
            if value and (not value.isdigit() or int(value) <= 0):
                self.notify(f"{label} must be a positive integer or empty.", severity="error")
                return
            optional_values[key] = int(value) if value else None
        toolbox = self._selected_toolbox()
        config = get_model_config(model)
        if config and config.get("compatible_toolboxes"):
            if not any(value.lower() in toolbox.image.lower() for value in config["compatible_toolboxes"]):
                self.notify("The selected model is not compatible with that image.", severity="error")
                return
        projector = self.query_one("#llama-projector", SearchableSelect).value
        engram = self.query_one("#llama-engram-model", SearchableSelect).value
        if projector and not os.path.isfile(projector):
            self.notify("The selected projector is no longer available.", severity="error")
            return
        dspark = self._effective_dspark_config(config)
        draft_model = ""
        if dspark and self.query_one("#llama-dspark-mode", SearchableSelect).value == "dspark":
            draft_model = self.query_one("#llama-dspark-model", SearchableSelect).value
            if not draft_model or not os.path.isfile(draft_model):
                self.notify("Select a downloaded DSpark drafter.", severity="error")
                return
        mtp_draft_model = ""
        mtp = get_effective_mtp_config(config, toolbox)
        if (
            mtp
            and mtp.get("draft_models")
            and (self.query_one("#llama-mtp-mode", SearchableSelect).value == "mtp")
        ):
            mtp_draft_model = self.query_one("#llama-mtp-model", SearchableSelect).value
            if not mtp_draft_model or not os.path.isfile(mtp_draft_model):
                self.notify(
                    "Select a downloaded external MTP model.",
                    severity="error",
                )
                return
        profile = self.app.toolbox_catalog.runtime_profiles[toolbox.runtime_profile]
        kv_type = self.query_one("#llama-kv-type", SearchableSelect).value
        ngl = self.query_one("#llama-ngl", Input).value.strip()
        if ngl and (not ngl.isdigit() or int(ngl) < 0):
            self.notify(
                "GPU layers must be a non-negative integer or empty.",
                severity="error",
            )
            return
        try:
            command = build_server_cmd(
                engine=engine,
                image=toolbox.image,
                model_path=model,
                context_size=int(context),
                use_fa=self.query_one("#llama-fa", Checkbox).value,
                use_no_mmap=self.query_one("#llama-no-mmap", Checkbox).value,
                custom_args=self.query_one("#llama-extra-args", TextArea).text,
                host=self.query_one("#llama-host", Input).value,
                port=self.query_one("#llama-port", Input).value,
                ngl=int(ngl) if ngl else None,
                hip_devices=self.query_one("#llama-devices", Input).value,
                platform_id=self.platform_id,
                runtime_profile=toolbox.runtime_profile,
                speech_pair=self.query_one("#llama-allocation", SearchableSelect).value == "speech-pair",
                engine_args=list(profile.engine_args),
                environment=get_recommended_server_defaults(toolbox, config).get("environment"),
                kv_cache_type=kv_type,
                supports_load_mode=toolbox.supports_load_mode,
                api_key=self.query_one("#llama-api-key", Input).value,
                vision_projector_path=projector,
                draft_model_path=draft_model,
                mtp_draft_model_path=mtp_draft_model,
                engram_model_path=engram,
                batch_size=optional_values["batch_size"],
                ubatch_size=optional_values["ubatch_size"],
                parallel_sequences=optional_values["parallel_sequences"],
                load_mode=(
                    self.query_one("#llama-load-mode", SearchableSelect).value
                    if toolbox.supports_load_mode
                    else ""
                ),
            )
        except ValueError as error:
            self.notify(str(error), severity="error")
            return
        self._pending_command = command
        preview = redact_command(command)
        warning = self._toolbox_pairing_warning(config, model)
        warning_text = f"\n\nWARNING: {warning}" if warning else ""
        self.app.push_screen(
            ConfirmModal(
                f"Start llama.cpp server?{warning_text}\n\n{shlex.join(preview)}",
                yes_text="Start",
                copy_text=shlex.join(preview),
            ),
            self._start_confirmed,
        )

    def _start_confirmed(self, confirmed: bool) -> None:
        if not confirmed:
            return
        command = self._pending_command
        save_backend_settings("llama_cpp", {
            "model_path": self.query_one("#llama-model", SearchableSelect).value,
            "context": self.query_one("#llama-context", Input).value,
            "mtp_mode": self.query_one("#llama-mtp-mode", SearchableSelect).value,
            "mtp_draft_tokens": self.query_one("#llama-mtp-draft", Input).value,
            "mtp_concurrent_requests": self.query_one("#llama-mtp-np", Input).value,
            "engram_model_path": self.query_one("#llama-engram-model", SearchableSelect).value,
            "vision_projector_path": self.query_one("#llama-projector", SearchableSelect).value if getattr(self, "_projector_available", False) else None,
            "dspark_mode": self.query_one("#llama-dspark-mode", SearchableSelect).value,
            "draft_tokens": self.query_one("#llama-dspark-draft", Input).value,
            "draft_gpu_layers": self.query_one("#llama-dspark-ngl", Input).value,
        })
        preview = redact_command(command)
        with self.app.suspend():
            run_foreground_server(
                command,
                command[0],
                command[command.index("--name") + 1],
                display_command=preview,
            )
