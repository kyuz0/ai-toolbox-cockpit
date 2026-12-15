"""Gufo Strix Halo server controls."""

import getpass
import shlex

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, Static, TextArea

from ai_toolbox_cockpit.backends.base import BackendServerPanel
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.server_process import run_foreground_server
from ai_toolbox_cockpit.settings import (
    get_backend_settings,
    load_default_toolbox,
    save_backend_settings,
)
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect

from .model_manager import get_model, load_models, model_status, resolved_files
from .server_runner import effective_image, CONTAINER_NAME, build_server_cmd


class GufoServerPanel(BackendServerPanel):
    backend_label = "Gufo Server"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.platform_id = ""
        self._pending_command: list[str] = []
        self._pending_settings: dict = {}
        self._context_model_id: str | None = None
        self._next_speculation_preference: str | None = None
        self._next_vision_preference: str | None = None

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(self.backend_label, classes="panel-title")
            yield Static(
                "Run local Gufo text, speech-to-text or speech synthesis models.",
                classes="panel-copy",
            )
            for control, label in (
                ("engine", "Engine"),
                ("image", "Image"),
                ("model", "Model / quant"),
                ("speech-device", "Compute device"),
                ("speculation", "Speculative decoding"),
                ("think", "Thinking effort"),
                ("vision", "Image input"),
            ):
                with Horizontal(id=f"gufo-{control}-row", classes="inline-row"):
                    yield Label(label, id=f"gufo-{control}-label", classes="inline-label")
                    yield SearchableSelect(f"Select {label.lower()}", id=f"gufo-{control}")
            for fields in (
                (("host", "Host", "127.0.0.1"), ("port", "Port", "18080")),
                (("context", "Context", "262144"), ("sessions", "Concurrent requests", "1")),
                (("max-tokens", "Maximum output (-1: unlimited)", "32768"), ("max-pending-per-client", "Queued requests / client", "4")),
            ):
                with Horizontal(classes="compact-fields"):
                    for control, label, default in fields:
                        with Vertical(id=f"gufo-{control}-field", classes="compact-field"):
                            yield Label(label, id=f"gufo-{control}-label", classes="field-label")
                            yield Input(value=default, id=f"gufo-{control}")
            with Horizontal(id="gufo-draft-row", classes="compact-fields"):
                with Vertical(classes="compact-field"):
                    yield Label("Speculative draft cap", id="gufo-draft-tokens-label", classes="field-label")
                    yield Input(value="7", id="gufo-draft-tokens")
            with Horizontal(classes="extra-args-row"):
                yield Label("Extra Gufo args", id="gufo-extra-args-label", classes="inline-label")
                yield TextArea(id="gufo-extra-args", soft_wrap=True)
            yield Static(
                "Model files are mounted read-only. Ctrl+C stops the server.",
                classes="panel-copy",
            )
            yield Static("", id="gufo-model-image", classes="panel-copy")
            yield Static("", id="gufo-speech-info", classes="panel-copy")
            yield Static("", id="gufo-npu-setup", classes="panel-copy", markup=False)
            yield Button("Start Gufo", id="gufo-start", variant="primary")

    def on_mount(self) -> None:
        settings = get_backend_settings("gufo")
        device = self.query_one("#gufo-speech-device", SearchableSelect)
        device.set_options([("GPU", "gpu"), ("NPU", "npu")])
        device.value = settings.get("speech_device", "gpu")
        engines = [(engine.value, engine.value) for engine in detect_container_engines()]
        select = self.query_one("#gufo-engine", SearchableSelect)
        select.set_options(engines)
        select.value = (
            settings.get("engine", "")
            if settings.get("engine") in dict(engines)
            else (engines[0][1] if engines else "")
        )
        think = self.query_one("#gufo-think", SearchableSelect)
        thinking_efforts = {
            "off", "auto", "minimal", "low", "medium", "high", "xhigh", "max",
        }
        think.set_options([
            ("Off", "off"),
            ("Model default", "auto"),
            ("Minimal", "minimal"),
            ("Low", "low"),
            ("Medium", "medium"),
            ("High", "high"),
            ("XHigh", "xhigh"),
            ("Max", "max"),
        ])
        thinking_effort = str(settings.get("thinking_effort", ""))
        if thinking_effort not in thinking_efforts:
            # Migrate the former on/off control. Its auto/on states become the
            # new recommended High default; an explicit off remains disabled.
            thinking_effort = "off" if settings.get("think_mode") == "off" else "high"
        think.value = thinking_effort
        for control in (
            "host", "port", "context", "sessions", "max_tokens",
            "max_pending_per_client", "draft_tokens",
        ):
            if control in settings:
                widget_id = control.replace("_", "-")
                self.query_one(f"#gufo-{widget_id}", Input).value = str(settings[control])
        self.query_one("#gufo-extra-args", TextArea).text = str(settings.get("extra_args", ""))
        self.set_platform(self.app.active_platform_id)
        self.refresh_model_inventory()

    def set_platform(self, platform_id: str) -> None:
        self.platform_id = platform_id
        if not self.is_mounted:
            return
        toolboxes = [
            item for item in self.app.toolbox_catalog.platform_toolboxes(platform_id)
            if item.backend == "gufo" and item.feature_state("server") != "unavailable"
        ]
        select = self.query_one("#gufo-image", SearchableSelect)
        select.set_options([(f"{item.name} — {item.image}", item.id) for item in toolboxes])
        default = load_default_toolbox(
            "gufo",
            platform_id,
            self.app.toolbox_catalog.platform(platform_id).defaults.get("gufo", ""),
        )
        ids = {item.id for item in toolboxes}
        select.value = default if default in ids else (toolboxes[0].id if toolboxes else "")
        self.query_one("#gufo-start", Button).disabled = not toolboxes
        self.refresh_model_inventory()

    def refresh_model_inventory(self) -> None:
        if not self.is_mounted:
            return
        settings = get_backend_settings("gufo")
        models = load_models()
        select = self.query_one("#gufo-model", SearchableSelect)
        previous = select.value or settings.get("model_id", "")
        select.set_options([
            (f"{entry['name']} — {model_status(entry)}", entry["id"])
            for entry in models
        ])
        ids = {entry["id"] for entry in models}
        preference = (
            self.query_one("#gufo-speculation", SearchableSelect).value
            if previous and previous == self._context_model_id
            else settings.get("speculation_mode")
        )
        self._next_speculation_preference = (
            str(preference)
            if preference in {"baseline", "mtp", "dflash2", "dspark"}
            else None
        )
        selected_model = next((entry for entry in models if entry["id"] == previous), {})
        if previous and previous == self._context_model_id:
            self._next_vision_preference = self.query_one("#gufo-vision", SearchableSelect).value
        elif selected_model.get("default_vision") and settings.get("vision_model_id") != previous:
            self._next_vision_preference = "on"
        else:
            self._next_vision_preference = "on" if settings.get("vision_enabled", False) else "off"
        select.value = previous if previous in ids else next(
            entry["id"] for entry in models if entry.get("recommended")
        )
        self._refresh_vision(self._next_vision_preference)

    def _refresh_speculation(self, preferred: str | None = None) -> None:
        model_id = self.query_one("#gufo-model", SearchableSelect).value
        try:
            model = get_model(model_id)
        except ValueError:
            model = {}
        pin = model.get("image_pin", {})
        image_info = self.query_one("#gufo-model-image", Static)
        selected = self.app.toolbox_catalog.toolboxes.get(self.query_one("#gufo-image", SearchableSelect).value)
        pinned = bool(selected and pin.get("toolbox_image") == selected.image)
        image_info.display = pinned
        image_info.update("Model image: " + pin.get("image", "") if pinned else "")
        speculation = model.get("speculation")
        options = [("Disabled (baseline)", "baseline")]
        default = "baseline"
        if speculation:
            mode = speculation["mode"]
            label = {"mtp": "MTP", "dflash2": "DFlash2", "dspark": "DSpark"}[mode]
            sidecar_ready = bool(speculation.get("embedded")) or resolved_files(model)["sidecar"] is not None
            options.append((
                f"{label} (embedded" + (f", model-controlled limit {speculation['draft_tokens']}" if speculation.get("draft_tokens") is not None else "") + ")"
                if speculation.get("embedded") else
                f"{label} ({'sidecar ready' if sidecar_ready else 'sidecar missing'})",
                mode,
            ))
            if sidecar_ready:
                default = mode
        draft_tokens = speculation.get("draft_tokens") if speculation else None
        self.query_one("#gufo-draft-row").display = draft_tokens is not None and not speculation.get("embedded")
        if draft_tokens is not None:
            self.query_one("#gufo-draft-tokens", Input).value = str(draft_tokens)
        select = self.query_one("#gufo-speculation", SearchableSelect)
        select.set_options(options)
        values = {value for _, value in options}
        select.value = preferred if preferred in values else default

    def _refresh_vision(self, preferred: str | None = None) -> None:
        model_id = self.query_one("#gufo-model", SearchableSelect).value
        try:
            model = get_model(model_id)
        except ValueError:
            model = {}
        select = self.query_one("#gufo-vision", SearchableSelect)
        previous = select.value
        options = [("Text only", "off")]
        if model.get("vision"):
            ready = resolved_files(model).get("vision") is not None
            options.append((f"Text + images ({'projector ready' if ready else 'projector missing'})", "on"))
        select.set_options(options)
        select.disabled = not model.get("vision")
        value = preferred if preferred is not None else previous
        select.value = value if value in {v for _, v in options} else "off"

    @on(SearchableSelect.Changed, "#gufo-speech-device")
    @on(SearchableSelect.Changed, "#gufo-engine")
    def speech_runtime_changed(self, event: SearchableSelect.Changed) -> None:
        self._update_npu_setup()

    def _update_npu_setup(self) -> None:
        model_id = self.query_one("#gufo-model", SearchableSelect).value
        model = get_model(model_id) if model_id else {}
        npu = model.get("modality") == "tts" or (
            model.get("modality") == "asr"
            and self.query_one("#gufo-speech-device", SearchableSelect).value == "npu"
        )
        note = self.query_one("#gufo-npu-setup", Static)
        note.display = npu and self.query_one("#gufo-engine", SearchableSelect).value == "podman"
        note.update(
            "NPU container memlock: 8 GiB. For rootless Podman, set "
            f"{getpass.getuser()} - memlock unlimited in "
            "/etc/security/limits.d/90-gufo-memlock.conf (sudo required). "
            "Reconnect in a new login before starting Cockpit. "
            "Check ulimit -Hl: unlimited or at least 8388608 KiB."
        )

    @on(SearchableSelect.Changed, "#gufo-model")
    def model_changed(self, event: SearchableSelect.Changed) -> None:
        model_changed = bool(event.value and event.value != self._context_model_id)
        if model_changed:
            model = get_model(event.value)
            settings = get_backend_settings("gufo")
            context = model["context_size"]
            if settings.get("model_id") == event.value:
                context = settings.get("context", context)
            self.query_one("#gufo-context", Input).value = str(context)
            max_tokens = model.get("server_defaults", {}).get("max_tokens", 32768)
            if settings.get("model_id") == event.value:
                max_tokens = settings.get("max_tokens", max_tokens)
            self.query_one("#gufo-max-tokens", Input).value = str(max_tokens)
            self.query_one("#gufo-max-tokens", Input).tooltip = "Use -1 to generate until EOS or the context is full."
            self._context_model_id = event.value
        selected = get_model(event.value) if event.value else {}
        modality = selected.get("modality")
        speech = modality in {"tts", "asr"}
        self.query_one("#gufo-speech-device-row").display = modality == "asr"
        if model_changed:
            self.query_one("#gufo-speech-device", SearchableSelect).value = (
                settings.get("speech_device", selected.get("speech_device", "gpu"))
                if settings.get("model_id") == event.value else selected.get("speech_device", "gpu")
            )
        self.query_one("#gufo-context-label", Label).update("Context per audio chunk" if modality == "asr" else "Context")
        for control in ("speculation", "think", "vision"):
            self.query_one(f"#gufo-{control}-row").display = not speech
        for control in ("sessions", "max-tokens", "max-pending-per-client"):
            self.query_one(f"#gufo-{control}-field").display = not speech
        info = self.query_one("#gufo-speech-info", Static)
        info.display = speech
        info.update(
            "Upload audio to /v1/audio/transcriptions. Live audio: /v1/realtime?intent=transcription."
            if modality == "asr" else "NPU speech: send text and a voice description to /v1/audio/speech."
        )
        self._update_npu_setup()
        if model_changed:
            default_port = "18082" if modality == "asr" else "18081" if speech else "18080"
            if settings.get("model_id") != event.value:
                self.query_one("#gufo-port", Input).value = default_port
        preference = self._next_speculation_preference
        self._next_speculation_preference = None
        if model_changed and settings.get("model_id") == event.value:
            preference = settings.get("speculation_mode", preference)
        elif preference is None and not model_changed:
            preference = self.query_one("#gufo-speculation", SearchableSelect).value
        self._refresh_speculation(preference)
        vision_preference = self._next_vision_preference
        self._next_vision_preference = None
        if model_changed:
            selected_model = get_model(event.value)
            if selected_model.get("default_vision"):
                vision_preference = ("on" if settings.get("vision_enabled") else "off") if settings.get("vision_model_id") == event.value else "on"
        self._refresh_vision(vision_preference)

    @on(Button.Pressed, "#gufo-start")
    def start_pressed(self) -> None:
        toolbox_id = self.query_one("#gufo-image", SearchableSelect).value
        toolbox = self.app.toolbox_catalog.toolboxes.get(toolbox_id)
        if (
            not toolbox or toolbox.backend != "gufo"
            or toolbox_id not in self.app.toolbox_catalog.platform(self.platform_id).toolbox_ids
        ):
            self.notify("Select the Gufo image for Strix Halo.", severity="error")
            return
        try:
            values = {
                key: self.query_one(f"#gufo-{key.replace('_', '-')}", Input).value.strip()
                for key in (
                    "host", "port", "context", "sessions", "max_tokens",
                    "max_pending_per_client",
                )
            }
            engine = self.query_one("#gufo-engine", SearchableSelect).value
            model_id = self.query_one("#gufo-model", SearchableSelect).value
            speculation_mode = self.query_one("#gufo-speculation", SearchableSelect).value
            thinking_effort = self.query_one("#gufo-think", SearchableSelect).value
            vision_enabled = self.query_one("#gufo-vision", SearchableSelect).value == "on"
            extra_args = self.query_one("#gufo-extra-args", TextArea).text.strip()
            if self.query_one("#gufo-draft-row").display:
                values["draft_tokens"] = self.query_one("#gufo-draft-tokens", Input).value.strip()
            speech = get_model(model_id).get("modality") in {"tts", "asr"}
            speech_device = self.query_one("#gufo-speech-device", SearchableSelect).value
            if speech:
                speculation_mode, thinking_effort, vision_enabled = "baseline", "auto", False
                values.update(sessions="1", max_tokens="-1", max_pending_per_client="4")
            self._pending_command = build_server_cmd(
                engine=engine,
                image=toolbox.image,
                engine_args=list(
                    self.app.toolbox_catalog.runtime_profiles[toolbox.runtime_profile].engine_args
                ),
                platform_id=self.platform_id,
                model_id=model_id,
                speculation_mode=speculation_mode,
                host=values["host"],
                port=int(values["port"]),
                context_size=int(values["context"]),
                sessions=int(values["sessions"]),
                max_tokens=int(values["max_tokens"]),
                thinking_effort=thinking_effort,
                vision_enabled=vision_enabled,
                max_pending_per_client=int(values["max_pending_per_client"]),
                draft_tokens=int(values["draft_tokens"]) if "draft_tokens" in values else None,
                extra_args=extra_args,
                speech_device=speech_device,
            )
            self._pending_settings = {"vision_model_id": model_id,
                **values,
                "engine": engine,
                "model_id": model_id,
                "speculation_mode": speculation_mode,
                "thinking_effort": thinking_effort,
                "vision_enabled": vision_enabled,
                "extra_args": extra_args,
                "speech_device": speech_device,
            }
            self.apply_container_args(self._pending_command)
        except (ValueError, OSError) as error:
            self.notify(str(error), severity="error", timeout=10)
            return
        self.app.push_screen(
            ConfirmModal(
                "Start the experimental Gufo server?\n\n"
                f"{shlex.join(self._pending_command)}",
                yes_text="Start",
                copy_text=shlex.join(self._pending_command),
            ),
            self._start_confirmed,
        )

    def _start_confirmed(self, confirmed: bool) -> None:
        if not confirmed:
            return
        if not save_backend_settings("gufo", self._pending_settings):
            self.notify("Could not save settings; using them for this session.", severity="warning")
        command = self._pending_command
        with self.app.suspend():
            run_foreground_server(command, command[0], command[command.index("--name") + 1])
