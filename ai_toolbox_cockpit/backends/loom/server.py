"""Standalone Loom server controls."""
import shlex
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendServerPanel
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.server_process import run_foreground_server
from ai_toolbox_cockpit.settings import get_backend_settings, load_default_toolbox, save_backend_settings
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect
from .model_manager import get_bundle, get_models_dir, incomplete_files, load_bundles, save_models_dir
from .server_runner import CONTAINER_NAME, build_server_cmd, effective_image


class LoomServerPanel(BackendServerPanel):
    backend_label = "Loom Server"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.platform_id = ""
        self._pending_command = []
        self._pending_settings = {}
        self._current_model = ""

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(self.backend_label, classes="panel-title")
            yield Static("Standalone Loom on Strix Halo. Select a model package downloaded in Models. "
                         "The native chat API and dashboard use the selected port.", classes="panel-copy")
            for control, label in [("engine", "Container engine"), ("image", "Image"), ("model", "Model package")]:
                with Horizontal(classes="inline-row"):
                    yield Label(label, id="loom-" + control + "-label", classes="inline-label")
                    yield SearchableSelect("Select " + label.lower(), id="loom-" + control)
            yield Static("", id="loom-image-ref", classes="panel-copy")
            with Horizontal(classes="inline-row"):
                yield Label("Models directory", id="loom-server-dir-label", classes="inline-label")
                yield Input(value=str(get_models_dir()), id="loom-server-dir")
                yield Button("Save Path", id="loom-save-path")
                yield Button("Scan Local", id="loom-scan")
            with Horizontal(classes="compact-fields"):
                for control, label, value in [("host", "Host", "127.0.0.1"), ("port", "Port", "8000"),
                                               ("context", "Context length", "")]:
                    with Vertical(classes="compact-field"):
                        yield Label(label, id="loom-" + control + "-label", classes="field-label")
                        yield Input(value=value, placeholder="1048576" if control == "context" else "", id="loom-" + control)
            with Horizontal(classes="inline-row"):
                yield Label("Memory backing", id="loom-pool-backing-label", classes="inline-label")
                yield SearchableSelect("Select memory backing", id="loom-pool-backing")
            with Horizontal(classes="inline-row"):
                yield Label("Image input", classes="inline-label")
                yield Static("Text only", id="loom-vision")
            with Vertical(classes="model-zone"):
                yield Label("Speculative decoding", classes="zone-title")
                with Horizontal(classes="inline-row"):
                    yield Label("Method", id="loom-speculation-label", classes="inline-label")
                    yield SearchableSelect("Select method", id="loom-speculation")
                with Horizontal(classes="inline-row"):
                    yield Label("Draft tokens", id="loom-draft-tokens-label", classes="inline-label")
                    yield Input(placeholder="Auto", id="loom-draft-tokens")
            yield Static("Chat clients can set temperature and reasoning_effort. "
                         "The native sampler considers up to 64 candidates. Ctrl+C stops the server.", classes="panel-copy")
            yield Button("Start Loom", id="loom-start", variant="primary")

    def on_mount(self):
        settings = get_backend_settings("loom")
        engines = [(x.value, x.value) for x in detect_container_engines()]
        select = self.query_one("#loom-engine", SearchableSelect); select.set_options(engines)
        select.value = settings.get("engine") if settings.get("engine") in dict(engines) else (engines[0][1] if engines else "")
        for key, choices, default in [
            ("speculation", [("DSpark (adaptive)", "dspark"), ("Disabled", "disabled")], "dspark"),
            ("pool-backing", [("Elastic", "elastic"), ("Fixed", "fixed")], "elastic")]:
            select = self.query_one("#loom-" + key, SearchableSelect); select.set_options(choices)
            value = settings.get(key, default); select.value = value if value in {v for _, v in choices} else default
        for key in ("host", "port", "context", "draft-tokens"):
            if key in settings: self.query_one("#loom-" + key, Input).value = str(settings[key])
        self.set_platform(self.app.active_platform_id)
        self.refresh_model_inventory()

    def set_platform(self, platform_id):
        self.platform_id = platform_id
        if not self.is_mounted: return
        images = [x for x in self.app.toolbox_catalog.platform_toolboxes(platform_id) if x.backend == "loom"]
        select = self.query_one("#loom-image", SearchableSelect)
        select.set_options([(x.name + " — " + x.image, x.id) for x in images])
        default = load_default_toolbox("loom", platform_id, self.app.toolbox_catalog.platform(platform_id).defaults.get("loom", ""))
        select.value = default if default in {x.id for x in images} else (images[0].id if images else "")
        self.query_one("#loom-start", Button).disabled = not images

    def refresh_model_inventory(self):
        directory = get_models_dir(); self.query_one("#loom-server-dir", Input).value = str(directory)
        select = self.query_one("#loom-model", SearchableSelect)
        previous = select.value or get_backend_settings("loom").get("model_id", "")
        bundles = load_bundles()
        select.set_options([(x["name"] + (" — download required" if incomplete_files(x, directory) else " — ready"), x["id"]) for x in bundles])
        select.value = previous if previous in {x["id"] for x in bundles} else bundles[0]["id"]

    @on(SearchableSelect.Changed, "#loom-model")
    def model_changed(self, event):
        if not event.value or event.value == self._current_model:
            return
        model = get_bundle(event.value)
        settings = get_backend_settings("loom")
        same_saved_model = settings.get("model_id", load_bundles()[0]["id"]) == event.value
        method = model.get("speculation", "dspark")
        choices = [("MTP" if method == "mtp" else "DSpark (adaptive)", method), ("Disabled", "disabled")]
        select = self.query_one("#loom-speculation", SearchableSelect)
        saved = settings.get("speculation", method) if same_saved_model else method
        select.set_options(choices)
        select.value = saved if saved in {"disabled", method} else method
        draft = settings.get("draft-tokens", "") if same_saved_model else str(model.get("draft_tokens", ""))
        self.query_one("#loom-draft-tokens", Input).value = draft
        self.query_one("#loom-vision", Static).update("Text + images" if model.get("vision") else "Text only")
        self.query_one("#loom-context", Input).placeholder = str(model["context_size"])
        self.query_one("#loom-pool-backing", SearchableSelect).value = settings.get("pool-backing", model.get("pool_backing", "elastic")) if same_saved_model else model.get("pool_backing", "elastic")
        self._current_model = event.value
        self.update_image_ref()

    @on(SearchableSelect.Changed, "#loom-image")
    def update_image_ref(self):
        model_id = self.query_one("#loom-model", SearchableSelect).value
        image_id = self.query_one("#loom-image", SearchableSelect).value
        toolbox = self.app.toolbox_catalog.toolboxes.get(image_id)
        if model_id and toolbox:
            self.query_one("#loom-image-ref", Static).update(effective_image(toolbox.image, get_bundle(model_id)))

    @on(SearchableSelect.Changed, "#loom-speculation")
    def speculation_changed(self):
        self.query_one("#loom-draft-tokens", Input).disabled = self.query_one("#loom-speculation", SearchableSelect).value == "disabled"

    @on(Button.Pressed, "#loom-save-path")
    def save_path(self):
        if save_models_dir(self.query_one("#loom-server-dir", Input).value.strip()): self.refresh_model_inventory()
        else: self.notify("Could not create or save that directory.", severity="error")

    @on(Button.Pressed, "#loom-scan")
    def scan(self): self.refresh_model_inventory()

    @on(Button.Pressed, "#loom-start")
    def start(self):
        toolbox_id = self.query_one("#loom-image", SearchableSelect).value
        toolbox = self.app.toolbox_catalog.toolboxes.get(toolbox_id)
        if not toolbox or toolbox.backend != "loom" or toolbox_id not in self.app.toolbox_catalog.platform(self.platform_id).toolbox_ids:
            self.notify("Select a Loom image for Strix Halo.", severity="error"); return
        try:
            values = {k: self.query_one("#loom-" + k, Input).value.strip() for k in ("host", "port", "context", "draft-tokens")}
            engine = self.query_one("#loom-engine", SearchableSelect).value
            model = self.query_one("#loom-model", SearchableSelect).value
            speculation = self.query_one("#loom-speculation", SearchableSelect).value
            pool = self.query_one("#loom-pool-backing", SearchableSelect).value
            directory = self.query_one("#loom-server-dir", Input).value.strip()
            if not directory: raise ValueError("Enter a models directory.")
            self._pending_command = build_server_cmd(engine=engine, image=toolbox.image,
                engine_args=list(self.app.toolbox_catalog.runtime_profiles[toolbox.runtime_profile].engine_args),
                platform_id=self.platform_id, model_id=model, models_dir=directory, host=values["host"],
                port=int(values["port"]), context_size=int(values["context"]) if values["context"] else None,
                speculation=speculation, draft_tokens=int(values["draft-tokens"]) if speculation != "disabled" and values["draft-tokens"] else None,
                pool_backing=pool)
            self._pending_settings = {**values, "engine": engine, "model_id": model, "speculation": speculation,
                                      "pool-backing": pool, "models_dir": directory}
            self.apply_container_args(self._pending_command)
        except (ValueError, OSError) as error:
            self.notify(str(error), severity="error"); return
        self.app.push_screen(ConfirmModal("Start Loom?\n\n" + shlex.join(self._pending_command), yes_text="Start",
                                         copy_text=shlex.join(self._pending_command)), self._confirmed)

    def _confirmed(self, confirmed):
        if not confirmed: return
        if not save_backend_settings("loom", self._pending_settings):
            self.notify("Could not save settings; using them for this session.", severity="warning")
        command = self._pending_command
        with self.app.suspend(): run_foreground_server(command, command[0], CONTAINER_NAME)
