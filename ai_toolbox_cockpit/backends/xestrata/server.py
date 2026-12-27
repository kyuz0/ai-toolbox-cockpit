"""XeStrata image generation and editing on an Intel B70."""
from pathlib import Path
import shlex

from textual import on
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendServerPanel
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.server_process import run_foreground_server
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect
from .model_manager import models_dir, profiles
from .server_runner import CONTAINER_NAME, build_server_cmd


class XeStrataServerPanel(BackendServerPanel):
    backend_label = "XeStrata"
    DEFAULT_CSS = "XeStrataServerPanel .inline-label { width: 23; margin-right: 1; }"
    platform_id = ""

    def compose(self):
        with VerticalScroll():
            yield Label("XeStrata · Intel B70", classes="panel-title")
            yield Static("Local API on 127.0.0.1. Press Ctrl+C to stop.", classes="panel-copy")
            for key, label in [("engine", "Container engine"), ("image", "Toolbox image"),
                               ("model", "Model / quantization")]:
                with Horizontal(classes="inline-row"):
                    yield Label(label, id=f"xestrata-{key}-label", classes="inline-label")
                    yield SearchableSelect(f"Select {label.lower()}", id=f"xestrata-{key}")
            yield Static("Image generation and editing · 8 steps · GPU layers stream from RAM as needed.", classes="panel-copy")
            yield Static("", id="xestrata-api-model", classes="panel-copy")
            for key, label in [("directory", "Models directory"), ("port", "API port"), ("gpu", "GPU index")]:
                with Horizontal(classes="inline-row"):
                    yield Label(label, id=f"xestrata-{key}-label", classes="inline-label")
                    yield Input(id=f"xestrata-{key}")
            yield Static("", id="xestrata-ready", classes="panel-copy")
            yield Button("Start XeStrata", id="xestrata-start", variant="primary")

    def select_widget(self, key):
        return self.query_one(f"#xestrata-{key}", SearchableSelect)

    def field(self, key):
        return self.query_one(f"#xestrata-{key}", Input)

    def on_mount(self):
        self.items = {p.id: p for p in profiles()}
        saved = get_backend_settings("xestrata")
        self.field("gpu").value = str(saved.get("gpu", 0))
        self.current = ""
        engines = [e.value for e in detect_container_engines()]
        for key, options in [
            ("engine", [(e, e) for e in engines]),
            ("model", [(p.name, p.id) for p in self.items.values()]),
        ]:
            control = self.select_widget(key)
            control.set_options(options)
            control.value = saved[key] if saved.get(key) in {v for _, v in options} else (options[0][1] if options else "")
        self.field("port").value = str(saved.get("port", 8093))
        self.field("directory").value = str(models_dir())
        self.saved_dir = models_dir()
        self.set_platform(self.app.active_platform_id)
        self.model_changed()

    def set_platform(self, platform_id):
        self.platform_id = platform_id
        if self.is_mounted:
            items = [t for t in self.app.toolbox_catalog.platform_toolboxes(platform_id) if t.backend == "xestrata"]
            image = self.select_widget("image")
            image.set_options([(t.name, t.id) for t in items])
            image.value = items[0].id if items else ""

    @on(SearchableSelect.Changed, "#xestrata-model")
    def model_changed(self):
        item = self.items.get(self.select_widget("model").value)
        if not item or self.current == item.id:
            return
        self.current = item.id
        self.query_one("#xestrata-api-model", Static).update(f"API model ID · {item.id}")
        self.refresh_model_inventory()

    @on(Input.Changed, "#xestrata-directory")
    def refresh_model_inventory(self):
        if not self.is_mounted or not getattr(self, "current", ""):
            return
        if models_dir() != self.saved_dir:
            self.saved_dir = models_dir()
            self.field("directory").value = str(self.saved_dir)
        path = self.field("directory").value.strip()
        try:
            ready = path and not any(self.items[self.current].incomplete(Path(path).expanduser()))
        except OSError:
            ready = False
        self.query_one("#xestrata-ready", Static).update(
            "Ready" if ready else "Download the image bundle in Models first."
        )

    @on(Button.Pressed, "#xestrata-start")
    def start(self):
        catalog = self.app.toolbox_catalog
        image_id = self.select_widget("image").value
        try:
            toolbox = catalog.toolboxes.get(image_id)
            if not toolbox or toolbox.backend != "xestrata" or image_id not in catalog.platform(self.platform_id).toolbox_ids:
                raise ValueError("Select the Intel B70 XeStrata toolbox")
            directory = self.field("directory").value.strip()
            if not directory:
                raise ValueError("Enter a models directory")
            root = Path(directory).expanduser().resolve()
            port = int(self.field("port").value)
            gpu = int(self.field("gpu").value)
            engine = self.select_widget("engine").value
            item = self.items[self.current]
            self.command = build_server_cmd(
                engine=engine, image=toolbox.image, platform_id=self.platform_id,
                engine_args=catalog.runtime_profiles[toolbox.runtime_profile].engine_args,
                model=item, directory=root, port=port, gpu=gpu,
            )
            self.pending_settings = {"engine": engine, "model": item.id, "models_dir": str(root),
                                     "port": port, "gpu": gpu}
        except (ValueError, OSError) as error:
            self.notify(str(error), severity="error")
            return
        command = shlex.join(self.command)
        self.app.push_screen(ConfirmModal("Start XeStrata?\n\n" + command, yes_text="Start", copy_text=command), self.confirmed)

    def confirmed(self, ok):
        if ok:
            save_backend_settings("xestrata", self.pending_settings)
            with self.app.suspend():
                run_foreground_server(self.command, self.command[0], CONTAINER_NAME)
