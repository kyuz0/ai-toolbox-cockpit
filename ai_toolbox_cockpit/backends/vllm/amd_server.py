"""Backend-owned controls for the vLLM-AMD two-host profile."""
from pathlib import Path
import math

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Input, Label, Collapsible, Button, TextArea

from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect, ConfirmModal
from .amd import AmdNodeOptions, DEFAULT_SPECULATION
from .amd_profiles import profile_for_model, profile_defaults, runtime_profile

DEFAULTS = {
    "role": "head", "coordinator": "", "local_address": "", "control_interface": "",
    "layout": "", "context": "262144", "concurrent_requests": "2", "kv_cache_gib": "2",
    "speculation": DEFAULT_SPECULATION, "draft_tokens": "4", "master_port": "29500",
    "api_host": "127.0.0.1", "api_port": "8080",
    "prompt_token_details": "off", "image_limit": "0",
    "cache": "~/.cache/vllm-amd", "engram_source": "", "draft_directory": "",
}


class AmdPairControls(Vertical):
    DEFAULT_CSS = """
    AmdPairControls { height: auto; }
    AmdPairControls .inline-row { height: 3; }
    AmdPairControls .inline-row .inline-label { width: 24; }
    AmdPairControls Collapsible { height: auto; }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_id = ""
        self.profile_id = "ds41"
        self._loading_model = False

    def _rows(self, rows):
        for key, label in rows:
            with Horizontal(classes="inline-row", id=f"vllm-amd-{key}-row"):
                yield Label(label, id=f"vllm-amd-{key}-label", classes="inline-label")
                if key in {"role", "speculation", "prompt_token_details"}:
                    yield SearchableSelect(f"Select {label.lower()}", id=f"vllm-amd-{key}")
                else:
                    yield Input(value=DEFAULTS[key], id=f"vllm-amd-{key}")

    def compose(self) -> ComposeResult:
        yield Label("Two-host USB4", classes="settings-title")
        yield from self._rows((("role", "Node role"), ("context", "Context length"),
                              ("concurrent_requests", "Concurrent requests")))
        yield from self._rows((("speculation", "Speculative decoding"), ("draft_tokens", "Draft tokens")))
        yield from self._rows((("draft_directory", "DSpark drafter directory"), ("image_limit", "Images per request")))
        with Collapsible(title="Connection", collapsed=False, id="vllm-amd-connection"):
            yield from self._rows((("coordinator", "Coordinator address"),
                                  ("local_address", "Local address"),
                                  ("control_interface", "Control interface"),
                                  ("layout", "USB4 layout file"), ("master_port", "Control port")))
        with Collapsible(title="Advanced", collapsed=True, id="vllm-amd-advanced"):
            yield from self._rows((("prompt_token_details", "Report cache usage"),
                                  ("kv_cache_gib", "KV cache (GiB)"),
                                  ("api_host", "API bind address"), ("api_port", "API port"),
                                  ("cache", "Runtime cache directory"), ("engram_source", "Engram source file")))

    def reveal(self, key):
        widget = self.query_one(f"#vllm-amd-{key}")
        for ancestor in widget.ancestors:
            if isinstance(ancestor, Collapsible):
                ancestor.collapsed = False
        self.call_after_refresh(widget.focus)
        self.call_after_refresh(widget.scroll_visible, animate=False)

    def on_mount(self):
        roles = self.query_one("#vllm-amd-role", SearchableSelect)
        roles.set_options([("API node", "head"), ("Worker", "worker")])
        roles.value = "head"
        modes = self.query_one("#vllm-amd-speculation", SearchableSelect)
        modes.set_options([("Disabled", "baseline"), ("DSpark", "dspark")])
        modes.value = DEFAULT_SPECULATION
        usage = self.query_one("#vllm-amd-prompt_token_details", SearchableSelect)
        usage.set_options([("Disabled", "off"), ("Enabled", "on")])
        usage.value = "off"
        usage.tooltip = "Include cached-token counts in each API response."
        self.query_one("#vllm-amd-image_limit", Input).tooltip = "Set 0 for text-only requests."
        self._update_enabled()

    def select_model(self, model_id: str):
        if self.model_id == model_id:
            self._fill_acquired_draft()
            return
        profile = profile_for_model(model_id)
        self._loading_model = True
        self.model_id = model_id
        self.profile_id = profile["profile_id"]
        settings = get_backend_settings("vllm")
        acquisition = settings.get("amd_acquisition", {}).get(model_id, {})
        draft_id = profile.get('draft_model_id')
        draft_path = settings.get('artifact_paths', {}).get(draft_id, {}).get('source', '') if draft_id else ''
        values = {**DEFAULTS, **profile_defaults(self.profile_id), "context": profile.get("qualified_context", profile_defaults(self.profile_id)["context"]), "role": "worker" if acquisition.get("rank") == 1 else "head",
                  'draft_directory': draft_path,
                  **settings.get("amd_nodes", {}).get(model_id, {})}
        if not str(values['draft_directory']).strip():
            values['draft_directory'] = draft_path
        method = profile["speculation"]["method"]
        modes = self.query_one("#vllm-amd-speculation", SearchableSelect)
        modes.set_options([("Disabled", "baseline"), ("DSpark" if method == "dspark" else "MTP", method)])
        for key in DEFAULTS:
            widget = self.query_one(f"#vllm-amd-{key}")
            widget.value = str(values[key] if values[key] is not None else DEFAULTS[key])
        self._loading_model = False
        self._update_enabled()
        self.query_one("#vllm-amd-connection", Collapsible).collapsed = all(
            str(values[key]).strip() for key in ("coordinator", "local_address", "control_interface", "layout"))

    def _fill_acquired_draft(self):
        draft_id = runtime_profile(self.profile_id).get('draft_model_id')
        field = self.query_one('#vllm-amd-draft_directory', Input)
        if draft_id and not field.value.strip():
            path = get_backend_settings('vllm').get('artifact_paths', {}).get(draft_id, {}).get('source', '')
            if path:
                field.value = path

    def on_show(self):
        if self.is_mounted and self.model_id:
            self._fill_acquired_draft()

    def values(self) -> dict[str, str]:
        return {key: str(self.query_one(f"#vllm-amd-{key}").value) for key in DEFAULTS}

    def _save(self):
        if self.model_id and not self._loading_model:
            nodes = dict(get_backend_settings("vllm").get("amd_nodes", {}))
            nodes[self.model_id] = self.values()
            save_backend_settings("vllm", {"amd_nodes": nodes})

    def _update_enabled(self):
        worker = self.query_one("#vllm-amd-role", SearchableSelect).value == "worker"
        for key in ("api_host", "api_port"):
            self.query_one(f"#vllm-amd-{key}", Input).disabled = worker
        mode = self.query_one("#vllm-amd-speculation", SearchableSelect).value
        enabled = mode in {"dspark", "mtp"}
        self.query_one("#vllm-amd-draft_tokens", Input).disabled = not enabled
        self.query_one("#vllm-amd-draft_tokens-row").display = enabled
        self.query_one("#vllm-amd-draft_directory-row").display = mode == "dspark" and runtime_profile(self.profile_id)["draft_kind"] == "external"
        self.query_one("#vllm-amd-engram_source-row").display = self.profile_id == "ds41"
        self.query_one("#vllm-amd-image_limit-row").display = bool(runtime_profile(self.profile_id).get("image_input"))

    @on(Input.Changed)
    def input_changed(self, event: Input.Changed):
        if (event.input.id or "").startswith("vllm-amd-"):
            self._save()

    @on(SearchableSelect.Changed)
    def selection_changed(self, event: SearchableSelect.Changed):
        if (event.select.id or "").startswith("vllm-amd-"):
            self._update_enabled()
            self._save()

    def options(self) -> AmdNodeOptions:
        if not self.model_id:
            raise ValueError("Select a vLLM-AMD model.")
        values = self.values()
        numbers = ["context", "concurrent_requests", "master_port"]
        if values["role"] == "head":
            numbers.append("api_port")
        if values["speculation"] in {"dspark", "mtp"}:
            numbers.append("draft_tokens")
        parsed = {"api_port": 8080, "draft_tokens": 4}
        for key in numbers:
            text = values[key].strip()
            if not text.isdecimal() or int(text) < 1:
                self.reveal(key)
                label = self.query_one(f"#vllm-amd-{key}-label", Label).render()
                raise ValueError(f"{label} must be a positive integer.")
            parsed[key] = int(text)
            if key in {"master_port", "api_port"} and parsed[key] > 65535:
                self.reveal(key)
                label = self.query_one(f"#vllm-amd-{key}-label", Label).render()
                raise ValueError(f"{label} must be between 1 and 65535.")
        try:
            parsed["kv_cache_gib"] = float(values["kv_cache_gib"].strip())
            if not math.isfinite(parsed["kv_cache_gib"]) or parsed["kv_cache_gib"] <= 0:
                raise ValueError("KV cache must be positive and finite.")
        except ValueError as error:
            self.reveal("kv_cache_gib")
            raise ValueError("Enter a valid KV cache size in GiB.") from error
        if runtime_profile(self.profile_id).get("image_input"):
            image = values["image_limit"].strip()
            if not image.isdecimal():
                self.reveal("image_limit")
                raise ValueError("Images per request must be a nonnegative integer; use 0 for text-only.")
            parsed["image_limit"] = int(image)
        if values["prompt_token_details"] not in {"on", "off"}:
            raise ValueError("Choose Enabled or Disabled for per-request cache usage.")
        return AmdNodeOptions(
            prompt_token_details=values["prompt_token_details"] == "on",
            profile_id=self.profile_id,
            role=values["role"], coordinator=values["coordinator"].strip(),
            local_address=values["local_address"].strip(), control_interface=values["control_interface"].strip(),
            speculation=values["speculation"], api_host=values["api_host"].strip() if values["role"] == "head" else "127.0.0.1", **parsed)

    def paths(self) -> tuple[Path, Path, Path | None]:
        values = self.values()
        for key, label in (("layout", "USB4 layout file"), ("cache", "runtime cache directory")):
            if not values[key].strip():
                self.reveal(key)
                raise ValueError(f"Select the {label}.")
        external = Path(values["engram_source"]).expanduser() if values["engram_source"].strip() else None
        return Path(values["layout"]).expanduser(), Path(values["cache"]).expanduser(), external


def prepare_amd_launch(engine: str, image: str, model_directory: Path, controls: AmdPairControls):
    """Freeze form values and validate this node before showing its command."""
    from dataclasses import dataclass
    from collections.abc import Callable
    from .amd import build_amd_server_cmd
    from .amd_readiness import validate_amd_checkpoint, validate_amd_node, EngramSourceRequired

    @dataclass(frozen=True)
    class LaunchPlan:
        command: list[str]
        preflight: Callable[[], None]

    options = controls.options()
    layout, cache, external = controls.paths()
    model = model_directory.expanduser().resolve()
    draft = None
    if options.speculation == "dspark" and runtime_profile(options.profile_id)["draft_kind"] == "external":
        value = controls.values()["draft_directory"].strip()
        if not value:
            controls.reveal("draft_directory")
            raise ValueError("Select the matching DSpark drafter directory.")
        draft = Path(value).expanduser().resolve()
    checkpoint_args = {"engram_source": external}
    if draft is not None:
        checkpoint_args["draft_directory"] = draft

    def preflight():
        validate_amd_node(options, layout, cache)
        validate_amd_checkpoint(model, options, **checkpoint_args)

    validate_amd_node(options, layout, cache)
    try:
        readiness = validate_amd_checkpoint(model, options, **checkpoint_args)
    except EngramSourceRequired:
        controls.reveal("engram_source")
        raise
    external_mount = external if readiness.external_engram_required else None
    command = build_amd_server_cmd(engine=engine, image=image, model_directory=model,
                                   cache_directory=cache, layout=layout, options=options, engram_source=external_mount,
                                   draft_directory=draft)
    return LaunchPlan(command, preflight)


class AmdLaunchConfirmModal(ConfirmModal):
    """Keep node settings and actions visible while allowing command inspection."""
    DEFAULT_CSS = """
    AmdLaunchConfirmModal { align: center middle; }
    AmdLaunchConfirmModal #confirm_dialog { width: 95%; max-width: 94; height: auto; max-height: 100%; padding: 1; }
    AmdLaunchConfirmModal #confirm_message { height: auto; width: 100%; }
    AmdLaunchConfirmModal Collapsible { height: auto; }
    AmdLaunchConfirmModal TextArea { height: 6; }
    AmdLaunchConfirmModal #confirm_buttons { height: 3; }
    """
    BINDINGS = [("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm_dialog"):
            yield Label(self.message, id="confirm_message")
            with Collapsible(title="Command", collapsed=True, id="vllm-amd-command-details"):
                yield TextArea(self.copy_text or "", read_only=True, show_line_numbers=False)
            with Horizontal(id="confirm_buttons"):
                yield Button("Start", variant="primary", id="btn_yes")
                yield Button("Copy command", id="btn_copy")
                yield Button("Cancel", id="btn_no")

    def action_cancel(self):
        self.dismiss(False)
