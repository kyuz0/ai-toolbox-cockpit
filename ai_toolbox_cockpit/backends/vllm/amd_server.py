"""Backend-owned controls for the vLLM-AMD two-host profile."""
from pathlib import Path
import asyncio
import ipaddress
import json
import math

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Input, Label, Collapsible, Button, TextArea

from ai_toolbox_cockpit.settings import config_path, get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect, ConfirmModal
from .amd import AmdNodeOptions, DEFAULT_SPECULATION
from .amd_profiles import profile_for_model, profile_defaults, runtime_profile
from .amd_discovery import LocalSetup, discover_local_setup, prepared_rank

SETUP_GUIDE = 'https://github.com/kyuz0/ai-toolbox-cockpit/blob/main/docs/VLLM_AMD.md'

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
    AmdPairControls .inline-row > Input { height: 1 !important; border: none !important; padding: 0 1; background: #25292e; }
    AmdPairControls .inline-row > Input:focus { background: #34383d; }
    AmdPairControls .inline-row SearchableSelect { height: 1 !important; padding: 0; }
    AmdPairControls Collapsible { height: auto; border: none; padding: 0; margin: 0 1; }
    AmdPairControls .settings-title { margin: 1 1; }
    AmdPairControls .setup-note { width: 1fr; height: auto; margin: 0 1; }
    AmdPairControls .setup-actions { height: 1; margin: 1 1; }
    AmdPairControls .setup-actions Button { width: auto; min-width: 0; height: 1; border: none; padding: 0 1; }
    AmdPairControls #vllm-amd-guide { height: 1; width: auto; }
    .compact-amd-server #title-banner, .compact-amd-server ServersView > .view-note,
    .compact-amd-server #vllm-server-title, .compact-amd-server #vllm-server-summary { display: none; }
    .compact-amd-server #platform-row { margin: 0 2; }
    .compact-amd-server #server-backend-row { height: 1; margin: 0 1 1 1; }
    .compact-amd-server #server-panel-vllm .inline-row > .inline-label { width: 24; }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_id = ""
        self.profile_id = "ds41"
        self._loading_model = False
        self._detected_values = {}
        self._addresses = {}
        self._discovery_generation = 0
        self._usb_note = 'Select a model to detect this computer’s connections.'
        self._lan_note = ''

    def _rows(self, rows):
        for key, label in rows:
            with Horizontal(classes="inline-row", id=f"vllm-amd-{key}-row"):
                yield Label(label, id=f"vllm-amd-{key}-label", classes="inline-label")
                if key in {"role", "speculation", "prompt_token_details"}:
                    yield SearchableSelect(f"Select {label.lower()}", id=f"vllm-amd-{key}")
                else:
                    placeholders = {'coordinator': 'LAN IPv4 shown on the API node',
                                    'local_address': 'Detected from this computer',
                                    'control_interface': 'Detected Ethernet interface',
                                    'layout': 'Detected automatically; manual override optional'}
                    yield Input(value=DEFAULTS[key], placeholder=placeholders.get(key, ''), id=f"vllm-amd-{key}")

    def compose(self) -> ComposeResult:
        yield Label("Two-computer USB4 setup", classes="settings-title")
        yield from self._rows((("role", "Node role"),))
        yield Label('', classes='setup-note', id='vllm-amd-role-help')
        with Horizontal(classes='inline-row'):
            yield Label('This computer’s LAN', classes='inline-label', id='vllm-amd-lan-label')
            yield SearchableSelect('Choose an Ethernet IPv4 connection', id='vllm-amd-lan')
        yield from self._rows((("coordinator", "API node LAN address"),))
        with Horizontal(classes='setup-actions'):
            yield Button('Detect local setup', id='vllm-amd-detect')
            yield Button('Copy API address', id='vllm-amd-copy-address')
        yield Label('', classes='setup-note', id='vllm-amd-discovery-status', markup=False)
        with Collapsible(title="Connection details", collapsed=False, id="vllm-amd-connection"):
            yield from self._rows((("local_address", "This computer’s LAN IP"),
                                  ("control_interface", "LAN interface"),
                                  ("layout", "USB4 layout file"), ("master_port", "Control port")))
            yield Label('Use the same control port on both computers. The USB4 layout describes local streams; Cockpit can create it from the existing host setup. Clear a field and detect again to use automatic values.', classes='setup-note')
        yield Label('Model settings', classes='settings-title')
        yield from self._rows((("context", "Context length"), ("concurrent_requests", "Concurrent requests")))
        yield from self._rows((("speculation", "Speculative decoding"), ("draft_tokens", "Draft tokens")))
        yield from self._rows((("draft_directory", "DSpark drafter directory"), ("image_limit", "Images per request")))
        with Collapsible(title="Advanced", collapsed=True, id="vllm-amd-advanced"):
            yield from self._rows((("prompt_token_details", "Report cache usage"),
                                  ("kv_cache_gib", "KV cache (GiB)"),
                                  ("api_host", "HTTP listen address"), ("api_port", "API port"),
                                  ("cache", "Runtime cache directory"), ("engram_source", "Engram source file")))
            yield Label('HTTP listen address is separate from the API node’s LAN address above. With 127.0.0.1, clients on another computer need an SSH forward. The worker has no HTTP listener.', classes='setup-note')
        with Collapsible(title='How to start both computers', collapsed=True, id='vllm-amd-instructions'):
            yield Label('Connect the computers with two USB4 cables and an Ethernet LAN connection. Each Start starts only this computer.', classes='setup-note', id='vllm-amd-setup-note')
            yield Label('1. Pull the same vLLM-AMD toolbox and select the same model on both computers. In Models, download and prepare each computer’s matching API node or Worker checkpoint.\n2. Choose API node on the first computer and Worker on the second. Detect local setup on each. Copy the API node’s LAN address into the worker. Match the model, context, concurrent requests, speculative decoding and control port.\n3. Start the API node, then start the worker immediately. Do not wait for the API node to become ready first. Keep both terminal windows open; large models can take several minutes to load.\n4. Connect your client to the HTTP API on the API node. A client on another computer needs an SSH forward when it listens on 127.0.0.1.\n\nIf USB4 streams are missing, complete the host setup from the guide on both computers. Detection never installs drivers or changes networking.', classes='setup-note')
            yield Button('Copy USB4 setup guide link', id='vllm-amd-guide')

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

    def select_model(self, model_id: str, directory: str = ""):
        if self.model_id == model_id:
            self._fill_acquired_draft()
            self._refresh_automatic_role()
            self.detect_local_setup()
            return
        profile = profile_for_model(model_id)
        self._loading_model = True
        self.model_id = model_id
        self.profile_id = profile["profile_id"]
        settings = get_backend_settings("vllm")
        acquisition = settings.get("amd_acquisition", {}).get(model_id, {})
        saved = settings.get('amd_nodes', {}).get(model_id, {})
        self._detected_values = dict(settings.get('amd_detected_values', {}).get(model_id, {}))
        rank = prepared_rank(settings.get('artifact_paths', {}).get(model_id, {}))
        if rank is None and self.profile_id == "ds411214":
            rank = prepared_rank({"prepared": directory})
        if rank is None:
            rank = acquisition.get('rank')
        draft_id = profile.get('draft_model_id')
        draft_path = settings.get('artifact_paths', {}).get(draft_id, {}).get('source', '') if draft_id else ''
        values = {**DEFAULTS, **profile_defaults(self.profile_id), "context": profile.get("qualified_context", profile_defaults(self.profile_id)["context"]), "role": "worker" if rank == 1 else "head",
                  'prompt_token_details': 'on' if self.profile_id == 'ds411214' else DEFAULTS['prompt_token_details'],
                  'draft_directory': draft_path,
                  **saved}
        if 'role' not in saved or saved.get('role') == self._detected_values.get('role'):
            values['role'] = 'worker' if rank == 1 else 'head'
            self._detected_values['role'] = values['role']
        if values['role'] == 'worker' and values['coordinator'] == self._detected_values.get('coordinator'):
            values['coordinator'] = ''
            self._detected_values['coordinator'] = ''
        if not str(values['draft_directory']).strip():
            values['draft_directory'] = draft_path
        method = profile["speculation"]["method"]
        modes = self.query_one("#vllm-amd-speculation", SearchableSelect)
        modes.set_options([("Disabled", "baseline"), ("DSpark" if method == "dspark" else "MTP", method)])
        for key in DEFAULTS:
            widget = self.query_one(f"#vllm-amd-{key}")
            with widget.prevent(SearchableSelect.Changed):
                widget.value = str(values[key] if values[key] is not None else DEFAULTS[key])
        self._loading_model = False
        self._update_enabled()
        self.query_one("#vllm-amd-connection", Collapsible).collapsed = all(
            str(values[key]).strip() for key in ("coordinator", "local_address", "control_interface", "layout"))
        self.detect_local_setup()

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
            self._refresh_automatic_role()
            self.detect_local_setup()

    def _refresh_automatic_role(self):
        role = self.query_one('#vllm-amd-role', SearchableSelect)
        if role.value != self._detected_values.get('role'):
            return
        settings = get_backend_settings('vllm')
        rank = prepared_rank(settings.get('artifact_paths', {}).get(self.model_id, {}))
        if rank is None:
            rank = settings.get('amd_acquisition', {}).get(self.model_id, {}).get('rank')
        if rank not in (0, 1):
            return
        value = 'worker' if rank == 1 else 'head'
        if role.value != value:
            with role.prevent(SearchableSelect.Changed):
                role.value = value
            self._detected_values['role'] = value
            if value == 'worker' and self._automatic('coordinator'):
                self._set_detected('coordinator', '')
            self._fill_head_address()
            self._update_enabled()
            self._save()

    def values(self) -> dict[str, str]:
        return {key: str(self.query_one(f"#vllm-amd-{key}").value) for key in DEFAULTS}

    def _save(self, changed_key=None):
        if self.model_id and not self._loading_model:
            values = self.values()
            if changed_key in self._detected_values and values.get(changed_key) != self._detected_values[changed_key]:
                self._detected_values.pop(changed_key, None)
            nodes = dict(get_backend_settings("vllm").get("amd_nodes", {}))
            nodes[self.model_id] = values
            detected = dict(get_backend_settings('vllm').get('amd_detected_values', {}))
            detected[self.model_id] = self._detected_values.copy()
            save_backend_settings("vllm", {"amd_nodes": nodes, 'amd_detected_values': detected})

    def _automatic(self, key):
        value = self.query_one('#vllm-amd-'+key, Input).value
        return not value.strip() or value == self._detected_values.get(key)

    def _set_detected(self, key, value):
        self._detected_values[key] = value
        self.query_one('#vllm-amd-'+key, Input).value = value

    def detect_local_setup(self):
        if not self.model_id or not self.is_mounted or not self.app.is_running:
            return
        self._discovery_generation += 1
        generation, model_id = self._discovery_generation, self.model_id

        async def discover():
            result = await asyncio.to_thread(discover_local_setup)
            if not self.is_mounted or not self.app.is_running:
                return
            if self.model_id == model_id and generation == self._discovery_generation:
                self._apply_discovery(result)

        self.run_worker(discover, group='vllm-amd-discovery', exclusive=True)

    def _apply_discovery(self, result: LocalSetup):
        self._addresses = {item.value: item for item in result.addresses}
        selector = self.query_one('#vllm-amd-lan', SearchableSelect)
        selector.set_options([(f'{item.interface} · {item.address}', item.value) for item in result.addresses])
        values = self.values()
        candidates = list(result.addresses)
        for key, attribute in (('control_interface', 'interface'), ('local_address', 'address')):
            if values[key].strip() and not self._automatic(key):
                candidates = [item for item in candidates if getattr(item, attribute) == values[key]]
        if len(candidates) > 1 and values['control_interface']:
            preferred = [item for item in candidates if item.interface == values['control_interface']]
            if preferred:
                candidates = preferred
        if len(candidates) > 1:
            preferred = [item for item in candidates if item.address == values['local_address']]
            if preferred:
                candidates = preferred
        if len(candidates) == 1:
            choice = candidates[0]
            for key, value in (('control_interface', choice.interface), ('local_address', choice.address)):
                if self._automatic(key):
                    self._set_detected(key, value)
            with selector.prevent(SearchableSelect.Changed):
                selector.value = choice.value
        else:
            with selector.prevent(SearchableSelect.Changed):
                selector.value = ''
            for key in ('control_interface', 'local_address'):
                if self._automatic(key):
                    self._set_detected(key, '')
            if self._automatic('coordinator'):
                self._set_detected('coordinator', '')
        if result.layout and self._automatic('layout'):
            path = config_path().parent/'vllm-amd'/'usb4-layout.json'
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                text = json.dumps(result.layout, indent=2)+'\n'
                if not path.exists() or path.read_text() != text:
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(text)
                    temporary.replace(path)
                self._set_detected('layout', str(path))
            except OSError:
                self._usb_note = 'Could not save the detected USB4 layout. Choose a writable layout in Connection details.'
            else:
                self._usb_note = result.usb_note
        else:
            self._usb_note = result.usb_note
            if not result.layout and self._automatic('layout'):
                self._set_detected('layout', '')
        self._lan_note = result.lan_note
        if len(candidates) > 1:
            self._lan_note = 'Choose this computer’s Ethernet IPv4 connection from the LAN list.'
        elif not candidates and result.addresses and values['local_address']:
            self._lan_note = 'Saved LAN details were not found locally. Review Connection details or choose a LAN connection.'
        self._fill_head_address()
        self._save()
        self._update_setup_help()
        self.query_one('#vllm-amd-connection', Collapsible).collapsed = bool(result.layout) and all(
            self.values()[key].strip() for key in ('local_address','control_interface','layout'))

    def _fill_head_address(self):
        if self.query_one('#vllm-amd-role', SearchableSelect).value == 'head' and self._automatic('coordinator'):
            local = self.query_one('#vllm-amd-local_address', Input).value
            if local:
                self._set_detected('coordinator', local)

    def _update_setup_help(self):
        worker = self.query_one('#vllm-amd-role', SearchableSelect).value == 'worker'
        self.query_one('#vllm-amd-role-help', Label).update(
            'Paste the API node’s LAN address below. This worker has no HTTP API.' if worker else
            'Start this API node, then the worker immediately.')
        self.query_one('#vllm-amd-coordinator', Input).tooltip = (
            'Paste the address from Copy API address on the first computer. Use that same API node address on both.' if worker else
            'Use this computer’s LAN address here. Copy it to the worker; it is separate from the HTTP listen address.')
        self.query_one('#vllm-amd-copy-address', Button).disabled = not bool(self.query_one('#vllm-amd-coordinator', Input).value.strip())
        self.query_one('#vllm-amd-discovery-status', Label).update('\n'.join(x for x in (self._usb_note, self._lan_note) if x))

    @on(Button.Pressed, '#vllm-amd-detect')
    def detect_pressed(self):
        self.detect_local_setup()

    @on(Button.Pressed, '#vllm-amd-copy-address')
    def copy_address(self):
        value = self.query_one('#vllm-amd-coordinator', Input).value.strip()
        try:
            address = ipaddress.IPv4Address(value)
            if address.is_loopback or address.is_unspecified or address.is_multicast:
                raise ValueError
        except ValueError:
            self.notify('Enter the API node’s LAN IPv4 address first.', severity='error')
            return
        self.app.copy_to_clipboard(value)
        self.notify('API node LAN address copied. Paste it into the worker’s API node LAN address field.')

    @on(Button.Pressed, '#vllm-amd-guide')
    def copy_guide(self):
        self.app.copy_to_clipboard(SETUP_GUIDE)
        self.notify('USB4 setup guide link copied.')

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
        self._update_setup_help()

    @on(Input.Changed)
    def input_changed(self, event: Input.Changed):
        if (event.input.id or "").startswith("vllm-amd-"):
            self._save(event.input.id.removeprefix('vllm-amd-'))
            if event.input.id == 'vllm-amd-local_address':
                self._fill_head_address()
            self._update_setup_help()

    @on(SearchableSelect.Changed)
    def selection_changed(self, event: SearchableSelect.Changed):
        if (event.select.id or "").startswith("vllm-amd-"):
            if event.value != event.select.value:
                return
            if event.select.id == 'vllm-amd-lan':
                choice = self._addresses.get(str(event.value))
                if choice:
                    for key, value in (('local_address', choice.address), ('control_interface', choice.interface)):
                        self._detected_values.pop(key, None)
                        self.query_one('#vllm-amd-'+key, Input).value = value
                    self._fill_head_address()
                self._save()
                self._update_setup_help()
                return
            if event.select.id == 'vllm-amd-role' and not self._loading_model:
                if event.value == 'worker' and self._automatic('coordinator'):
                    self._detected_values.pop('coordinator',None)
                    self.query_one('#vllm-amd-coordinator',Input).value = ''
                else:
                    self._fill_head_address()
            self._update_enabled()
            self._save(event.select.id.removeprefix('vllm-amd-'))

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
    from .amd import build_amd_server_cmd, usb4_devices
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

    selected_devices = None
    automatic_layout = (isinstance(controls, AmdPairControls) and controls._automatic('layout')
                        and str(layout) == controls._detected_values.get('layout'))
    preview_layout = json.loads(layout.read_text()) if automatic_layout else None

    def validate_detected_layout():
        if automatic_layout:
            from .amd_discovery import usb4_layout
            current, note = usb4_layout()
            if current is None or current != preview_layout:
                raise ValueError('USB4 connections changed or are unavailable. Detect local setup and review Start again. '+note)

    def preflight():
        validate_detected_layout()
        validate_amd_node(options, layout, cache)
        if selected_devices is not None and usb4_devices(layout) != selected_devices:
            raise ValueError('USB4 connections changed after the preview. Detect local setup and review Start again.')
        validate_amd_checkpoint(model, options, **checkpoint_args)

    validate_detected_layout()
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
    selected_devices = tuple(command[i+1] for i, value in enumerate(command[:-1])
                             if value == '--device' and command[i+1].startswith('/dev/tbstream'))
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
