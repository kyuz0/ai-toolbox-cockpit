"""Strix Halo Engine Lab native model and USB4 rank controls."""
from importlib.resources import files
import json
from pathlib import Path
import shlex

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendServerPanel
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect
from .lifecycle import run_native_server
from .model_manager import asset_overrides, get_model, get_models_dir, load_models, resolved_assets, save_models_dir
from .server_runner import QwenMtpPreparation, ServingOptions, build_server_cmd, default_speculation

FIELDS = ('context', 'concurrency', 'uma-budget', 'draft-tokens', 'host', 'port', 'layout', 'state')


class StrixServerPanel(BackendServerPanel):
    backend_label = 'Strix Halo Engine Lab'
    DEFAULT_CSS = """
    StrixServerPanel .inline-row { height: 1; margin: 0 1 1 1; }
    StrixServerPanel .inline-row .inline-label { width: 24; padding: 0; }
    StrixServerPanel .action-row { height: 1; }
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.platform_id = ''
        self._controls_ready = False
        self._active_model = ''
        self._values = {}
        self._state_origins = {}
        self._directory_origin = get_models_dir()
        self._pending_command = []
        self._pending_state = None

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(self.backend_label, classes='panel-title')
            yield Static('', id='strix-topology-help', classes='panel-copy')
            for key, label in [('engine', 'Container engine'), ('image', 'Toolbox image'),
                               ('model', 'Model / precision'), ('rank', 'Pair role')]:
                with Horizontal(classes='inline-row', id=f'strix-{key}-row'):
                    yield Label(label, classes='inline-label', id=f'strix-{key}-label')
                    yield SearchableSelect(f'Select {label.lower()}', id=f'strix-{key}')
            with Horizontal(classes='compact-fields'):
                for key, label, value in [('context', 'Context tokens', ''),
                                          ('concurrency', 'Concurrent requests', '')]:
                    with Vertical(classes='compact-field'):
                        yield Label(label, classes='field-label', id=f'strix-{key}-label')
                        yield Input(value=value, placeholder='Engine default' if key == 'concurrency' else '', id=f'strix-{key}')
            with Horizontal(classes='inline-row', id='strix-uma-budget-row'):
                yield Label('UMA budget (GiB)', classes='inline-label', id='strix-uma-budget-label')
                yield Input(placeholder='Automatic', id='strix-uma-budget')
            with Vertical(classes='model-zone'):
                yield Label('Speculative decoding', classes='zone-title')
                with Horizontal(classes='inline-row'):
                    yield Label('Method', classes='inline-label', id='strix-speculation-label')
                    yield SearchableSelect('Select speculative decoding', id='strix-speculation')
                with Horizontal(classes='inline-row'):
                    yield Label('Draft tokens', classes='inline-label', id='strix-draft-tokens-label')
                    yield Input(placeholder='Model default', id='strix-draft-tokens')
            with Horizontal(classes='compact-fields', id='strix-api-fields'):
                for key, label, value in [('host', 'Bind address', '127.0.0.1'), ('port', 'API port', '18914')]:
                    with Vertical(classes='compact-field'):
                        yield Label(label, classes='field-label', id=f'strix-{key}-label')
                        yield Input(value=value, placeholder='Engine default' if key == 'concurrency' else '', id=f'strix-{key}')
            for key, label, value in [('directory', 'Models directory', str(get_models_dir())),
                ('layout', 'USB4 stream layout', ''), ('state', 'State directory', '')]:
                with Horizontal(classes='inline-row', id=f'strix-{key}-row'):
                    yield Label(label, classes='inline-label', id=f'strix-{key}-label')
                    yield Input(value=value, id=f'strix-{key}',
                                placeholder='Automatic stream selection' if key == 'layout' else '')
            yield Static('', id='strix-inventory', classes='panel-copy')
            with Horizontal(classes='action-row'):
                yield Button('Save Path', id='strix-save-path')
                yield Button('Scan Local', id='strix-scan')
                yield Button('Start server', id='strix-start', variant='primary')

    def on_mount(self):
        self._controls_ready = True
        saved = get_backend_settings('strix')
        rows = saved.get('model_settings', {})
        self._values = dict(rows) if isinstance(rows, dict) else {}
        engines = [(item.value, item.value) for item in detect_container_engines()]
        select = self.query_one('#strix-engine', SearchableSelect)
        select.set_options(engines)
        select.value = saved.get('engine') if saved.get('engine') in {row[1] for row in engines} else (engines[0][1] if engines else '')
        self.set_platform(self.app.active_platform_id)
        self.refresh_model_inventory()

    def set_platform(self, platform_id):
        self.platform_id = platform_id
        if not self._controls_ready:
            return
        items = [item for item in self.app.toolbox_catalog.platform_toolboxes(platform_id) if item.backend == 'strix']
        select = self.query_one('#strix-image', SearchableSelect)
        previous = select.value or get_backend_settings('strix').get('image', '')
        select.set_options([(item.name, item.id) for item in items])
        select.value = previous if previous in {item.id for item in items} else (items[0].id if items else '')
        self.query_one('#strix-start', Button).disabled = not items

    def _stash(self):
        if self._active_model:
            self._values[self._active_model] = {key: self.query_one(f'#strix-{key}', Input).value for key in FIELDS}
            for key in ('rank', 'speculation'):
                self._values[self._active_model][key] = self.query_one(f'#strix-{key}', SearchableSelect).value

    def refresh_model_inventory(self):
        directory = self.query_one('#strix-directory', Input)
        if directory.value == str(self._directory_origin):
            directory.value = str(get_models_dir())
        self._directory_origin = get_models_dir()
        saved_rows = get_backend_settings('strix').get('model_settings', {})
        if isinstance(saved_rows, dict):
            for model_id, saved in saved_rows.items():
                if not isinstance(saved, dict) or not saved.get('state'):
                    continue
                origin = self._state_origins.get(model_id)
                current = self.query_one('#strix-state', Input) if model_id == self._active_model else None
                previous = current.value if current else self._values.get(model_id, {}).get('state')
                if origin is not None and previous == origin:
                    if current:
                        current.value = str(saved['state'])
                    elif model_id in self._values:
                        self._values[model_id]['state'] = str(saved['state'])
                    self._state_origins[model_id] = str(saved['state'])
                elif model_id not in self._values:
                    self._values[model_id] = dict(saved)
        self._stash()
        select = self.query_one('#strix-model', SearchableSelect)
        models = load_models()
        previous = select.value or get_backend_settings('strix').get('model', '')
        select.set_options([(model.name, model.id) for model in models])
        select.value = previous if previous in {model.id for model in models} else (models[0].id if models else '')
        self._apply_model(select.value)
        self._inventory()

    @on(SearchableSelect.Changed, '#strix-model')
    def model_changed(self, event):
        if event.value and event.value == self.query_one('#strix-model', SearchableSelect).value:
            self._apply_model(event.value)
            self._inventory()

    def _apply_model(self, model_id):
        if model_id == self._active_model:
            return
        model = get_model(model_id)
        self._stash()
        self._active_model = model_id
        saved = self._values.get(model_id, {})
        if not isinstance(saved, dict):
            saved = {}
        defaults = {'context': str(model.tested_context or model.serving_context) if (model.tested_context or model.serving_context) else '',
            'concurrency': '', 'uma-budget': '', 'draft-tokens': '', 'host': '127.0.0.1', 'port': '18914', 'layout': '',
            'state': str(Path('~/.cache/ai-toolbox-cockpit/strix').expanduser() / model_id)}
        self._state_origins.setdefault(model_id, str(saved.get('state', defaults['state'])))
        for key in FIELDS:
            self.query_one(f'#strix-{key}', Input).value = str(saved.get(key, defaults[key]))
        paired = model.family != 'qwen3.8-flash-next'
        self.query_one('#strix-topology-help', Static).update(
            'Start the peer node first, then the API node. Stop the API node to shut down the pair.'
            if paired else 'Qwen HTTP serving uses one system.')
        ranks = [('API node (rank 0)', '0'), ('Peer node (rank 1)', '1')] if paired else [('API node', '0')]
        rank = self.query_one('#strix-rank', SearchableSelect)
        rank.set_options(ranks)
        rank.value = saved.get('rank', '0') if paired else '0'
        self.query_one('#strix-uma-budget-row').display = not paired
        self.query_one('#strix-rank-row').display = paired
        self.query_one('#strix-layout-row').display = paired
        method = default_speculation(model)
        self.query_one('#strix-draft-tokens', Input).placeholder = {
            'deepseek-v4.1-flash-1017': 'Adaptive, up to 5',
            'glm-5.3-flash': 'Adaptive, up to 3',
            'qwen3.8-flash-next': '7 (HTTP)',
        }[model.family]
        mode = self.query_one('#strix-speculation', SearchableSelect)
        mode.set_options(([('Disabled', 'disabled')] if paired else []) + [('DSpark' if method == 'dspark' else 'MTP', method)])
        choice = saved.get('speculation', method)
        mode.value = choice if choice in ({'disabled', method} if paired else {method}) else method
        self._speculation_controls()

    @on(SearchableSelect.Changed, '#strix-speculation')
    def speculation_changed(self):
        self._speculation_controls()

    def _speculation_controls(self):
        self.query_one('#strix-draft-tokens', Input).disabled = self.query_one('#strix-speculation', SearchableSelect).value == 'disabled'

    def _inventory(self):
        try:
            model = get_model(self._active_model)
            resolved_assets(model, Path(self.query_one('#strix-directory', Input).value), asset_overrides(model.id))
            message = 'Native model files are present.'
        except (ValueError, OSError) as error:
            message = str(error)
        self.query_one('#strix-inventory', Static).update(message)

    @on(Button.Pressed, '#strix-save-path')
    def save_path(self):
        if save_models_dir(self.query_one('#strix-directory', Input).value):
            self._inventory()
        else:
            self.notify('Could not create or save that model directory.', severity='error')

    @on(Button.Pressed, '#strix-scan')
    def scan(self):
        self.refresh_model_inventory()

    @on(Button.Pressed, '#strix-start')
    def start(self):
        try:
            model = get_model(self.query_one('#strix-model', SearchableSelect).value)
            image_id = self.query_one('#strix-image', SearchableSelect).value
            toolbox = self.app.toolbox_catalog.toolboxes.get(image_id)
            if not toolbox or toolbox.backend != 'strix' or image_id not in self.app.toolbox_catalog.platform(self.platform_id).toolbox_ids:
                raise ValueError('Select a Strix Halo Engine Lab toolbox for this platform.')
            def value(key):
                return self.query_one(f'#strix-{key}', Input).value.strip()
            if not value('context').isdecimal() or int(value('context')) < 1:
                raise ValueError('Enter a positive integer for Context tokens.')
            if not value('directory') or not value('state'):
                raise ValueError('Enter the models and state directories.')
            state = Path(value('state')).expanduser().resolve()
            mode = self.query_one('#strix-speculation', SearchableSelect).value
            draft = value('draft-tokens') if mode != 'disabled' else ''
            budget = value('uma-budget') if model.family == 'qwen3.8-flash-next' else ''
            if budget and (not budget.isdecimal() or int(budget) < 1):
                raise ValueError('Enter a positive integer for UMA budget (GiB).')
            options = ServingOptions(context_size=int(value('context')), concurrent_requests=int(value('concurrency')) if value('concurrency') else None,
                rank=int(self.query_one('#strix-rank', SearchableSelect).value), speculation=mode,
                draft_tokens=int(draft) if draft else None, host=value('host'), port=int(value('port')),
                uma_budget_gib=int(budget) if budget else None)
            mtp = None
            if model.family == 'qwen3.8-flash-next' and mode == 'mtp':
                if not (state / 'mtp-preparation.json').is_file():
                    raise ValueError('Prepare Qwen GGUF / MTP in Models using this state directory first.')
                calibration = json.loads((state / 'mtp-preparation.json').read_text())
                mtp = QwenMtpPreparation.from_receipt(calibration)
            self._pending_command = build_server_cmd(engine=self.query_one('#strix-engine', SearchableSelect).value,
                image=toolbox.image, engine_args=list(self.app.toolbox_catalog.runtime_profiles[toolbox.runtime_profile].engine_args),
                platform_id=self.platform_id, model=model, models_dir=Path(value('directory')), state_dir=state,
                options=options, layout=Path(value('layout')) if value('layout') else None,
                asset_overrides=asset_overrides(model.id), qwen_mtp=mtp)
            self._pending_state = state
            self.apply_container_args(self._pending_command)
            self._stash()
        except (OSError, ValueError, KeyError) as error:
            self.notify(str(error), severity='error')
            return
        self.app.push_screen(ConfirmModal('Start native server?\n\n' + shlex.join(self._pending_command),
            yes_text='Start', copy_text=shlex.join(self._pending_command)), self._confirmed)

    def _confirmed(self, confirmed):
        if not confirmed:
            return
        save_backend_settings('strix', {'engine': self._pending_command[0],
            'image': self.query_one('#strix-image', SearchableSelect).value, 'model': self._active_model,
            'model_settings': self._values})
        with self.app.suspend():
            run_native_server(self._pending_command, self._pending_state)
