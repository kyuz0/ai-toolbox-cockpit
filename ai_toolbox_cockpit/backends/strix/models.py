"""Pinned native model downloads, local paths and Qwen preparation."""
from pathlib import Path
import shlex
import subprocess

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendModelPanel
from ai_toolbox_cockpit.huggingface import huggingface_environment
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.storage import disk_space_for_path, disk_space_text, download_space_note
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect
from .model_manager import (asset_overrides, download_commands, get_model, get_models_dir,
    incomplete_files, load_models, resolved_assets, save_asset_overrides, save_models_dir)
from .preparation import prepare_qwen


class StrixModelPanel(BackendModelPanel):
    backend_label = 'Strix Halo Engine Lab models'
    DEFAULT_CSS = """
    StrixModelPanel .inline-row { height: 1; margin: 0 1 1 1; }
    StrixModelPanel .inline-row .inline-label { width: 24; padding: 0; }
    StrixModelPanel .action-row { height: 1; }
    #strix-model-inventory { height: 5; }
    #strix-qwen-preparation { height: auto; }
    """

    def __init__(self, catalog, **kwargs):
        super().__init__(catalog, **kwargs)
        self.platform_id = ''
        self._controls_ready = False
        self._pending = None
        self._selected_model = ''
        self._path_values = {}
        self._path_root = get_models_dir()

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            with Vertical(classes='model-zone'):
                yield Label('Local model files', classes='zone-title')
                with Horizontal(classes='inline-row'):
                    yield Label('Model / precision', classes='inline-label', id='strix-download-model-label')
                    yield SearchableSelect('Select model', id='strix-download-model')
                for key, label, value in [('directory', 'Models directory', str(get_models_dir())),
                    ('main', 'Main model path', ''), ('draft', 'Draft model path', ''),
                    ('dense', 'Dense overlay directory', ''), ('trellis', 'Trellis directory', '')]:
                    with Horizontal(classes='inline-row', id=f'strix-model-{key}-row'):
                        yield Label(label, classes='inline-label', id=f'strix-model-{key}-label')
                        yield Input(value=value, id=f'strix-model-{key}')
                with Horizontal(classes='action-row'):
                    yield Button('Save Paths', id='strix-model-save')
                    yield Button('Scan Local', id='strix-model-scan')
                    yield Button('Download / Repair', id='strix-model-download', variant='success')
                yield Static('', id='strix-model-space', classes='storage-copy')
                yield DataTable(id='strix-model-inventory', cursor_type='row', zebra_stripes=True)
            with Vertical(id='strix-qwen-preparation', classes='model-zone'):
                yield Label('Qwen GGUF and MTP preparation', classes='zone-title')
                yield Static('Merge the source shards and prepare the MTP startup files. '
                             'Existing canonical files are reused; source shards are retained.', classes='panel-copy')
                for key, label in [('engine', 'Container engine'), ('image', 'Toolbox image')]:
                    with Horizontal(classes='inline-row'):
                        yield Label(label, classes='inline-label', id=f'strix-prep-{key}-label')
                        yield SearchableSelect(f'Select {label.lower()}', id=f'strix-prep-{key}')
                for key, label in [('source', 'First source shard'), ('state', 'State directory')]:
                    with Horizontal(classes='inline-row'):
                        yield Label(label, classes='inline-label', id=f'strix-prep-{key}-label')
                        yield Input(id=f'strix-prep-{key}')
                yield Button('Prepare GGUF / MTP', id='strix-model-prepare', variant='primary')

    def on_mount(self):
        self._controls_ready = True
        self.query_one('#strix-model-inventory', DataTable).add_columns('Model', 'Native files', 'Files to download')
        models = load_models()
        select = self.query_one('#strix-download-model', SearchableSelect)
        select.set_options([(model.name, model.id) for model in models])
        saved = get_backend_settings('strix').get('model', '')
        select.value = saved if saved in {model.id for model in models} else models[0].id
        engines = [(item.value, item.value) for item in detect_container_engines()]
        engine = self.query_one('#strix-prep-engine', SearchableSelect)
        engine.set_options(engines)
        engine.value = engines[0][1] if engines else ''
        self.set_platform(self.app.active_platform_id)
        self._paths(select.value)
        self.refresh_inventory()

    def set_platform(self, platform_id):
        self.platform_id = platform_id
        if not self._controls_ready:
            return
        items = [item for item in self.app.toolbox_catalog.platform_toolboxes(platform_id) if item.backend == 'strix']
        select = self.query_one('#strix-prep-image', SearchableSelect)
        previous = select.value
        select.set_options([(item.name, item.id) for item in items])
        select.value = previous if previous in {item.id for item in items} else (items[0].id if items else '')
        self.query_one('#strix-model-prepare', Button).disabled = not items

    @on(SearchableSelect.Changed, '#strix-download-model')
    def model_changed(self, event):
        if event.value and event.value == self.query_one('#strix-download-model', SearchableSelect).value:
            self._paths(event.value)

    def _paths(self, model_id):
        if self._selected_model == model_id:
            return
        if self._selected_model:
            self._path_values[self._selected_model] = {role: self.query_one(f'#strix-model-{role}', Input).value
                for role in get_model(self._selected_model).assets}
        self._selected_model = model_id
        model = get_model(model_id)
        root = Path(self.query_one('#strix-model-directory', Input).value).expanduser()
        self._path_root = root
        overrides = asset_overrides(model_id)
        for role in ('main', 'draft', 'dense', 'trellis'):
            self.query_one(f'#strix-model-{role}-row').display = role in model.assets
            self.query_one(f'#strix-model-{role}', Input).value = self._path_values.get(model_id, {}).get(role, str(overrides.get(role, root / model.assets[role].path))) if role in model.assets else ''
        qwen = model.family == 'qwen3.8-flash-next'
        self.query_one('#strix-qwen-preparation').display = qwen
        if qwen:
            group = next(group for group in model.groups if group.id == 'target-shards')
            self.query_one('#strix-prep-source', Input).value = str(root / group.directory / group.files[0].path)
            saved = get_backend_settings('strix').get('model_settings', {}).get(model.id, {})
            self.query_one('#strix-prep-state', Input).value = saved.get('state', str(Path('~/.cache/ai-toolbox-cockpit/strix').expanduser() / model.id))

    @on(Input.Changed, '#strix-model-directory')
    def directory_changed(self, event):
        if not self._selected_model or not event.value.strip():
            return
        model = get_model(self._selected_model)
        root = Path(event.value).expanduser()
        old = self._path_root
        for model_id, values in self._path_values.items():
            for role, asset in get_model(model_id).assets.items():
                if values.get(role) == str(old / asset.path):
                    values[role] = str(root / asset.path)
        for role, asset in model.assets.items():
            control = self.query_one(f'#strix-model-{role}', Input)
            if control.value == str(old / asset.path):
                control.value = str(root / asset.path)
        if model.family == 'qwen3.8-flash-next':
            group = next(group for group in model.groups if group.id == 'target-shards')
            source = self.query_one('#strix-prep-source', Input)
            if source.value == str(old / group.directory / group.files[0].path):
                source.value = str(root / group.directory / group.files[0].path)
        self._path_root = root

    def _locations(self):
        model = get_model(self.query_one('#strix-download-model', SearchableSelect).value)
        value = self.query_one('#strix-model-directory', Input).value.strip()
        if not value:
            raise ValueError('Enter a models directory.')
        overrides = {role: Path(self.query_one(f'#strix-model-{role}', Input).value.strip()).expanduser().resolve()
                     for role in model.assets if self.query_one(f'#strix-model-{role}', Input).value.strip()}
        return model, Path(value).expanduser().resolve(), overrides

    def refresh_inventory(self):
        root = get_models_dir()
        self.query_one('#strix-model-directory', Input).value = str(root)
        table = self.query_one('#strix-model-inventory', DataTable)
        table.clear()
        for model in load_models():
            overrides = asset_overrides(model.id)
            try:
                resolved_assets(model, root, overrides)
                state = 'Files present'
            except (OSError, ValueError):
                state = 'Missing / incomplete'
            table.add_row(model.name, state, str(len(incomplete_files(model, root, overrides))), key=model.id)
        self.query_one('#strix-model-space', Static).update(disk_space_text(root))

    def _refresh_all(self):
        self.refresh_inventory()
        if hasattr(self.app, 'refresh_server_model_inventory'):
            self.app.refresh_server_model_inventory('strix')

    @on(Button.Pressed, '#strix-model-save')
    def save_paths(self):
        try:
            model, root, overrides = self._locations()
            if not save_models_dir(str(root)) or not save_asset_overrides(model, {role: str(path) for role, path in overrides.items()}):
                raise ValueError('Could not save model paths.')
            self._refresh_all()
        except (OSError, ValueError) as error:
            self.notify(str(error), severity='error')

    @on(Button.Pressed, '#strix-model-scan')
    def scan(self):
        self._refresh_all()

    @on(Button.Pressed, '#strix-model-download')
    def download(self):
        try:
            model, root, overrides = self._locations()
            commands = download_commands(model, root, overrides)
            if not commands:
                self.notify('All pinned source files are present. Use Prepare GGUF / MTP for Qwen preparation.' if model.family == 'qwen3.8-flash-next' else 'All pinned model files are present.')
                return
            space = disk_space_for_path(root)
            missing = incomplete_files(model, root, overrides)
            note = download_space_note(sum(item.size_bytes for _, item in missing), space.free if space else None)
            preview = '\n'.join(shlex.join(command) for command in commands)
            self._pending = ('download', model, root, overrides, commands)
            self.app.push_screen(ConfirmModal(f'Download / repair {model.name}?\n\n{note}\n\n{preview}',
                yes_text='Download', copy_text=preview), self._confirmed)
        except (OSError, ValueError) as error:
            self.notify(str(error), severity='error')

    @on(Button.Pressed, '#strix-model-prepare')
    def prepare(self):
        try:
            model, root, overrides = self._locations()
            if model.family != 'qwen3.8-flash-next':
                raise ValueError('Select Qwen3.8 Flash Next for GGUF / MTP preparation.')
            toolbox = self.app.toolbox_catalog.toolboxes.get(self.query_one('#strix-prep-image', SearchableSelect).value)
            engine = self.query_one('#strix-prep-engine', SearchableSelect).value
            if not toolbox or toolbox.backend != 'strix' or engine not in {'podman', 'docker'}:
                raise ValueError('Select a container engine and Strix Halo Engine Lab toolbox.')
            state = self.query_one('#strix-prep-state', Input).value.strip()
            source = self.query_one('#strix-prep-source', Input).value.strip()
            if not state or not source:
                raise ValueError('Enter the first source shard and state directory.')
            self._pending = ('prepare', model, root, overrides, dict(engine=engine, image=toolbox.image,
                engine_args=list(self.app.toolbox_catalog.runtime_profiles[toolbox.runtime_profile].engine_args),
                state_dir=Path(state).expanduser().resolve(), first_shard=Path(source).expanduser().resolve()))
            self.app.push_screen(ConfirmModal('Prepare the canonical Qwen GGUF and MTP startup files?\n'
                f'Model: {model.name}\nState: {state}\nSource shards are retained. Existing canonical files are reused.',
                yes_text='Prepare'), self._confirmed)
        except (OSError, ValueError) as error:
            self.notify(str(error), severity='error')

    def _confirmed(self, confirmed):
        if not confirmed:
            return
        action, model, root, overrides, work = self._pending
        if not save_models_dir(str(root)) or not save_asset_overrides(model, {role: str(path) for role, path in overrides.items()}):
            self.notify('Could not save model paths.', severity='error')
            return
        failed = False
        with self.app.suspend():
            try:
                if action == 'download':
                    for command in work:
                        subprocess.run(command, env=huggingface_environment(), check=True)
                else:
                    prepare_qwen(model=model, models_dir=root, asset_overrides=overrides, **work)
                    settings = get_backend_settings('strix')
                    rows = dict(settings.get('model_settings', {}))
                    rows[model.id] = {**rows.get(model.id, {}), 'state': str(work['state_dir'])}
                    save_backend_settings('strix', {**settings, 'model_settings': rows})
            except KeyboardInterrupt:
                failed = True
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                failed = True
                pause_after_failure(str(error))
        self._refresh_all()
        self.notify('Model operation interrupted or failed; inspect its output.' if failed else 'Model operation complete.',
                    severity='warning' if failed else 'information')
