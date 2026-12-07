"""Pinned, multi-repository assets for Strix Halo Engine Lab."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings

from ai_toolbox_cockpit.huggingface import huggingface_download_command

FAMILIES = frozenset({'deepseek-v4.1-flash-1017', 'qwen3.8-flash-next', 'glm-5.3-flash'})
ROLES = frozenset({'main', 'draft', 'dense', 'trellis'})


def relative_path(value: str) -> str:
    if (not isinstance(value, str) or not value or value.startswith('-')
            or PurePosixPath(value).is_absolute() or '..' in value.split('/')
            or any(c in value for c in '\\:\n\r\0') or value in {'.', './'}):
        raise ValueError('Model paths must be safe relative paths.')
    return value


def host_path(value: Path) -> Path:
    path = value.expanduser().resolve()
    if any(c in str(path) for c in ':\n\r\0'):
        raise ValueError('Container mount paths cannot contain colons or control characters.')
    return path


@dataclass(frozen=True)
class ModelFile:
    path: str
    size_bytes: int

    def __post_init__(self):
        relative_path(self.path)
        if type(self.size_bytes) is not int or self.size_bytes <= 0:
            raise ValueError('Every model file needs an exact positive byte size.')


@dataclass(frozen=True)
class AssetGroup:
    id: str
    repo: str
    revision: str
    directory: str
    files: tuple[ModelFile, ...]
    satisfied_by: str | None = None

    def __post_init__(self):
        if self.satisfied_by is not None and self.satisfied_by not in ROLES:
            raise ValueError('Unknown native model asset role.')
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', self.id):
            raise ValueError('Invalid model asset ID.')
        if not re.fullmatch(r'[\w.-]+/[\w.-]+', self.repo):
            raise ValueError('Invalid Hugging Face repository.')
        if not re.fullmatch(r'[0-9a-f]{40}', self.revision):
            raise ValueError('Model assets need an immutable repository revision.')
        relative_path(self.directory)
        if not self.files or len({item.path for item in self.files}) != len(self.files):
            raise ValueError('Model assets need unique, explicit files.')

    @classmethod
    def from_entry(cls, entry: dict):
        return cls(entry['id'], entry['repo'], entry['revision'], entry['directory'],
                   tuple(ModelFile(**item) for item in entry['files']), entry.get('satisfied_by'))


@dataclass(frozen=True)
class ModelAsset:
    path: str
    files: tuple[ModelFile, ...]
    directory: bool = False

    def __post_init__(self):
        relative_path(self.path)
        if type(self.directory) is not bool or not self.files or (not self.directory and len(self.files) != 1):
            raise ValueError('Model assets need explicit file sizes.')

    @classmethod
    def from_entry(cls, entry: dict):
        return cls(entry['path'], tuple(ModelFile(**item) for item in entry['files']),
                   entry.get('directory', False))

    def complete(self, path: Path) -> bool:
        try:
            if self.directory:
                return all((path / item.path).is_file()
                           and (path / item.path).stat().st_size == item.size_bytes for item in self.files)
            return path.is_file() and path.stat().st_size == self.files[0].size_bytes
        except OSError:
            return False


@dataclass(frozen=True)
class StrixModel:
    id: str
    name: str
    family: str
    groups: tuple[AssetGroup, ...]
    assets: dict[str, ModelAsset]
    published_context: int
    tested_context: int | None = None
    serving_context: int | None = None

    def __post_init__(self):
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', self.id) or not self.name.strip():
            raise ValueError('Select a named Strix Halo Engine Lab model.')
        if self.family not in FAMILIES:
            raise ValueError('Unsupported Strix Halo Engine Lab model family.')
        required = {'main', 'draft', 'dense', 'trellis'} if self.family.startswith('deepseek-') else {'main'}
        if not required.issubset(self.assets) or set(self.assets) - ROLES:
            raise ValueError('The model bundle is missing required native assets.')
        if any(group.satisfied_by and group.satisfied_by not in self.assets for group in self.groups):
            raise ValueError('Asset group references an unavailable native role.')
        if not self.groups or len({group.id for group in self.groups}) != len(self.groups):
            raise ValueError('Model bundles need unique pinned asset groups.')
        if type(self.published_context) is not int or self.published_context < 1:
            raise ValueError('Published context must be a positive integer.')
        if self.serving_context is not None and (type(self.serving_context) is not int or self.serving_context < 1):
            raise ValueError('Serving context must be a positive integer.')
        if self.tested_context is not None and (type(self.tested_context) is not int or self.tested_context < 1):
            raise ValueError('Tested context must be a positive integer.')

    @classmethod
    def from_entry(cls, entry: dict):
        return cls(entry['id'], entry['name'], entry['family'],
                   tuple(AssetGroup.from_entry(group) for group in entry['groups']),
                   {role: ModelAsset.from_entry(asset) for role, asset in entry['assets'].items()},
                   entry['published_context'], entry.get('tested_context'), entry.get('serving_context'))


def resolved_assets(model: StrixModel, directory: Path,
                    overrides: dict[str, Path] | None = None,
                    required_roles: set[str] | None = None) -> dict[str, Path]:
    overrides = overrides or {}
    if set(overrides) - set(model.assets):
        raise ValueError('Unknown native model asset override.')
    root = host_path(directory)
    found = {}
    for role, asset in model.assets.items():
        if required_roles is not None and role not in required_roles:
            continue
        path = host_path(overrides.get(role, root / asset.path))
        if not asset.complete(path):
            raise ValueError(f'{model.name}: {role} files are missing or incomplete: {path}')
        found[role] = path
    return found


def incomplete_files(model: StrixModel, directory: Path, overrides: dict[str, Path] | None = None) -> list[tuple[AssetGroup, ModelFile]]:
    root = host_path(directory)
    missing = []
    overrides = overrides or {}
    if set(overrides) - set(model.assets):
        raise ValueError('Unknown native model asset override.')
    for group in model.groups:
        if group.satisfied_by:
            asset = model.assets[group.satisfied_by]
            path = host_path(overrides.get(group.satisfied_by, root / asset.path))
            if asset.complete(path):
                continue
        for item in group.files:
            path = root / group.directory / item.path
            try:
                complete = path.is_file() and path.stat().st_size == item.size_bytes
            except OSError:
                complete = False
            if not complete:
                missing.append((group, item))
    return missing


def download_commands(model: StrixModel, directory: Path, overrides: dict[str, Path] | None = None) -> list[list[str]]:
    sibling = Path(sys.executable).with_name('hf')
    hf = str(sibling) if sibling.is_file() else (shutil.which('hf') or 'hf')
    root = host_path(directory)
    missing = incomplete_files(model, root, overrides)
    commands = []
    for group in model.groups:
        required = [item.path for candidate, item in missing if candidate.id == group.id]
        if required:
            commands.append(huggingface_download_command([hf, 'download', group.repo, *required,
                '--revision', group.revision, '--local-dir', str(root / group.directory)]))
    return commands


def load_models() -> tuple[StrixModel, ...]:
    from ai_toolbox_cockpit.catalog import load_model_catalog
    return tuple(StrixModel.from_entry(entry) for entry in load_model_catalog().backends['strix'].entries)


def get_model(model_id: str) -> StrixModel:
    for model in load_models():
        if model.id == model_id:
            return model
    raise ValueError('Select a Strix Halo Engine Lab model.')


def get_models_dir() -> Path:
    return host_path(Path(get_backend_settings('strix').get('models_dir', '~/models/strix-halo-engine-lab')))


def save_models_dir(value: str) -> bool:
    if not value.strip():
        return False
    try:
        path = host_path(Path(value))
        path.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError):
        return False
    return save_backend_settings('strix', {'models_dir': str(path)})


def asset_overrides(model_id: str) -> dict[str, Path]:
    saved = get_backend_settings('strix').get('model_paths', {})
    row = saved.get(model_id, {}) if isinstance(saved, dict) else {}
    if not isinstance(row, dict):
        return {}
    return {role: Path(value) for role, value in row.items() if role in ROLES and isinstance(value, str) and value.strip()}


def save_asset_overrides(model: StrixModel, values: dict[str, str]) -> bool:
    if set(values) - set(model.assets):
        raise ValueError('Unknown native model asset override.')
    paths = {role: str(host_path(Path(value))) for role, value in values.items() if value.strip()}
    saved = get_backend_settings('strix').get('model_paths', {})
    saved = dict(saved) if isinstance(saved, dict) else {}
    saved[model.id] = paths
    return save_backend_settings('strix', {'model_paths': saved})
