"""Pinned Loom source packages and their separate GGUF parameters."""
from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

from ai_toolbox_cockpit.catalog import load_model_catalog
from ai_toolbox_cockpit.huggingface import huggingface_download_command
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings


def safe_path(value):
    if (not isinstance(value, str) or not value or PurePosixPath(value).is_absolute()
            or ".." in PurePosixPath(value).parts or "\\" in value or ":" in value or value.startswith("-")):
        raise ValueError("Model paths must be safe relative paths.")
    return value


@dataclass(frozen=True)
class LoomModel:
    id: str
    name: str
    directory: str
    package: str
    context_size: int
    files: tuple

    @classmethod
    def from_entry(cls, entry):
        for key in ("id", "name", "directory", "package"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError("Loom model requires " + key)
        safe_path(entry["directory"]); safe_path(entry["package"])
        if type(entry.get("context_size")) is not int or entry["context_size"] < 1:
            raise ValueError("Context must be a positive integer.")
        for key in ("rows", "draft_tokens", "memory_bytes"):
            if key in entry and (type(entry[key]) is not int or entry[key] < 1):
                raise ValueError(key + " must be a positive integer.")
        for key in ("model_name", "preset"):
            if key in entry and (not isinstance(entry[key], str) or not entry[key].strip()):
                raise ValueError(key + " must be a nonempty string.")
        if entry.get("speculation", "dspark") not in {"dspark", "mtp"}:
            raise ValueError("Select DSpark or MTP for the package's speculative method.")
        for key in ("vision", "active_completion"):
            if key in entry and type(entry[key]) is not bool:
                raise ValueError(key + " must be a boolean.")
        if entry.get("pool_backing", "elastic") not in {"elastic", "fixed"}:
            raise ValueError("Memory backing must be elastic or fixed.")
        pin = entry.get("image_pin")
        if pin is not None:
            if not isinstance(pin, dict) or set(pin) != {"toolbox_image", "image"}:
                raise ValueError("Image pin requires toolbox_image and image.")
            if not isinstance(pin["toolbox_image"], str) or not isinstance(pin["image"], str):
                raise ValueError("Image pin references must be strings.")
            repo = pin["toolbox_image"].rsplit(":", 1)[0]
            if not pin["image"].startswith(repo + "@sha256:") or not re.fullmatch(r"[0-9a-f]{64}", pin["image"].split("@sha256:", 1)[-1]):
                raise ValueError("Image pin must identify the selected repository digest.")
        files = entry.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("Loom package must list its files.")
        paths = set()
        for item in files:
            if not isinstance(item, dict):
                raise ValueError("Loom files must be objects.")
            name = safe_path(item.get("path"))
            if name in paths or type(item.get("size_bytes")) is not int or item["size_bytes"] < 1:
                raise ValueError("Loom files must be unique with positive sizes.")
            paths.add(name)
            source = item.get("source", {})
            if not isinstance(source, dict):
                raise ValueError("Loom file sources must be objects.")
            if not isinstance(source.get("repo"), str) or not source["repo"]:
                raise ValueError("Each Loom file requires a source repository.")
            if not re.fullmatch(r"[0-9a-f]{40}", str(source.get("revision", ""))):
                raise ValueError("Each Loom source must pin a full revision.")
            safe_path(source.get("path"))
            if not name.endswith(source["path"]):
                raise ValueError("Loom source paths must match their destination suffix.")
        if entry["package"] not in paths:
            raise ValueError("Loom model.json must be included in its files.")
        return cls(entry["id"], entry["name"], entry["directory"], entry["package"], entry["context_size"], tuple(files))


def load_bundles():
    return load_model_catalog().backends["loom"].entries


def get_bundle(bundle_id):
    return next((x for x in load_bundles() if x["id"] == bundle_id), None) or _missing()


def _missing():
    raise ValueError("Select a Loom model package.")


def get_models_dir():
    return Path(get_backend_settings("loom").get("models_dir", "~/models")).expanduser().resolve()


def save_models_dir(value):
    if not value.strip(): return False
    try:
        path = Path(value).expanduser().resolve(); path.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError): return False
    return save_backend_settings("loom", {"models_dir": str(path)})


def incomplete_files(bundle, directory):
    root = directory.expanduser().resolve()
    base = root / bundle["directory"]
    missing = []
    for item in bundle["files"]:
        file = base / item["path"]
        try:
            valid = file.resolve().is_relative_to(root) and file.is_file() and file.stat().st_size == item["size_bytes"]
        except (OSError, RuntimeError): valid = False
        if not valid: missing.append(item)
    return missing


def reusable_file(item, directory):
    root = directory.expanduser().resolve()
    if not item["path"].endswith(".gguf"): return None
    for candidate in sorted(root.glob("*/" + Path(item["path"]).name)):
        try:
            if not candidate.resolve().is_relative_to(root) or candidate.stat().st_size != item["size_bytes"]: continue
            with candidate.open("rb") as f:
                if f.read(4) == b"GGUF": return candidate.resolve()
        except (OSError, RuntimeError): continue
    return None


def download_files(bundle, directory):
    return [f for f in incomplete_files(bundle, directory) if reusable_file(f, directory) is None]


def reuse_local_weights(bundle, directory):
    """Bind complete existing GGUFs under this models root; never replace files."""
    root = directory.expanduser().resolve()
    for item in incomplete_files(bundle, root):
        destination = root / bundle["directory"] / item["path"]
        if destination.exists() or destination.is_symlink(): continue
        if not destination.parent.resolve().is_relative_to(root):
            raise ValueError("Loom package files must stay inside the models directory.")
        candidate = reusable_file(item, root)
        if candidate is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(os.path.relpath(candidate, destination.parent))


def bundle_size(bundle):
    return sum(x["size_bytes"] for x in bundle["files"])


def get_download_commands(bundle, directory):
    root = directory.expanduser().resolve() / bundle["directory"]
    groups = {}
    for item in download_files(bundle, directory):
        source = item["source"]
        # The curated destination preserves each repository's relative paths.
        prefix = item["path"].removesuffix(source["path"])
        target = root / prefix
        if not target.resolve().is_relative_to(directory.expanduser().resolve()):
            raise ValueError("Loom package files must stay inside the models directory.")
        groups.setdefault((source["repo"], source["revision"], str(target)), []).append(source["path"])
    executable = Path(sys.executable).with_name("hf")
    hf = str(executable) if executable.is_file() else (shutil.which("hf") or "hf")
    return [huggingface_download_command([hf, "download", repo, *files, "--revision", revision, "--local-dir", target])
            for (repo, revision, target), files in groups.items()]
