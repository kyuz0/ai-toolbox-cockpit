"""Pinned Qwen Image files shared by the Models and Server panels."""
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys

from ai_toolbox_cockpit.huggingface import huggingface_download_command
from ai_toolbox_cockpit.settings import get_backend_settings

FOLDER = "qwen-image-2.1-turbo"
FILES = {
    "qwen-image-2.1-turbo-Q8_0.gguf",
    "vae/qwen_image_2.1_vae_bf16.safetensors",
    "mmproj-F16.gguf",
    "Qwen3-VL-8B-Instruct-Q8_0.gguf",
}


@dataclass(frozen=True)
class Bundle:
    repo: str
    revision: str
    files: tuple[tuple[str, int], ...]

    def command(self, root):
        sibling = Path(sys.executable).with_name("hf")
        hf = str(sibling) if sibling.is_file() else shutil.which("hf") or "hf"
        return huggingface_download_command([
            hf, "download", self.repo, *(p for p, _ in self.files),
            "--revision", self.revision, "--local-dir", str(root / FOLDER),
        ])


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    bundles: tuple[Bundle, ...]

    @classmethod
    def from_entry(cls, entry):
        bundles = []
        seen = set()
        if entry["id"] != FOLDER:
            raise ValueError("Expected Qwen-Image-2.1-Turbo")
        for source in entry["sources"]:
            repo, rev = source["repo"], source["revision"]
            if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo) or not re.fullmatch(r"[a-f0-9]{40}", rev):
                raise ValueError("Expected a repository and pinned revision")
            files = []
            for item in source["files"]:
                path, size = item["path"], item["size_bytes"]
                if path not in FILES or path in seen or type(size) is not int or size < 1:
                    raise ValueError("Invalid or duplicate XeStrata file")
                seen.add(path)
                files.append((path, size))
            if not files:
                raise ValueError("Missing download files")
            bundles.append(Bundle(repo, rev, tuple(files)))
        if seen != FILES:
            raise ValueError("Incomplete Qwen Image bundle")
        return cls(entry["id"], entry["name"], tuple(bundles))

    @property
    def size(self):
        return sum(size for bundle in self.bundles for _, size in bundle.files)

    def incomplete(self, root):
        for bundle in self.bundles:
            for name, size in bundle.files:
                path = root / FOLDER / name
                if not path.is_file() or path.stat().st_size != size:
                    yield path


def models_dir():
    return Path(get_backend_settings("xestrata").get("models_dir", "~/models/xestrata")).expanduser()


def profiles():
    from ai_toolbox_cockpit.catalog import load_model_catalog
    return [Profile.from_entry(e) for e in load_model_catalog().backends["xestrata"].entries]
