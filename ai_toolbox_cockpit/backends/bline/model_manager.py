"""B-Line native weights and required companion downloads."""
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys

from ai_toolbox_cockpit.huggingface import huggingface_download_command
from ai_toolbox_cockpit.settings import get_backend_settings


@dataclass(frozen=True)
class Bundle:
    repo: str
    revision: str
    files: tuple[tuple[str, int], ...]

    @classmethod
    def parse(cls, data):
        repo, revision = data["repo"], data["revision"]
        if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo) or not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Expected a repository and pinned commit")
        files = {}
        for item in data["files"]:
            name, size = item["path"], item["size_bytes"]
            if (not re.fullmatch(r"[.\w][.\w/-]*", name)
                    or any(part in ("", ".", "..") for part in name.split("/"))
                    or name in files or type(size) is not int or size <= 0):
                raise ValueError("Invalid file path or size")
            files[name] = size
        if not any(p.endswith(".safetensors") for p in files):
            raise ValueError("Missing B-Line weights")
        return cls(repo, revision, tuple(files.items()))

    @property
    def folder(self):
        return self.repo.split("/")[1]

    def command(self, root):
        sibling = Path(sys.executable).with_name("hf")
        hf = str(sibling) if sibling.is_file() else shutil.which("hf") or "hf"
        return huggingface_download_command([
            hf, "download", self.repo, *(p for p, _ in self.files),
            "--revision", self.revision, "--local-dir", str(root / self.folder),
        ])


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    context: int
    kv: str
    method: str
    model: Bundle
    draft: Bundle
    draft_subdir: str
    vision: Bundle | None = None

    @classmethod
    def from_entry(cls, entry):
        item = cls(**{**entry, "model": Bundle.parse(entry["model"]), "draft": Bundle.parse(entry["draft"]),
                      "vision": Bundle.parse(entry["vision"]) if "vision" in entry else None})
        if type(item.context) is not int or item.context <= 0:
            raise ValueError("Expected positive context tokens")
        expected = {
            "bline-nano": ("fp16", "DBlaze-2 V2", "hf-dflash2-v2-step4000"),
            "bline-qwen": ("int8-v4", "DFlash2", ""),
        }
        if expected.get(item.id) != (item.kv, item.method, item.draft_subdir):
            raise ValueError("Invalid B-Line cache or speculative decoding settings")
        if len({b.folder for b in item.bundles}) != len(item.bundles):
            raise ValueError("Use separate B-Line model directories")
        prefix = item.draft_subdir
        if prefix and not re.fullmatch(r"[\w-]+", prefix):
            raise ValueError("Invalid drafter directory")
        config = str(Path(prefix) / "config.json")
        if not {config, str(Path(prefix) / "model.safetensors")} <= dict(item.draft.files).keys():
            raise ValueError("Missing separate drafter configuration")
        if item.id == "bline-nano" and (
            not item.vision or not {"vision_config.json", "pixtral_vision_q8g128.safetensors"} <= dict(item.vision.files).keys()
        ):
            raise ValueError("Missing Pixtral vision pack")
        return item

    @property
    def served_name(self):
        return {"bline-nano": "mistral-5-nano", "bline-qwen": "qwen4-35b-a3b"}[self.id]

    @property
    def bundles(self):
        return (self.model, self.draft, self.vision) if self.vision else (self.model, self.draft)

    @property
    def size(self):
        return sum(size for bundle in self.bundles for _, size in bundle.files)

    def incomplete(self, root):
        for bundle in self.bundles:
            for name, size in bundle.files:
                path = root / bundle.folder / name
                if not path.is_file() or path.stat().st_size != size:
                    yield path


def models_dir():
    return Path(get_backend_settings("bline").get("models_dir", "~/models/b-line")).expanduser()


def profiles():
    from ai_toolbox_cockpit.catalog import load_model_catalog
    return [Profile.from_entry(e) for e in load_model_catalog().backends["bline"].entries]
