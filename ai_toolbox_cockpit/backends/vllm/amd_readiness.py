"""Node-local native checkpoint validation; reads metadata and sampled rows only."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import struct
import subprocess
import tempfile
from urllib.parse import urlsplit

from .amd import AmdNodeOptions, usb4_devices
from .amd_profiles import checkpoint_profile


class EngramSourceRequired(ValueError):
    """A prepared manifest requires the external Engram source selection."""


@dataclass(frozen=True)
class AmdCheckpointReady:
    local_shards: int
    peer_shards: int
    external_engram_required: bool
    checked_engram_rows: int


def _read_json(path: Path):
    return json.loads(path.read_text())


def _regular(path: Path) -> int:
    mode = path.stat()
    if not stat.S_ISREG(mode.st_mode):
        raise ValueError("Checkpoint and Engram data must be regular files.")
    return mode.st_size


def _contained(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Checkpoint paths must remain inside the model directory.")
    result = (root / name).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Prepared checkpoint files must remain inside the model directory.")
    return result


def _safetensors(path: Path, expected: int, expected_names: set[str] | None, header_sha256: str | None = None) -> None:
    if _regular(path) != expected:
        raise ValueError(f"Checkpoint shard has the wrong size: {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"Incomplete safetensors header: {path.name}")
        length = struct.unpack("<Q", raw)[0]
        if not 0 < length <= 64 * 1024**2:
            raise ValueError(f"Invalid safetensors header: {path.name}")
        raw_header = stream.read(length)
        if header_sha256 and hashlib.sha256(raw_header).hexdigest() != header_sha256:
            raise ValueError(f"Use the matching drafter checkpoint: {path.name}")
        header = json.loads(raw_header)
    if expected_names is not None and set(header) - {"__metadata__"} != expected_names:
        raise ValueError(f"Checkpoint shard tensor names do not match its index: {path.name}")
    ends = []
    for name, value in header.items():
        if name == "__metadata__":
            continue
        start, end = value["data_offsets"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError(f"Invalid tensor offsets: {path.name}")
        ends.append(end)
    if not ends or 8 + length + max(ends) != expected:
        raise ValueError(f"Incomplete safetensors payload: {path.name}")


def validate_amd_checkpoint(directory: Path, options: AmdNodeOptions, *,
                            engram_source: Path | None = None, profile: dict | None = None,
                            draft_directory: Path | None = None,
                            engram_directory: Path | None = None) -> AmdCheckpointReady:
    root = directory.expanduser().resolve()
    spec = profile if profile is not None else checkpoint_profile(options.profile_id)
    try:
        if options.profile_id == "ds411214":
            rank_info = _read_json(_contained(root, "strix_shard.json"))
            if (rank_info["repo"], rank_info["revision"], rank_info["rank"], rank_info["rows0"]) != (
                spec["repository"], spec["revision"], options.rank, 1056
            ):
                raise ValueError("Select the matching 1214 checkpoint for this node.")
            spec = spec["ranks"][options.rank]
        for name, digest in spec["expected_metadata"].items():
            path = _contained(root, name)
            _regular(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Use the pinned model metadata: {name}")
        index_bytes = _contained(root, "model.safetensors.index.json").read_bytes()
        if hashlib.sha256(index_bytes).hexdigest() != spec["index_sha256"]:
            raise ValueError("Prepare the matching model checkpoint index.")
        index = json.loads(index_bytes)
        names = set(index["weight_map"].values())
        if names != set(spec["expected_files"]):
            raise ValueError("The prepared checkpoint has missing or unexpected shard names.")
        remote_path = _contained(root, ".strix_remote.json")
        remote = _read_json(remote_path) if remote_path.exists() else {}
        if not isinstance(remote, dict) or not set(remote).issubset(names):
            raise ValueError("The peer shard map does not match the checkpoint.")
        storage_path = _contained(root, "vllm-amd-storage.json")
        storage = _read_json(storage_path) if storage_path.exists() else {}
        grouped = {name: {key for key, value in index["weight_map"].items() if value == name} for name in names}
        local = peer = 0
        for name in sorted(names):
            path = _contained(root, name)
            size = _regular(path)
            if size:
                if name in remote:
                    raise ValueError(f"Local shard is also marked remote: {name}")
                _safetensors(path, spec["expected_files"][name], grouped[name])
                local += 1
            else:
                source = storage.get("files", {}).get(name, {})
                if (storage.get("schema_version") != 1 or storage.get("revision") != spec["revision"]
                        or storage.get("rank") != options.rank
                        or storage.get("index_sha256") != spec["index_sha256"]
                        or source != {"source": "peer", "owner_rank": 1-options.rank,
                                      "size_bytes": spec["expected_files"][name]}):
                    raise ValueError(f"Prepare the explicit peer-backed checkpoint before using {name}.")
                url = urlsplit(remote.get(name, ""))
                if (url.scheme != "http" or url.netloc != "127.0.0.1:18999"
                        or url.path != "/" + name or url.query or url.fragment):
                    raise ValueError(f"Unexpected peer fallback origin: {name}")
                peer += 1
        if peer != len(remote):
            raise ValueError("The peer shard map contains an unused entry.")
        if options.profile_id == "ds411214":
            if peer:
                raise ValueError("Each 1214 node needs all of its local rank shards.")
            manifest = _contained(root, "engram/engram_manifest.json")
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != spec["engram_manifest_sha256"]:
                raise ValueError("Prepare the 1214 Engram tables for this node.")
            for name, size in spec["engram_sizes"].items():
                if _regular(_contained(root, "engram/" + name)) != size:
                    raise ValueError(f"Incomplete 1214 Engram table: {name}")
            if options.speculation == "dspark":
                draft = _contained(root.parent, "dspark")
                data = _contained(draft, "model.safetensors.index.json").read_bytes()
                if hashlib.sha256(data).hexdigest() != spec["draft_index_sha256"]:
                    raise ValueError("Prepare the 1214 DSpark index for this node.")
                links = set(json.loads(data)["weight_map"].values())
                links.update({"config.json", "tokenizer.json", "tokenizer_config.json",
                              "chat_template.jinja", "encoding", "strix_shard.json"})
                for name in links:
                    link = draft / name
                    if not link.is_symlink() or link.readlink() != Path("/models/deepseek") / name:
                        raise ValueError(f"Incorrect 1214 DSpark link: {name}")
            return AmdCheckpointReady(local, 0, False, 0)
        if options.profile_id != "ds41":
            if options.speculation == "dspark":
                if draft_directory is None:
                    raise ValueError("Select the matching DSpark drafter directory.")
                validate_amd_draft(draft_directory, spec["draft"])
            return AmdCheckpointReady(local, peer, False, 0)
        manifest_root = engram_directory.expanduser().resolve() if engram_directory else root / "engram"
        manifest = _read_json(_contained(manifest_root, "engram_manifest.json"))
        if manifest.get("encoding") != "e4m3_e8m0_32_row264" or manifest.get("row_bytes") != 264:
            raise ValueError("Prepare native FP8 Engram tables for this checkpoint.")
        if set(manifest["layers"]) != set(spec["engram_layers"]):
            raise ValueError("Both DeepSeek Engram layers must be prepared.")
        external_required = False
        row_checks = 0
        for layer, expected in spec["engram_layers"].items():
            table = manifest["layers"][layer]
            primes = expected["primes"]
            if table["primes"] != primes:
                raise ValueError("Engram head sizes do not match DeepSeek V4.1 Flash 1017.")
            heads = {entry["head"]: entry for entry in table["heads"]}
            required = set(range(options.rank * 12, (options.rank + 1) * 12))
            if len(table["heads"]) != 12 or set(heads) != required:
                raise ValueError("Engram heads must match the selected node role.")
            for head, entry in heads.items():
                if (entry["rows"] != primes[head]
                        or entry["first_row"] != sum(primes[:head])
                        or type(entry["offset"]) is not int or entry["offset"] < 0):
                    raise ValueError("Engram row metadata does not match the selected head.")
                container_path = PurePosixPath(entry["path"])
                if str(container_path) == "/models/engram-source.gguf":
                    external_required = True
                    if engram_source is None:
                        raise EngramSourceRequired("Select the Engram source file referenced by this checkpoint.")
                    data_path = engram_source.expanduser().resolve()
                else:
                    mount = PurePosixPath(spec["model_mount"])
                    if not container_path.is_relative_to(mount):
                        raise ValueError("Engram row files must use the checkpoint's mounted path.")
                    if engram_directory is not None:
                        if not container_path.is_relative_to(mount / "engram"):
                            raise ValueError("Downloaded Engram tables must use the checkpoint's Engram directory.")
                        data_path = _contained(manifest_root, str(container_path.relative_to(mount / "engram")))
                    else:
                        data_path = _contained(root, str(container_path.relative_to(mount)))
                try:
                    size = _regular(data_path)
                    if entry["offset"] + 264 * entry["rows"] > size:
                        raise ValueError("Engram row file is incomplete.")
                    with data_path.open("rb") as stream:
                        for sample in expected["samples"]:
                            if sample["head"] != head:
                                continue
                            stream.seek(entry["offset"] + 264 * sample["local_row"])
                            if hashlib.sha256(stream.read(264)).hexdigest() != sample["row264_sha256"]:
                                raise ValueError("Engram row data does not match the pinned checkpoint.")
                            row_checks += 1
                except OSError as error:
                    if str(container_path) == "/models/engram-source.gguf":
                        raise EngramSourceRequired("The Engram source file is missing or unreadable. Select an available source file.") from error
                    raise
        return AmdCheckpointReady(local, peer, external_required, row_checks)
    except (OSError, KeyError, IndexError, TypeError, AttributeError, struct.error, json.JSONDecodeError) as error:
        raise ValueError("Select a complete prepared vLLM-AMD checkpoint for this node.") from error


def validate_amd_draft(directory: Path, spec: dict) -> None:
    """Validate the separate unindexed drafter without requiring a tokenizer."""
    root=directory.expanduser().resolve()
    try:
        for name,digest in spec["expected_metadata"].items():
            path=_contained(root,name)
            _regular(path)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Use the pinned DSpark drafter metadata: {name}")
        if {p.name for p in root.glob("*.safetensors")} != set(spec["expected_files"]):
            raise ValueError("Select the complete matching DSpark drafter checkpoint.")
        for name,size in spec["expected_files"].items():
            _safetensors(_contained(root,name),size,None,spec["header_sha256"][name])
    except (OSError,KeyError,TypeError,struct.error,json.JSONDecodeError) as error:
        raise ValueError("Select a complete matching DSpark drafter directory.") from error


def validate_amd_node(options: AmdNodeOptions, layout: Path, cache: Path) -> None:
    devices = usb4_devices(layout)
    for device in ("/dev/kfd", *devices):
        if not stat.S_ISCHR(Path(device).stat().st_mode) or not os.access(device, os.R_OK | os.W_OK):
            raise ValueError(f"Device is unavailable to this user: {device}")
    render = list(Path("/dev/dri").glob("renderD*"))
    if not any(stat.S_ISCHR(path.stat().st_mode) and os.access(path, os.R_OK | os.W_OK) for path in render):
        raise ValueError("No accessible render device was found.")
    rows = json.loads(subprocess.check_output(["ip", "-j", "-4", "address", "show"], text=True))
    local = {address["local"] for row in rows for address in row.get("addr_info", [])}
    selected = {address["local"] for row in rows if row["ifname"] == options.control_interface
                for address in row.get("addr_info", [])}
    if options.local_address not in selected:
        raise ValueError("This computer’s LAN IP is not assigned to the selected LAN interface. Detect local setup or review Connection details.")
    if ((options.role == "head" and options.coordinator not in local)
            or (options.role == "worker" and options.coordinator in local)):
        raise ValueError("The API node LAN address must belong to the API node, not the worker. Check Node role and the address on both computers.")
    cache = cache.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=cache) as stream:
        stream.write(b"vllm-amd-cache-check")
        stream.flush()
