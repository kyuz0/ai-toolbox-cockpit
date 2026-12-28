import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any


BACKEND_IDS = frozenset({"loom", "maya", "llama_cpp", "vllm", "comfyui", "ds4", "gufo", "halogen", "r9v", "radiance", "bline", "xestrata", "strata", "affinity", "hipfire", "strix"})
FEATURE_STATES = frozenset({"supported", "experimental", "unavailable"})
FEATURE_IDS = frozenset({"interactive", "models", "server"})
CHANNELS = frozenset({"stable", "development", "experimental"})
MATURITY_STATES = frozenset({"stable", "experimental"})
LLAMA_KV_CACHE_TYPES = frozenset({"default", "f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"})
LLAMA_LOAD_MODES = frozenset({"none", "mmap", "dio"})
MODEL_KINDS = {
    "strix": "strix_native_bundle",
    "loom": "loom_package",
    "maya": "maya_native_pack",
    "hipfire": "hipfire_mq2r",
    "affinity": "affinity_native",
    "bline": "bline_pack",
    "xestrata": "xestrata_image",
    "strata": "strata_native_pack",
    "radiance": "radiance_container",
    "r9v": "r9v_package",
    "halogen": "hgn_bundle",
    "llama_cpp": "gguf",
    "ds4": "gguf_file",
    "gufo": "gguf_bundle",
    "vllm": "hf_repository",
    "comfyui": "workflow_bundle",
}


class CatalogError(ValueError):
    """Raised when a shipped catalogue is internally inconsistent."""


def _required_string(data: dict, key: str, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{context}.{key} must be a non-empty string")
    return value


def _required_string_list(data: dict, key: str, context: str) -> list[str]:
    value = data.get(key)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise CatalogError(f"{context}.{key} must be a non-empty array of strings")
    return value


def _validate_llama_download_bundles(data: dict, context: str) -> None:
    if "download_bundles" not in data:
        return
    bundles = data["download_bundles"]
    if not isinstance(bundles, dict) or not bundles:
        raise CatalogError(f"{context}.download_bundles must be a non-empty object")
    for name, files in bundles.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(files, list) or not files:
            raise CatalogError(f"{context}.download_bundles needs named, non-empty file lists")
        seen = set()
        for file in files:
            if not isinstance(file, dict):
                raise CatalogError(f"{context}.download_bundles files must be objects")
            path = _required_string(file, "path", context)
            if (PurePosixPath(path).is_absolute() or ".." in path.split("/") or "\\" in path
                    or path.startswith("-") or any(char in path for char in "*?[]") or path in seen):
                raise CatalogError(f"{context}.download_bundles has an invalid or duplicate exact path")
            if not path.endswith((".gguf", ".gguf_file")):
                raise CatalogError(f"{context}.download_bundles paths must be GGUF files")
            if type(file.get("size_bytes")) is not int or file["size_bytes"] <= 0:
                raise CatalogError(f"{context}.download_bundles.size_bytes must be a positive integer")
            seen.add(path)


def _validate_model_entry(backend_id: str, entry: dict[str, Any], context: str) -> None:
    _required_string(entry, "name", context)
    if backend_id == "strix":
        from ai_toolbox_cockpit.backends.strix.model_manager import StrixModel
        try:
            StrixModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
        return
    if backend_id == "loom":
        from ai_toolbox_cockpit.backends.loom.model_manager import LoomModel
        try:
            LoomModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "maya":
        from ai_toolbox_cockpit.backends.maya.model_manager import MayaModel
        try:
            MayaModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "hipfire":
        from ai_toolbox_cockpit.backends.hipfire.model_manager import HipfireModel
        try:
            HipfireModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "affinity":
        from ai_toolbox_cockpit.backends.affinity.model_manager import AffinityModel
        try:
            AffinityModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "bline":
        from ai_toolbox_cockpit.backends.bline.model_manager import Profile
        try:
            Profile.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "xestrata":
        from ai_toolbox_cockpit.backends.xestrata.model_manager import Profile
        try:
            Profile.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "strata":
        from ai_toolbox_cockpit.backends.strata.model_manager import StrataModel
        try:
            StrataModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "radiance":
        from ai_toolbox_cockpit.backends.radiance.model_manager import RadianceModel
        try:
            RadianceModel.from_entry(entry)
        except (KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"{context}: {error}") from error
    elif backend_id == "llama_cpp":
        _required_string(entry, "repo", context)
        _validate_llama_download_bundles(entry, context)
        profiles = entry.get("inference_profiles", {})
        if not isinstance(profiles, dict):
            raise CatalogError(f"{context}.inference_profiles must be an object")
        mode = entry.get("server_mode", "completion")
        if mode not in {"completion", "embedding", "speech", "transcription"}:
            raise CatalogError(f"{context}.server_mode is unsupported")
        if mode in {"speech", "transcription"}:
            for field in ("revision", "alias", "recommended_pattern", "audio_projector"):
                _required_string(entry, field, context)
            for field in ("recommended_pattern", "audio_projector"):
                filename = entry[field]
                if not filename.endswith(".gguf") or any(c in filename for c in "/\\*?[]") or filename.startswith("-"):
                    raise CatalogError(f"{context}.{field} must name one GGUF file")
            if not entry["audio_projector"].startswith("mmproj-"):
                raise CatalogError(f"{context}.audio_projector must name an audio projector")
            if type(entry.get("port")) is not int or not 1 <= entry["port"] <= 65535:
                raise CatalogError(f"{context}.port must be a valid server port")
            target = entry["recommended_pattern"]
            bundle = entry.get("download_bundles", {}).get(target, [])
            if {item["path"] for item in bundle} != {target, entry["audio_projector"]}:
                raise CatalogError(f"{context} needs weights and audio projector in the same bundle")
            allocations = entry.get("speech_allocations", {})
            if not isinstance(allocations, dict):
                raise CatalogError(f"{context}.speech_allocations must be an object")
            for allocation in allocations.values():
                if not isinstance(allocation, dict) or not isinstance(allocation.get("server_defaults"), dict):
                    raise CatalogError(f"{context} needs speech allocation defaults")
                for field in ("name", "note", "args"):
                    _required_string(allocation, field, context)
        if mode == "embedding" and entry.get("pooling") not in {"mean", "cls", "last"}:
            raise CatalogError(f"{context}.pooling must produce one embedding per input")
        server_defaults = entry.get("server_defaults", {})
        if not isinstance(server_defaults, dict):
            raise CatalogError(f"{context}.server_defaults must be an object")
        toolbox_defaults = entry.get("toolbox_defaults", {})
        if not isinstance(toolbox_defaults, dict):
            raise CatalogError(f"{context}.toolbox_defaults must be an object")
        auxiliary_downloads = entry.get("auxiliary_downloads", [])
        if not isinstance(auxiliary_downloads, list):
            raise CatalogError(f"{context}.auxiliary_downloads must be an array")
        for index, download in enumerate(auxiliary_downloads):
            download_context = f"{context}.auxiliary_downloads[{index}]"
            if not isinstance(download, dict):
                raise CatalogError(f"{download_context} must be an object")
            for key in ("name", "repo", "role", "recommended_filename", "description"):
                _required_string(download, key, download_context)
            if download["role"] not in {"mtp", "vision_projector", "dspark", "engram"}:
                raise CatalogError(f"{download_context}.role is unsupported")
            _validate_llama_download_bundles(download, download_context)
        projector = entry.get("vision_projector") or {}
        if "repo" in projector:
            repo = projector["repo"]
            if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo):
                raise CatalogError(f"{context}.vision_projector.repo must identify a Hugging Face repository")
            if not any(item.get("repo") == repo and item.get("role") == "vision_projector" for item in auxiliary_downloads):
                raise CatalogError(f"{context}.vision_projector.repo needs a matching auxiliary download")
        engram = entry.get("engram")
        if engram is not None:
            if not isinstance(engram, dict):
                raise CatalogError(f"{context}.engram must be an object")
            _required_string_list(engram, "patterns", f"{context}.engram")
            if "required" in engram and not isinstance(engram["required"], bool):
                raise CatalogError(f"{context}.engram.required must be boolean")
            if "size_bytes" in engram and (type(engram["size_bytes"]) is not int or engram["size_bytes"] <= 0):
                raise CatalogError(f"{context}.engram.size_bytes must be a positive integer")
            if "replaceable_last_shards" in engram:
                for name in _required_string_list(engram, "replaceable_last_shards", f"{context}.engram"):
                    match = re.fullmatch(r".+-(\d{5})-of-(\d{5})\.gguf", name)
                    if not match or int(match[1]) <= 1 or match[1] != match[2]:
                        raise CatalogError(f"{context}.engram may replace only an explicitly named final shard")
        for toolbox_id, defaults in [(None, server_defaults), *toolbox_defaults.items()]:
            defaults_context = f"{context}.server_defaults" if toolbox_id is None else f"{context}.toolbox_defaults.{toolbox_id}"
            if toolbox_id is not None and (not isinstance(toolbox_id, str) or not toolbox_id.strip()):
                raise CatalogError(f"{context}.toolbox_defaults keys must be toolbox IDs")
            if not isinstance(defaults, dict):
                raise CatalogError(f"{defaults_context} must be an object")
            unknown = set(defaults).difference({
                "context_size", "batch_size", "ubatch_size",
                "parallel_sequences", "gpu_layers", "kv_cache_type",
                "flash_attention", "load_mode",
            })
            if unknown:
                raise CatalogError(
                    f"{defaults_context} has unsupported settings: {', '.join(sorted(unknown))}"
                )
            for key in (
                "context_size", "batch_size", "ubatch_size",
                "parallel_sequences",
            ):
                value = defaults.get(key)
                if value is not None and (not isinstance(value, int) or value <= 0):
                    raise CatalogError(f"{defaults_context}.{key} must be a positive integer")
            gpu_layers = defaults.get("gpu_layers")
            if gpu_layers is not None and (
                not isinstance(gpu_layers, int) or gpu_layers < 0
            ):
                raise CatalogError(
                    f"{defaults_context}.gpu_layers must be a non-negative integer or null"
                )
            kv_cache_type = defaults.get("kv_cache_type")
            if kv_cache_type is not None and kv_cache_type not in LLAMA_KV_CACHE_TYPES.difference({"default"}):
                raise CatalogError(f"{defaults_context}.kv_cache_type is unsupported")
            flash_attention = defaults.get("flash_attention")
            if flash_attention is not None and not isinstance(flash_attention, bool):
                raise CatalogError(
                    f"{defaults_context}.flash_attention must be a boolean"
                )
            load_mode = defaults.get("load_mode")
            if load_mode is not None and load_mode not in LLAMA_LOAD_MODES:
                raise CatalogError(f"{defaults_context}.load_mode is unsupported")
        if "match_filename_patterns" in entry:
            _required_string_list(entry, "match_filename_patterns", context)
        mtp = entry.get("mtp")
        if mtp is not None:
            if not isinstance(mtp, dict):
                raise CatalogError(f"{context}.mtp must be an object")
            if mtp.get("supported") is not True:
                raise CatalogError(f"{context}.mtp.supported must be true")
            for key in ("default_draft_n", "default_np"):
                value = mtp.get(key)
                if not isinstance(value, int) or value <= 0:
                    raise CatalogError(f"{context}.mtp.{key} must be a positive integer")
            if "draft_models" in mtp:
                _required_string_list(mtp, "draft_models", f"{context}.mtp")
        dspark = entry.get("dspark")
        if dspark is not None:
            if not isinstance(dspark, dict):
                raise CatalogError(f"{context}.dspark must be an object")
            if dspark.get("supported") is not True:
                raise CatalogError(f"{context}.dspark.supported must be true")
            patterns = _required_string_list(dspark, "patterns", f"{context}.dspark")
            default_pattern = _required_string(dspark, "default_pattern", f"{context}.dspark")
            if default_pattern not in patterns:
                raise CatalogError(f"{context}.dspark.default_pattern must be listed in patterns")
            for key in ("default_draft_n", "default_ngl"):
                value = dspark.get(key)
                if not isinstance(value, int) or value <= 0:
                    raise CatalogError(f"{context}.dspark.{key} must be a positive integer")
            if dspark.get("fit") not in {"on", "off"}:
                raise CatalogError(f"{context}.dspark.fit must be 'on' or 'off'")
    elif backend_id == "r9v":
        for key in ("repo", "revision", "quant", "license", "profile_note"):
            _required_string(entry, key, context)
        if not re.fullmatch(r"[0-9a-f]{40}", entry["revision"]):
            raise CatalogError(f"{context}.revision must pin a full commit SHA")
        if entry.get("platform_id") != "r9700":
            raise CatalogError(f"{context}.platform_id must be r9700")
        files = entry.get("files")
        if not isinstance(files, list) or not files:
            raise CatalogError(f"{context}.files must be a non-empty array")
        paths: set[str] = set()
        roles: list[str] = []
        for item in files:
            if not isinstance(item, dict):
                raise CatalogError(f"{context}.files must contain objects")
            path = _required_string(item, "path", context)
            if (PurePosixPath(path).is_absolute() or ".." in path.split("/")
                    or "\\" in path or path.startswith("-") or path in paths):
                raise CatalogError(f"{context}.files has an invalid or duplicate path")
            paths.add(path)
            roles.append(_required_string(item, "role", context))
            if type(item.get("size_bytes")) is not int or item["size_bytes"] <= 0:
                raise CatalogError(f"{context}.files.size_bytes must be a positive integer")
            if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
                raise CatalogError(f"{context}.files.sha256 must be a SHA256 digest")
        if roles.count("target") != 3 or not {
            "mtp-config", "mtp-checkpoint", "vision-projector", "tokenizer",
            "model-config", "chat-template", "expert-placement", "license",
        }.issubset(roles):
            raise CatalogError(f"{context}.files must include all target shards, MTP, vision, tokenizer and placement")
        ple = entry.get("ple", {})
        if (not isinstance(ple, dict) or ple.get("filename") != "per_layer_token_embd.iq4_nl.bin"
                or type(ple.get("size_bytes")) is not int or ple["size_bytes"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", str(ple.get("sha256", "")))):
            raise CatalogError(f"{context}.ple must specify the extracted filename, size and SHA256")
    elif backend_id == "halogen":
        if "subdirectory" in entry:
            directory = _required_string(entry, "subdirectory", context)
            if (PurePosixPath(directory).is_absolute() or ".." in directory.split("/")
                    or "\\" in directory or ":" in directory or directory.startswith("-")):
                raise CatalogError(f"{context}.subdirectory must be a safe relative directory")
        if entry.get("default_draft_head", "builtin") not in {"builtin", "fast"}:
            raise CatalogError(f"{context}.default_draft_head must be builtin or fast")
        if entry.get("default_draft_head") == "fast" and not entry.get("fast_draft_head"):
            raise CatalogError(f"{context}.default_draft_head fast requires fast_draft_head")
        if "reasoning_effort" in entry and entry["reasoning_effort"] not in {"off", "low", "high", "xhigh"}:
            raise CatalogError(f"{context}.reasoning_effort is unsupported")
        if "generation_defaults" in entry:
            defaults = entry["generation_defaults"]
            fields = {"max_tokens", "max_thinking_tokens", "thinking_answer_room"}
            if not isinstance(defaults, dict) or set(defaults) != fields:
                raise CatalogError(f"{context}.generation_defaults needs {', '.join(sorted(fields))}")
            if any(type(value) is not int or value < 1 for value in defaults.values()):
                raise CatalogError(f"{context}.generation_defaults must be positive integers")
            if defaults["max_thinking_tokens"] + defaults["thinking_answer_room"] > defaults["max_tokens"]:
                raise CatalogError(f"{context}.generation_defaults exceeds the combined output budget")
        for key in ("repo", "revision", "quant", "checkpoint", "tokenizer_dir"):
            _required_string(entry, key, context)
        if "served_model_name" in entry:
            _required_string(entry, "served_model_name", context)
        defaults = entry.get("server_defaults", {})
        if (not isinstance(defaults, dict) or defaults.keys() - {"context", "pool", "slots"}
                or any(type(value) is not int or value < 1 for value in defaults.values())):
            raise CatalogError(f"{context}.server_defaults must contain positive integer allocations")
        files = entry.get("files")
        if not isinstance(files, list) or not files:
            raise CatalogError(f"{context}.files must be a non-empty array")
        fast_head = entry.get("fast_draft_head")
        if "fast_draft_head" in entry:
            if not isinstance(fast_head, dict) or "source" not in fast_head or "ngram_table" not in entry:
                raise CatalogError(f"{context}.fast_draft_head requires a pinned source and a separate n-gram table")
            head_path = _required_string(fast_head, "path", f"{context}.fast_draft_head")
            head_filename = ("qwen4-35b-a3b-drafter-v2.hgn"
                             if PurePosixPath(entry["checkpoint"]).name == "qwen4-35b-a3b-ht4.hgn"
                             else "qwen38-flash-next-drafter-r2-ht4.hgn")
            expected = PurePosixPath(entry["checkpoint"]).parent / head_filename
            if PurePosixPath(head_path) != expected:
                raise CatalogError(f"{context}.fast_draft_head must use the Halogen filename beside the checkpoint")
        paths: set[str] = set()
        files_to_check = [*files, fast_head] if fast_head else files
        for item in files_to_check:
            if not isinstance(item, dict):
                raise CatalogError(f"{context}.files must contain objects")
            path = _required_string(item, "path", context)
            if (PurePosixPath(path).is_absolute() or ".." in path.split("/")
                    or "\\" in path or path.startswith("-") or path in paths):
                raise CatalogError(f"{context}.files has an invalid or duplicate path")
            paths.add(path)
            size = item.get("size_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise CatalogError(f"{context}.files.size_bytes must be a positive integer")
            if "source" in item:
                source = item["source"]
                if not isinstance(source, dict):
                    raise CatalogError(f"{context}.files.source must be a repository and pinned revision")
                repo = _required_string(source, "repo", f"{context}.files.source")
                revision = _required_string(source, "revision", f"{context}.files.source")
                if repo.startswith("-") or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
                    raise CatalogError(f"{context}.files.source.repo must identify a Hugging Face repository")
                if not re.fullmatch(r"[0-9a-f]{40}", revision):
                    raise CatalogError(f"{context}.files.source.revision must pin a full commit SHA")
        if "embedded_ngram" in entry and type(entry["embedded_ngram"]) is not bool:
            raise CatalogError(f"{context}.embedded_ngram must be a boolean")
        companions = [key for key in ("overlay", "ngram_table") if key in entry]
        if len(companions) + bool(entry.get("embedded_ngram")) != 1:
            raise CatalogError(f"{context} requires exactly one of overlay or ngram_table, or an embedded n-gram table")
        hgn_files = {entry["checkpoint"], *(_required_string(entry, key, context) for key in companions)}
        required = {*hgn_files, f"{entry['tokenizer_dir']}/tokenizer.json",
                    f"{entry['tokenizer_dir']}/tokenizer_config.json"}
        if fast_head:
            paths.remove(fast_head["path"])
        if not required.issubset(paths):
            raise CatalogError(f"{context}.files must include checkpoint, required companion files and tokenizer")
        if any(not path.endswith(".hgn") for path in hgn_files):
            raise CatalogError(f"{context} requires HGN checkpoint and companion files")
        if "vision_tower" in entry:
            tower = _required_string(entry, "vision_tower", context)
            if tower not in paths or not tower.endswith(".hgn"):
                raise CatalogError(f"{context}.vision_tower must name an HGN file included in files")
    elif backend_id == "ds4":
        for key in ("repo", "filename", "family"):
            _required_string(entry, key, context)
        revision = entry.get("revision")
        if revision is not None:
            revision = _required_string(entry, "revision", context)
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise CatalogError(f"{context}.revision must pin a full commit SHA")
        artifact_role = entry.get("artifact_role", "main")
        if artifact_role not in {"main", "vision_encoder", "dspark_support", "mtp"}:
            raise CatalogError(f"{context}.artifact_role is unsupported")
        size = entry.get("size_gb")
        if not isinstance(size, (int, float)) or size <= 0:
            raise CatalogError(f"{context}.size_gb must be positive")
    elif backend_id == "gufo":
        modality = entry.get("modality", "llm")
        if modality not in {"llm", "tts", "asr"}:
            raise CatalogError(f"{context}.modality must be llm, tts or asr")
        if entry.get("speech_device", "gpu") not in {"gpu", "npu"}:
            raise CatalogError(f"{context}.speech_device must be gpu or npu")
        if modality in {"tts", "asr"} and (entry.get("speculation") or entry.get("vision")):
            raise CatalogError(f"{context}: speech profiles cannot use LLM sidecars")
        for key in (
            "repo", "revision", "family", "quant", "directory",
            "model_path", "served_model_name",
        ):
            _required_string(entry, key, context)
        if not re.fullmatch(r"[0-9a-f]{40}", entry["revision"]):
            raise CatalogError(f"{context}.revision must pin a full commit SHA")
        directory = PurePosixPath(entry["directory"])
        if directory.is_absolute() or ".." in directory.parts or "\\" in entry["directory"] or entry["directory"].startswith("-"):
            raise CatalogError(f"{context}.directory must be a safe relative path")
        context_size = entry.get("context_size")
        if not isinstance(context_size, int) or context_size <= 0:
            raise CatalogError(f"{context}.context_size must be a positive integer")
        pin = entry.get("image_pin")
        if pin is not None:
            if not isinstance(pin, dict) or set(pin) != {"toolbox_image", "image"}:
                raise CatalogError(f"{context}.image_pin requires toolbox_image and image")
            base = _required_string(pin, "toolbox_image", context)
            image = _required_string(pin, "image", context)
            repository = base.rsplit(":", 1)[0]
            if not re.fullmatch(re.escape(repository) + r"@sha256:[0-9a-f]{64}", image):
                raise CatalogError(f"{context}.image_pin must pin the selected image repository")
        sampling = entry.get("sampling_defaults", {})
        if not isinstance(sampling, dict) or set(sampling).difference({"temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "preserve_thinking"}):
            raise CatalogError(f"{context}.sampling_defaults has unsupported controls")
        for key, value in sampling.items():
            if key == "preserve_thinking":
                if value not in {"on", "off"}:
                    raise CatalogError(f"{context}.sampling_defaults.preserve_thinking must be on or off")
            elif type(value) not in {int, float}:
                raise CatalogError(f"{context}.sampling_defaults values must be numeric")
        defaults = entry.get("server_defaults", {})
        if not isinstance(defaults, dict) or set(defaults).difference({"max_tokens"}):
            raise CatalogError(f"{context}.server_defaults supports max_tokens only")
        output_tokens = defaults.get("max_tokens", 32768)
        if type(output_tokens) is not int or (output_tokens != -1 and not 1 <= output_tokens <= 262144):
            raise CatalogError(f"{context}.server_defaults.max_tokens must be -1 or between 1 and 262144")
        files = entry.get("files")
        if not isinstance(files, list) or not files:
            raise CatalogError(f"{context}.files must be a non-empty array")
        paths: set[str] = set()
        for item in files:
            if not isinstance(item, dict):
                raise CatalogError(f"{context}.files must contain objects")
            path = _required_string(item, "path", context)
            if (PurePosixPath(path).is_absolute() or ".." in path.split("/")
                    or "\\" in path or path.startswith("-") or path in paths):
                raise CatalogError(f"{context}.files has an invalid or duplicate path")
            paths.add(path)
            size = item.get("size_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise CatalogError(f"{context}.files.size_bytes must be a positive integer")
            digest = item.get("sha256")
            if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
                raise CatalogError(f"{context}.files.sha256 must be a SHA256 digest")
        if entry["model_path"] not in paths:
            raise CatalogError(f"{context}.model_path must be included in files")
        vision = entry.get("vision")
        if vision is not None:
            vision_context = f"{context}.vision"
            if not isinstance(vision, dict):
                raise CatalogError(f"{vision_context} must be an object")
            for key in ("repo", "revision", "directory", "path", "sha256"):
                _required_string(vision, key, vision_context)
            if vision["repo"] != entry["repo"] or vision["revision"] != entry["revision"]:
                raise CatalogError(f"{vision_context} must match the target repository and revision")
            for key in ("directory", "path"):
                value = vision[key]
                path = PurePosixPath(value)
                if path.is_absolute() or ".." in path.parts or "\\" in value or value.startswith("-"):
                    raise CatalogError(f"{vision_context}.{key} must be a safe relative path")
            if vision["path"] != "mmproj-BF16.gguf" and vision["path"] != "mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf":
                raise CatalogError(f"{vision_context}.path must name the matching BF16 projector")
            size = vision.get("size_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise CatalogError(f"{vision_context}.size_bytes must be a positive integer")
            if not re.fullmatch(r"[0-9a-f]{64}", vision["sha256"]):
                raise CatalogError(f"{vision_context}.sha256 must be a SHA256 digest")
        speculation = entry.get("speculation")
        if speculation is not None:
            if not isinstance(speculation, dict):
                raise CatalogError(f"{context}.speculation must be an object")
            embedded = speculation.get("embedded", False)
            if type(embedded) is not bool:
                raise CatalogError(f"{context}.speculation.embedded must be boolean")
            if embedded:
                if speculation.get("mode") != "mtp":
                    raise CatalogError(f"{context}.speculation.embedded requires MTP")
                if set(speculation).difference({"mode", "embedded", "draft_tokens"}):
                    raise CatalogError(f"{context}.speculation.embedded has no sidecar fields")
            else:
                for key in ("mode", "repo", "revision", "path"):
                    _required_string(speculation, key, f"{context}.speculation")
                if speculation["mode"] not in {"mtp", "dflash2", "dspark"}:
                    raise CatalogError(f"{context}.speculation.mode is unsupported")
                if not re.fullmatch(r"[0-9a-f]{40}", speculation["revision"]):
                    raise CatalogError(f"{context}.speculation.revision must pin a full commit SHA")
                sidecar_path = speculation["path"]
                if (PurePosixPath(sidecar_path).is_absolute() or ".." in sidecar_path.split("/")
                        or "\\" in sidecar_path or sidecar_path.startswith("-")):
                    raise CatalogError(f"{context}.speculation.path is invalid")
                sidecar_directory = speculation.get("directory")
                if sidecar_directory is not None:
                    sidecar_directory = _required_string(
                        speculation, "directory", f"{context}.speculation"
                    )
                    directory_path = PurePosixPath(sidecar_directory)
                    if (directory_path.is_absolute() or ".." in directory_path.parts
                            or "\\" in sidecar_directory or sidecar_directory.startswith("-")):
                        raise CatalogError(f"{context}.speculation.directory is invalid")
                size = speculation.get("size_bytes")
                if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                    raise CatalogError(f"{context}.speculation.size_bytes must be a positive integer")
                digest = speculation.get("sha256")
                if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
                    raise CatalogError(f"{context}.speculation.sha256 must be a SHA256 digest")
            draft_tokens = speculation.get("draft_tokens")
            mode = speculation["mode"]
            if mode == "dflash2" or (mode == "mtp" and "draft_tokens" in speculation):
                if not isinstance(draft_tokens, int) or isinstance(draft_tokens, bool) or not 1 <= draft_tokens <= 7:
                    raise CatalogError(
                        f"{context}.speculation.draft_tokens must be between 1 and 7 "
                        f"for {mode}"
                    )
            elif draft_tokens is not None:
                raise CatalogError(
                    f"{context}.speculation.draft_tokens is valid only for MTP or DFlash2"
                )
    elif backend_id == "vllm":
        _required_string(entry, "repo", context)
        if "download" in entry:
            revision = _required_string(entry, "revision", context)
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise CatalogError(f"{context}.revision must identify the model artifact")
            download = entry["download"]
            if not isinstance(download, dict):
                raise CatalogError(f"{context}.download must be an object")
            _required_string(download, "directory", context)
            files = download.get("files")
            if not isinstance(files, list) or not files:
                raise CatalogError(f"{context}.download.files must be nonempty")
            paths = set()
            for item in files:
                path = _required_string(item, "path", context)
                if PurePosixPath(path).is_absolute() or ".." in path.split("/") or "\\" in path or path.startswith("-") or path in paths:
                    raise CatalogError(f"{context}.download.files contains an invalid path")
                paths.add(path)
                if type(item.get("size_bytes")) is not int or item["size_bytes"] <= 0:
                    raise CatalogError(f"{context}.download.files requires positive byte counts")
                if "sha256" in item and not re.fullmatch(r"[0-9a-f]{64}", str(item["sha256"])):
                    raise CatalogError(f"{context}.download.files has an invalid hash")
            if "config.json" not in paths or not any(path.endswith(".safetensors") for path in paths):
                raise CatalogError(f"{context}.download.files requires config and weights")

        valid_tp = entry.get("valid_tp")
        if not isinstance(valid_tp, list) or not valid_tp or not all(isinstance(value, int) and value > 0 for value in valid_tp):
            raise CatalogError(f"{context}.valid_tp must contain positive integers")
        _required_string_list(entry, "extra_flags", context) if entry.get("extra_flags") else None
        environment = entry.get("env", {})
        if not isinstance(environment, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
        ):
            raise CatalogError(f"{context}.env must map strings to strings")
    else:
        for key in ("recipe_id", "script"):
            _required_string(entry, key, context)
        _required_string_list(entry, "keywords", context)
        variants = entry.get("variants")
        if not isinstance(variants, list) or not variants:
            raise CatalogError(f"{context}.variants must be a non-empty array")
        for variant_index, variant in enumerate(variants):
            variant_context = f"{context}.variants[{variant_index}]"
            if not isinstance(variant, dict):
                raise CatalogError(f"{variant_context} must be an object")
            _required_string(variant, "name", variant_context)
            _required_string_list(variant, "args", variant_context)


def _validate_calibrated_ubatches(
    config: dict[str, Any], model_ids: set[str], context: str
) -> None:
    records = config.get("calibrated_ubatches", [])
    if not isinstance(records, list):
        raise CatalogError(f"{context}.calibrated_ubatches must be an array")

    selectors: set[tuple[str, str, str, str, str]] = set()
    for index, record in enumerate(records):
        record_context = f"{context}.calibrated_ubatches[{index}]"
        if not isinstance(record, dict):
            raise CatalogError(f"{record_context} must be an object")
        allowed = {
            "model_id", "toolbox_id", "filename_pattern", "serving_config",
            "kv_cache_type", "batch_size", "ubatch_size", "source_job",
            "source_job_status",
        }
        unknown = set(record).difference(allowed)
        if unknown:
            raise CatalogError(
                f"{record_context} has unsupported fields: {', '.join(sorted(unknown))}"
            )

        model_id = _required_string(record, "model_id", record_context)
        toolbox_id = _required_string(record, "toolbox_id", record_context)
        filename_pattern = _required_string(record, "filename_pattern", record_context)
        serving_config = _required_string(record, "serving_config", record_context)
        kv_cache_type = _required_string(record, "kv_cache_type", record_context)
        if model_id not in model_ids:
            raise CatalogError(f"{record_context}.model_id references unknown llama.cpp model")
        if kv_cache_type not in LLAMA_KV_CACHE_TYPES:
            raise CatalogError(f"{record_context}.kv_cache_type is unsupported")
        for key in ("batch_size", "ubatch_size"):
            value = record.get(key)
            if not isinstance(value, int) or value <= 0:
                raise CatalogError(f"{record_context}.{key} must be a positive integer")

        selector = (model_id, toolbox_id, filename_pattern, serving_config, kv_cache_type)
        if selector in selectors:
            raise CatalogError(f"{record_context} duplicates a calibrated ubatch selector")
        selectors.add(selector)

        _required_string(record, "source_job", record_context)
        source_job_status = _required_string(record, "source_job_status", record_context)
        if source_job_status not in {"complete", "partial", "failed"}:
            raise CatalogError(f"{record_context}.source_job_status is unsupported")


def _validate_performance_profiles(backend_config: dict, backend: str, context: str) -> None:
    performance = backend_config.get("performance_profiles", {})
    if not isinstance(performance, dict):
        raise CatalogError(f"{context}.performance_profiles must be an object")
    fields = {"llama_cpp": {"context_size", "parallel_sequences", "batch_size", "ubatch_size"}, "vllm": {"max_num_seqs"}}.get(backend, set())
    for key, profile in performance.items():
        _required_string(profile, "name", context)
        _required_string(profile, "note", context)
        defaults = profile.get("server_defaults", {})
        if not isinstance(defaults, dict) or not defaults or set(defaults) - fields or any(type(value) is not int or value <= 0 for value in defaults.values()):
            raise CatalogError(f"{context}.performance_profiles has unsupported server settings")
        concurrency = profile.get("client_concurrency", [])
        if not isinstance(concurrency, list) or not concurrency or any(type(value) is not int or not 1 <= value <= 16 for value in concurrency):
            raise CatalogError(f"{context}.performance_profiles has invalid client concurrency")


def _validate_llama_toolbox_backend_config(
    config: dict[str, Any], context: str
) -> None:
    """Validate optional llama.cpp policy owned by one toolbox/fork."""
    profiles = config.get("launch_profiles", {})
    if not isinstance(profiles, dict):
        raise CatalogError(f"{context}.launch_profiles must be an object")
    for key, profile in profiles.items():
        if not isinstance(profile, dict) or "launch_profiles" in profile:
            raise CatalogError(f"{context}.launch_profiles must contain flat profile objects")
        _required_string(profile, "name", context)
        if set(profile) - {"name", "recommended_use", "performance_profiles"}:
            raise CatalogError(f"{context}.launch_profiles has unsupported fields")
        _validate_performance_profiles(profile, "llama_cpp", context)
        _validate_llama_toolbox_backend_config(profile, f"{context}.launch_profiles.{key}")
    recommended = config.get("recommended_use")
    if recommended is None:
        return
    if not isinstance(recommended, dict):
        raise CatalogError(f"{context}.recommended_use must be an object")
    for key in (
        "platform_id",
        "model_id",
        "model_display_name",
        "message",
        "documentation_url",
    ):
        _required_string(recommended, key, f"{context}.recommended_use")

    has_pattern = "model_filename_pattern" in recommended
    has_patterns = "model_filename_patterns" in recommended
    if has_pattern == has_patterns:
        raise CatalogError(
            f"{context}.recommended_use must declare exactly one of "
            "model_filename_pattern or model_filename_patterns"
        )
    if has_pattern:
        _required_string(
            recommended, "model_filename_pattern", f"{context}.recommended_use"
        )
    else:
        _required_string_list(
            recommended, "model_filename_patterns", f"{context}.recommended_use"
        )

    notes = recommended.get("notes", [])
    if not isinstance(notes, list) or not all(
        isinstance(note, str) and note.strip() for note in notes
    ):
        raise CatalogError(
            f"{context}.recommended_use.notes must be an array of non-empty strings"
        )

    sidecar = recommended.get("sidecar")
    if sidecar is not None:
        if not isinstance(sidecar, dict):
            raise CatalogError(f"{context}.recommended_use.sidecar must be an object")
        for key in ("repo", "filename"):
            _required_string(sidecar, key, f"{context}.recommended_use.sidecar")

    defaults = recommended.get("server_defaults")
    if not isinstance(defaults, dict):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults must be an object"
        )
    unknown = set(defaults).difference({
        "context_size", "batch_size", "ubatch_size", "gpu_layers",
        "parallel_sequences", "kv_cache_type", "load_mode",
        "flash_attention", "extra_args", "hip_devices", "mtp_enabled", "mtp", "environment",
    })
    if unknown:
        raise CatalogError(
            f"{context}.recommended_use.server_defaults has unsupported settings: "
            f"{', '.join(sorted(unknown))}"
        )
    environment = defaults.get("environment", {})
    if not isinstance(environment, dict) or any(
        not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
        or not isinstance(value, str) or "\x00" in value
        for key, value in environment.items()
    ):
        raise CatalogError(f"{context}.recommended_use.server_defaults.environment must map valid variable names to strings")
    for key in ("context_size", "batch_size", "ubatch_size", "parallel_sequences"):
        value = defaults.get(key)
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise CatalogError(
                f"{context}.recommended_use.server_defaults.{key} must be a positive integer"
            )
    gpu_layers = defaults.get("gpu_layers")
    if gpu_layers is not None and (
        not isinstance(gpu_layers, int) or gpu_layers < 0
    ):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.gpu_layers must be a non-negative integer"
        )
    if (
        "load_mode" in defaults
        and defaults["load_mode"] not in LLAMA_LOAD_MODES
    ):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.load_mode is unsupported"
        )
    if "flash_attention" in defaults and not isinstance(
        defaults["flash_attention"], bool
    ):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.flash_attention must be boolean"
        )
    if "kv_cache_type" in defaults and defaults["kv_cache_type"] not in LLAMA_KV_CACHE_TYPES.difference({"default"}):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.kv_cache_type is unsupported"
        )
    if "extra_args" in defaults and not isinstance(defaults["extra_args"], str):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.extra_args must be a string"
        )
    if "hip_devices" in defaults:
        _required_string(
            defaults,
            "hip_devices",
            f"{context}.recommended_use.server_defaults",
        )
    if "mtp_enabled" in defaults and not isinstance(defaults["mtp_enabled"], bool):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.mtp_enabled must be boolean"
        )
    if defaults.get("mtp_enabled") is False and "mtp" in defaults:
        raise CatalogError(
            f"{context}.recommended_use.server_defaults cannot disable and configure MTP"
        )

    mtp = defaults.get("mtp")
    if mtp is None:
        return
    if not isinstance(mtp, dict):
        raise CatalogError(f"{context}.recommended_use.server_defaults.mtp must be an object")
    for key in ("default_draft_n", "default_np"):
        value = mtp.get(key)
        if not isinstance(value, int) or value <= 0:
            raise CatalogError(
                f"{context}.recommended_use.server_defaults.mtp.{key} must be a positive integer"
            )
    spec_types = _required_string_list(
        mtp, "spec_types", f"{context}.recommended_use.server_defaults.mtp"
    )
    if set(spec_types).difference({"draft-mtp", "ngram-mod"}) or "draft-mtp" not in spec_types:
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.mtp.spec_types is unsupported"
        )
    for key in ("ngram_mod_n_max", "ngram_mod_n_match"):
        value = mtp.get(key)
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise CatalogError(
                f"{context}.recommended_use.server_defaults.mtp.{key} must be a positive integer"
            )
    if "draft_gpu_layers" in mtp and (type(mtp["draft_gpu_layers"]) is not int or mtp["draft_gpu_layers"] < 0):
        raise CatalogError(f"{context}.mtp.draft_gpu_layers must be a non-negative integer")
    if "draft_device" in mtp:
        device = _required_string(mtp, "draft_device", f"{context}.mtp")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", device):
            raise CatalogError(f"{context}.mtp.draft_device must be one device name")
    if "backend_sampling" in mtp and type(mtp["backend_sampling"]) is not bool:
        raise CatalogError(f"{context}.mtp.backend_sampling must be boolean")
    p_min = mtp.get("spec_draft_p_min")
    if p_min is not None and (
        not isinstance(p_min, (int, float)) or isinstance(p_min, bool)
        or not 0 <= p_min <= 1
    ):
        raise CatalogError(
            f"{context}.recommended_use.server_defaults.mtp.spec_draft_p_min must be between 0 and 1"
        )


@dataclass(frozen=True)
class RuntimeProfile:
    id: str
    engine_args: tuple[str, ...]


@dataclass(frozen=True)
class Toolbox:
    id: str
    backend: str
    name: str
    container_name: str
    group: str
    image: str
    channel: str
    maturity: str
    description: str
    runtime_profile: str
    features: dict[str, str]
    server_binary: str = ""
    supports_load_mode: bool = False
    backend_config: dict[str, Any] | None = None
    toolbox_compatible: bool = True

    def feature_state(self, feature: str) -> str:
        return self.features.get(feature, "unavailable")


@dataclass(frozen=True)
class Platform:
    id: str
    name: str
    description: str
    toolbox_ids: tuple[str, ...]
    defaults: dict[str, str]


@dataclass(frozen=True)
class ToolboxCatalog:
    schema_version: int
    runtime_profiles: dict[str, RuntimeProfile]
    toolboxes: dict[str, Toolbox]
    platforms: tuple[Platform, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolboxCatalog":
        if data.get("schema_version") != 3:
            raise CatalogError("toolboxes.json schema_version must be 3")

        raw_profiles = data.get("runtime_profiles")
        if not isinstance(raw_profiles, dict):
            raise CatalogError("runtime_profiles must be an object")
        profiles: dict[str, RuntimeProfile] = {}
        for profile_id, raw in raw_profiles.items():
            if not isinstance(raw, dict):
                raise CatalogError(f"runtime profile {profile_id} must be an object")
            args = raw.get("engine_args", [])
            if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
                raise CatalogError(f"runtime profile {profile_id}.engine_args must be strings")
            profiles[profile_id] = RuntimeProfile(profile_id, tuple(args))

        raw_toolboxes = data.get("toolboxes")
        if not isinstance(raw_toolboxes, list):
            raise CatalogError("toolboxes must be an array")
        toolboxes: dict[str, Toolbox] = {}
        container_names: set[str] = set()
        for index, raw in enumerate(raw_toolboxes):
            context = f"toolboxes[{index}]"
            if not isinstance(raw, dict):
                raise CatalogError(f"{context} must be an object")
            toolbox_id = _required_string(raw, "id", context)
            if toolbox_id in toolboxes:
                raise CatalogError(f"duplicate toolbox id: {toolbox_id}")
            backend = _required_string(raw, "backend", context)
            if backend not in BACKEND_IDS:
                raise CatalogError(f"unknown backend id {backend!r} in {context}")
            image = _required_string(raw, "image", context)
            if "/" not in image or (":" not in image and "@" not in image):
                raise CatalogError(f"{context}.image must be a complete tagged OCI reference")
            profile_id = _required_string(raw, "runtime_profile", context)
            if profile_id not in profiles:
                raise CatalogError(f"unknown runtime profile {profile_id!r} in {context}")
            features = raw.get("features", {})
            if not isinstance(features, dict):
                raise CatalogError(f"{context}.features must be an object")
            unknown_features = set(features).difference(FEATURE_IDS)
            missing_features = FEATURE_IDS.difference(features)
            if unknown_features or missing_features:
                raise CatalogError(
                    f"{context}.features must declare exactly: {', '.join(sorted(FEATURE_IDS))}"
                )
            for feature, state in features.items():
                if state not in FEATURE_STATES:
                    raise CatalogError(f"invalid feature state {state!r} for {toolbox_id}.{feature}")
            toolbox_compatible = raw.get("toolbox_compatible", True)
            if not isinstance(toolbox_compatible, bool):
                raise CatalogError(f"{context}.toolbox_compatible must be boolean")
            if not toolbox_compatible and (
                features["interactive"] != "unavailable" or features["server"] == "unavailable"
            ):
                raise CatalogError(f"{context}: server-only images require server support and no interactive support")
            container_name = _required_string(raw, "container_name", context)
            if container_name in container_names:
                raise CatalogError(f"duplicate toolbox container_name: {container_name}")
            container_names.add(container_name)
            channel = _required_string(raw, "channel", context)
            maturity = _required_string(raw, "maturity", context)
            if channel not in CHANNELS:
                raise CatalogError(f"invalid channel {channel!r} in {context}")
            if maturity not in MATURITY_STATES:
                raise CatalogError(f"invalid maturity {maturity!r} in {context}")
            backend_config = raw.get("backend_config", {})
            if not isinstance(backend_config, dict):
                raise CatalogError(f"{context}.backend_config must be an object")
            if "accelerator" in backend_config and (backend != "vllm" or backend_config["accelerator"] not in ("cuda", "xpu")):
                raise CatalogError(f"{context}.backend_config.accelerator must select cuda or xpu for vLLM")
            local_image = backend_config.get("local_image", False)
            if not isinstance(local_image, bool) or (local_image and not image.startswith("localhost/")):
                raise CatalogError(f"{context}.backend_config.local_image must be boolean and local images must use a localhost/ reference")
            preparation = backend_config.get("checkpoint_preparation")
            if preparation is not None and (backend != "vllm" or preparation not in {"ggz14-mtp-fp8", "vllm-amd-deepseek-native"}):
                raise CatalogError(f"{context}.checkpoint_preparation is unsupported")
            selector = backend_config.get("engine_selector")
            if selector is not None:
                if backend != "vllm" or not isinstance(selector, dict) or set(selector) != {"id", "label"}:
                    raise CatalogError(f"{context}.engine_selector requires a vLLM id/label mapping")
                _required_string(selector, "id", context)
                _required_string(selector, "label", context)
            gpu_profiles = backend_config.get("gpu_profiles", {})
            if not isinstance(gpu_profiles, dict) or (gpu_profiles and backend != "vllm"):
                raise CatalogError(f"{context}.gpu_profiles requires a vLLM profile mapping")
            for key, profile in gpu_profiles.items():
                if not isinstance(profile, dict) or set(profile) != {"name", "image", "policy_overrides"}:
                    raise CatalogError(f"{context}.gpu_profiles.{key} requires name, image and policy_overrides")
                _required_string(profile, "name", context)
                reference = _required_string(profile, "image", context)
                if "/" not in reference or (":" not in reference and "@" not in reference):
                    raise CatalogError(f"{context}.gpu_profiles.{key}.image must be a complete tagged OCI reference")
                if not isinstance(profile["policy_overrides"], dict):
                    raise CatalogError(f"{context}.gpu_profiles.{key}.policy_overrides must be an object")
            _validate_performance_profiles(backend_config, backend, context)
            if backend == "llama_cpp":
                _validate_llama_toolbox_backend_config(
                    backend_config, f"{context}.backend_config"
                )
            toolboxes[toolbox_id] = Toolbox(
                id=toolbox_id,
                backend=backend,
                name=_required_string(raw, "name", context),
                container_name=container_name,
                group=_required_string(raw, "group", context),
                image=image,
                channel=channel,
                maturity=maturity,
                description=str(raw.get("description", "")),
                runtime_profile=profile_id,
                features=dict(features),
                server_binary=str(raw.get("server_binary", "")),
                supports_load_mode=bool(raw.get("supports_load_mode", False)),
                backend_config=dict(backend_config),
                toolbox_compatible=toolbox_compatible,
            )

        raw_platforms = data.get("platforms")
        if not isinstance(raw_platforms, list):
            raise CatalogError("platforms must be an array")
        platforms: list[Platform] = []
        platform_ids: set[str] = set()
        assigned_toolboxes: dict[str, str] = {}
        for index, raw in enumerate(raw_platforms):
            context = f"platforms[{index}]"
            if not isinstance(raw, dict):
                raise CatalogError(f"{context} must be an object")
            platform_id = _required_string(raw, "id", context)
            if platform_id in platform_ids:
                raise CatalogError(f"duplicate platform id: {platform_id}")
            platform_ids.add(platform_id)
            ids = raw.get("toolbox_ids", [])
            if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
                raise CatalogError(f"{context}.toolbox_ids must be strings")
            missing = [toolbox_id for toolbox_id in ids if toolbox_id not in toolboxes]
            if missing:
                raise CatalogError(f"{context} references missing toolboxes: {', '.join(missing)}")
            for toolbox_id in ids:
                previous = assigned_toolboxes.get(toolbox_id)
                if previous:
                    raise CatalogError(
                        f"toolbox {toolbox_id!r} is assigned to both {previous!r} and {platform_id!r}"
                    )
                assigned_toolboxes[toolbox_id] = platform_id
            defaults = raw.get("defaults", {})
            if not isinstance(defaults, dict):
                raise CatalogError(f"{context}.defaults must be an object")
            for backend, toolbox_id in defaults.items():
                if backend not in BACKEND_IDS:
                    raise CatalogError(f"unknown default backend {backend!r} in {context}")
                if toolbox_id not in ids:
                    raise CatalogError(f"default toolbox {toolbox_id!r} is not assigned to {platform_id}")
                if toolboxes[toolbox_id].backend != backend:
                    raise CatalogError(f"default toolbox {toolbox_id!r} does not use backend {backend}")
            platforms.append(Platform(
                id=platform_id,
                name=_required_string(raw, "name", context),
                description=str(raw.get("description", "")),
                toolbox_ids=tuple(ids),
                defaults=dict(defaults),
            ))

        unassigned = set(toolboxes).difference(assigned_toolboxes)
        if unassigned:
            raise CatalogError(f"toolboxes are not assigned to a platform: {', '.join(sorted(unassigned))}")

        return cls(int(data["schema_version"]), profiles, toolboxes, tuple(platforms))

    def platform(self, platform_id: str) -> Platform:
        for platform in self.platforms:
            if platform.id == platform_id:
                return platform
        raise KeyError(platform_id)

    def resolve_toolbox_id(self, toolbox_id: str) -> str:
        """Resolve retired preset IDs only for saved preferences, never catalogue rows."""
        if toolbox_id in self.toolboxes:
            return toolbox_id
        for toolbox in self.toolboxes.values():
            if toolbox_id in (toolbox.backend_config or {}).get("legacy_toolbox_ids", []):
                return toolbox.id
        return toolbox_id

    def platform_toolboxes(self, platform_id: str) -> tuple[Toolbox, ...]:
        platform = self.platform(platform_id)
        return tuple(self.toolboxes[toolbox_id] for toolbox_id in platform.toolbox_ids)

    def platform_backend_ids(self, platform_id: str) -> tuple[str, ...]:
        """Return backend IDs backed by at least one toolbox on the platform."""
        return tuple(
            dict.fromkeys(
                toolbox.backend for toolbox in self.platform_toolboxes(platform_id)
            )
        )


@dataclass(frozen=True)
class ModelBackendCatalog:
    id: str
    kind: str
    storage: dict[str, Any]
    config: dict[str, Any]
    entries_key: str
    entries: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ModelCatalog:
    schema_version: int
    backends: dict[str, ModelBackendCatalog]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelCatalog":
        if data.get("schema_version") != 2:
            raise CatalogError("models.json schema_version must be 2")
        raw_backends = data.get("backends")
        if not isinstance(raw_backends, dict):
            raise CatalogError("models.json backends must be an object")

        backends: dict[str, ModelBackendCatalog] = {}
        for backend_id, raw in raw_backends.items():
            context = f"backends.{backend_id}"
            if backend_id not in BACKEND_IDS:
                raise CatalogError(f"unknown model backend {backend_id!r}")
            if not isinstance(raw, dict):
                raise CatalogError(f"{context} must be an object")
            kind = _required_string(raw, "kind", context)
            if kind != MODEL_KINDS[backend_id]:
                raise CatalogError(
                    f"{context}.kind must be {MODEL_KINDS[backend_id]!r}, got {kind!r}"
                )
            storage = raw.get("storage", {})
            if not isinstance(storage, dict):
                raise CatalogError(f"{context}.storage must be an object")
            _required_string(storage, "config_key", f"{context}.storage")
            _required_string(storage, "default", f"{context}.storage")
            config = raw.get("config", {})
            if not isinstance(config, dict):
                raise CatalogError(f"{context}.config must be an object")
            entries_key = "bundles" if backend_id == "comfyui" else "models"
            entries = raw.get(entries_key, [])
            if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
                raise CatalogError(f"{context}.{entries_key} must contain objects")
            seen: set[str] = set()
            for index, entry in enumerate(entries):
                entry_id = _required_string(entry, "id", f"{context}.{entries_key}[{index}]")
                if entry_id in seen:
                    raise CatalogError(f"duplicate {backend_id} model/bundle id: {entry_id}")
                seen.add(entry_id)
                _validate_model_entry(backend_id, entry, f"{context}.{entries_key}[{index}]")
            if backend_id == "llama_cpp":
                _validate_calibrated_ubatches(config, seen, f"{context}.config")
            backends[backend_id] = ModelBackendCatalog(
                backend_id, kind, dict(storage), dict(config), entries_key, tuple(entries)
            )
        missing = BACKEND_IDS.difference(backends)
        if missing:
            raise CatalogError(f"models.json is missing backends: {', '.join(sorted(missing))}")
        return cls(int(data["schema_version"]), backends)
