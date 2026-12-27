import os
from fnmatch import fnmatchcase
from pathlib import Path
from .model_manager import resolve_model_path, resolve_model_shards
from ai_toolbox_cockpit.runtime.engines import adapt_nvidia_runtime_args
from ai_toolbox_cockpit.runtime.rdma import container_rdma_args
from ai_toolbox_cockpit.runtime.toolboxes import (
    extend_missing_option_pairs,
    upgrade_groups_for_podman,
)

import shlex

def get_server_rdma_args(
    engine: str,
    platform_id: str,
    rdma_path: str = "/dev/infiniband",
) -> list[str]:
    """Return native container-engine RDMA flags for supported Strix Halo images."""
    if platform_id != "strix-halo":
        return []
    return container_rdma_args(engine, rdma_path)

def build_server_cmd(engine: str, image: str, model_path: str, context_size: int, use_fa: bool, use_no_mmap: bool, custom_args: str, host: str = "localhost", port: str = "8080", ngl: int | None = None, hip_devices: str = "", platform_id: str = "", engine_args: list[str] = None, kv_cache_type: str = "", supports_load_mode: bool = False, api_key: str = "", vision_projector_path: str = "", draft_model_path: str = "", mtp_draft_model_path: str = "", batch_size: int | None = None, ubatch_size: int | None = None, parallel_sequences: int | None = None, load_mode: str = "", runtime_profile: str = "", engram_model_path: str = "", environment: dict[str, str] | None = None, speech_pair: bool = False) -> list[str]:
    from .model_manager import get_models_dir
    from .config import get_model_config
    config = get_model_config(model_path) or {}
    embedding = config.get("server_mode") == "embedding"
    audio = config.get("audio_projector")
    if audio:
        if not vision_projector_path or Path(vision_projector_path).name != audio:
            raise ValueError(f"Select the required audio projector: {audio}")
        if draft_model_path or mtp_draft_model_path:
            raise ValueError("Speech models do not support speculative decoding.")
        managed = {"-mm", "--mmproj", "--no-mmproj", "-a", "--alias", "--embedding", "--embeddings", "--jinja"}
        if any(arg.split("=", 1)[0] in managed for arg in shlex.split(custom_args)):
            raise ValueError("Remove projector, alias, embedding and chat template overrides from Extra args.")
    if embedding:
        if type(context_size) is not int or context_size < 1:
            raise ValueError("Context must be a positive integer.")
        if batch_size is None or ubatch_size is None or not context_size <= ubatch_size <= batch_size:
            raise ValueError("Embedding mode needs context ≤ ubatch size ≤ batch size so each input fits in one batch.")
        if draft_model_path or mtp_draft_model_path:
            raise ValueError("Embedding mode does not support speculative decoding.")
        extra = shlex.split(custom_args)
        if any(arg.split("=", 1)[0] in {"--embedding", "--embeddings", "--pooling", "--jinja", "--spec-type"} for arg in extra):
            raise ValueError("Embedding mode manages embedding/pooling flags; remove chat or speculative flags from Extra args.")
    models_dir = str(get_models_dir())
    engram = config.get("engram") or {}
    if engram.get("required") and not engram_model_path:
        raise ValueError("Select a downloaded Engram table for this model.")
    engram_file = Path(engram_model_path).expanduser() if engram_model_path else None
    if engram_file is not None:
        if not engram_file.is_file():
            raise ValueError("The selected Engram table is no longer available.")
        patterns = engram.get("patterns", [])
        if patterns and not any(fnmatchcase(engram_file.name, pattern) for pattern in patterns):
            raise ValueError("Select the matching Engram table for this model.")
        expected_size = engram.get("size_bytes")
        if expected_size and engram_file.stat().st_size != expected_size:
            raise ValueError("Download the matching Engram table from Models; the selected file has the wrong size.")
    replaceable = tuple(engram.get("replaceable_last_shards", ())) if engram_file else ()
    shards = resolve_model_shards(model_path, replaceable)
    actual_file = str(shards[0])
    models_root = Path(models_dir).resolve()
    additional_mounts: list[str] = []
    if any(shard.is_symlink() or not shard.resolve().is_relative_to(models_root) for shard in shards):
        # Preserve the numbered sibling names while exposing only the selected
        # files. External symlinks do not require mounting their parent folders.
        for shard in shards:
            inside = f"/run/cockpit/model-shards/{shard.name}"
            additional_mounts.extend(["-v", f"{shard.resolve()}:{inside}:ro"])
        inner_model_path = f"/run/cockpit/model-shards/{shards[0].name}"
    else:
        inner_model_path = f"/models/{shards[0].resolve().relative_to(models_root).as_posix()}"
    inner_engram_path = ""
    if engram_file is not None:
        inner_engram_path = f"/run/cockpit/engram/{engram_file.name}"
        additional_mounts.extend(["-v", f"{engram_file.resolve()}:{inner_engram_path}:ro"])
    
    if engine_args is None:
        # fallback based on image/platform_id
        if "intel" in image.lower() or "intel" in platform_id.lower():
            engine_args = [
                "--device", "/dev/dri",
                "--group-add", "video",
                "--group-add", "render",
                "--security-opt", "seccomp=unconfined"
            ]
        else:
            engine_args = [
                "--device", "/dev/dri",
                "--device", "/dev/kfd",
                "--group-add", "video",
                "--group-add", "render",
                "--security-opt", "seccomp=unconfined"
            ]
    else:
        # Copy to avoid modifying the original list in-place
        clean_args = []
        skip_next = False
        for i in range(len(engine_args)):
            if skip_next:
                skip_next = False
                continue
            if engine_args[i] == "--group-add" and i + 1 < len(engine_args) and engine_args[i+1] == "sudo":
                skip_next = True
                continue
            if engine_args[i] == "--group-add=sudo":
                continue
            clean_args.append(engine_args[i])
        engine_args = clean_args

    engine_args = adapt_nvidia_runtime_args(engine, engine_args)
    rdma_args = get_server_rdma_args(engine, platform_id)
    engine_args = extend_missing_option_pairs(engine_args, rdma_args)
    engine_args = upgrade_groups_for_podman(engine, engine_args)

    cmd = [
        engine, "run", "--rm", "-it", "--name",
        f"llama-{config['server_mode']}-cockpit-server" if audio else "llama-cockpit-server"
    ]
    cmd.extend(engine_args)

    if environment:
        import re
        if not isinstance(environment, dict) or any(
            not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
            or not isinstance(value, str) or "\x00" in value
            for key, value in environment.items()
        ):
            raise ValueError("Server environment must contain valid variable names and string values.")
        for key, value in sorted(environment.items()):
            cmd.extend(["-e", f"{key}={value}"])
    
    if audio and speech_pair and runtime_profile == "intel-level-zero" and not hip_devices:
        cmd.extend(["-e", "ONEAPI_DEVICE_SELECTOR=level_zero:0,1"])
    if hip_devices:
        if runtime_profile.startswith("vulkan") or "vulkan" in image.lower():
            cmd.extend(["-e", f"GGML_VK_VISIBLE_DEVICES={hip_devices}"])
        elif "intel" in image.lower() or "intel" in platform_id.lower():
            cmd.extend(["-e", f"ZE_AFFINITY_MASK={hip_devices}"])
        else:
            cmd.extend(["-e", f"HIP_VISIBLE_DEVICES={hip_devices}"])
            
    if "rocmfp4" in image.lower():
        cmd.extend([
            "-e", "HSA_OVERRIDE_GFX_VERSION=11.5.1",
            "-e", "GGML_HIP_ENABLE_UNIFIED_MEMORY=1"
        ])
        
    # Podman requires these flags to read host volumes without permission issues (SELinux / UID mapping)
    if engine == "podman":
        cmd.extend([
            "--security-opt", "label=disable",
            "--userns=keep-id"
        ])
        
    port_mapping = f"{port}:{port}"
    if host and host != "0.0.0.0":
        bind_ip = "127.0.0.1" if host == "localhost" else host
        port_mapping = f"{bind_ip}:{port}:{port}"

    cmd.extend([
        "-e", "XDG_CACHE_HOME=/tmp",
        "-v", f"{models_dir}:/models:ro",
        "-p", port_mapping,
        *additional_mounts,
        image
    ])
    
    if audio and runtime_profile == "intel-level-zero":
        # Set up oneAPI as in the Intel speech launcher. Keep user arguments out of shell code.
        cmd.extend(["bash", "-c", 'source /opt/intel/oneapi/setvars.sh >/dev/null; exec "$@"', "bash"])

    cmd.extend([
        "llama-server",
        "-m", inner_model_path,
    ])
    if audio:
        cmd.extend(["-a", config["alias"]])
    if inner_engram_path:
        cmd.extend(["--ple", inner_engram_path])

    if draft_model_path:
        draft_file = Path(resolve_model_path(draft_model_path)).resolve()
        expected_size = (config.get("dspark") or {}).get("size_bytes")
        if expected_size and draft_file.stat().st_size != expected_size:
            raise ValueError("Download the matching DSpark drafter from Models; the selected file has the wrong size.")
        models_root = Path(models_dir).resolve()
        try:
            draft_rel_path = draft_file.relative_to(models_root)
        except ValueError as error:
            raise ValueError("Draft model must be inside the models directory") from error
        cmd.extend(["-md", f"/models/{draft_rel_path}"])

    if mtp_draft_model_path:
        mtp_draft_file = Path(resolve_model_path(mtp_draft_model_path)).resolve()
        models_root = Path(models_dir).resolve()
        try:
            mtp_draft_rel_path = mtp_draft_file.relative_to(models_root)
        except ValueError as error:
            raise ValueError("MTP draft model must be inside the models directory") from error
        cmd.extend(["--model-draft", f"/models/{mtp_draft_rel_path}"])

    cmd.extend(["-c", str(context_size)])
    if ngl is not None:
        cmd.extend(["-ngl", str(ngl)])
    cmd.extend([
        "--host", "0.0.0.0",
        "--port", str(port),
    ])

    if vision_projector_path:
        projector_file = Path(resolve_model_path(vision_projector_path)).resolve()
        if not projector_file.is_file():
            raise ValueError("Projector must be an existing regular file.")
        projector_config = config.get("vision_projector") or {}
        patterns = projector_config.get("patterns", ())
        if patterns and not any(fnmatchcase(name, pattern) for name in (Path(vision_projector_path).name, projector_file.name) for pattern in patterns):
            raise ValueError("Select the matching vision projector for this model.")
        expected_size = projector_config.get("size_bytes")
        if expected_size and projector_file.stat().st_size != expected_size:
            raise ValueError("Download the matching vision projector; the selected file has the wrong size.")
        models_root = Path(models_dir).resolve()
        try:
            projector_rel_path = projector_file.relative_to(models_root)
        except ValueError:
            inner_projector = f"/run/cockpit/projector/{projector_file.name}"
            image_index = cmd.index(image)
            cmd[image_index:image_index] = ["-v", f"{projector_file}:{inner_projector}:ro"]
        else:
            inner_projector = f"/models/{projector_rel_path}"
        cmd.extend(["--mmproj", inner_projector])
    
    if supports_load_mode:
        selected_load_mode = load_mode or ("none" if use_no_mmap else "mmap")
        if selected_load_mode not in {"none", "mmap", "dio"}:
            raise ValueError(f"Unsupported llama.cpp load mode: {selected_load_mode}")
        cmd.extend(["--load-mode", selected_load_mode])
    elif use_no_mmap:
        cmd.append("--no-mmap")
        
    if use_fa:
        cmd.extend(["-fa", "1"])
    
    if kv_cache_type:
        cmd.extend(["--cache-type-k", kv_cache_type, "--cache-type-v", kv_cache_type])

    if batch_size is not None:
        cmd.extend(["-b", str(batch_size)])
    if ubatch_size is not None:
        cmd.extend(["-ub", str(ubatch_size)])
    if parallel_sequences is not None:
        cmd.extend(["-np", str(parallel_sequences)])

    if api_key:
        cmd.extend(["--api-key", api_key])

    if embedding:
        cmd.extend(["--embedding", "--pooling", config["pooling"]])
    cmd.extend(shlex.split(custom_args) if custom_args else [])
    
    return cmd
