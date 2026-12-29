"""DS4 curated model policy."""

from pathlib import Path

from ai_toolbox_cockpit.catalog import load_model_catalog

# Tensor-parallel workers for these families are served by a different CLI than the
# toolbox default. DeepSeek V4.1 Flash workers run `ds4`; every other role and
# family keeps the binary declared by the toolbox profile.
DEEPSEEK_V41_FAMILIES = frozenset({
    "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017", "deepseek-v4.1-flash-1214",
})
TENSOR_PARALLEL_WORKER_BINARIES: dict[str, str] = {family: "ds4" for family in DEEPSEEK_V41_FAMILIES}
DEFAULT_SERVER_BINARY = "ds4-server"
TQ2_PRIORITY = 2


def load_models() -> dict:
    backend = load_model_catalog().backends["ds4"]
    return {
        "repo": backend.config.get("default_repo", "antirez/deepseek-v4-gguf"),
        "families": dict(backend.config.get("families", {})),
        "default_server_defaults": dict(backend.config.get("default_server_defaults", {})),
        "models": [dict(entry) for entry in backend.entries],
    }


def recommendation_priority(entry: dict, platform_id: str) -> int:
    """Prefer the tested TQ2 files on Strix Halo only."""
    if not entry.get("recommended"):
        return 0
    if "-TQ2-" in entry["filename"]:
        return TQ2_PRIORITY if platform_id == "strix-halo" else 0
    return 1


def get_model_artifact(model_path: str) -> dict:
    """Return the exact DS4 catalogue record for a local artifact, if known."""
    filename = Path(model_path).name
    for model in load_models().get("models", []):
        if model.get("filename") == filename:
            return model
    return {}


def validate_vision_pair(model_path: str, vision_path: str) -> None:
    """Refuse unverified or mismatched checkpoint/encoder catalogue pairs."""
    if not vision_path:
        return
    model = get_model_artifact(model_path)
    encoder = get_model_artifact(vision_path)
    family = model.get("family")
    if (
        family
        and model.get("artifact_role", "main") == "main"
        and encoder.get("artifact_role") == "vision_encoder"
        and encoder.get("family") == family
    ):
        return
    matches = [
        entry["filename"] for entry in load_models()["models"]
        if family and entry.get("family") == family
        and entry.get("artifact_role") == "vision_encoder"
    ]
    guidance = (
        "Choose the matching vision encoder: " + ", ".join(matches) + "."
        if matches else "Choose a catalogued model and its matching vision encoder."
    )
    raise ValueError(
        f"Vision encoder mismatch: {Path(vision_path).name} cannot be used with "
        f"{Path(model_path).name}. {guidance}"
    )


def get_model_family(model_path: str) -> str:
    """Return the curated family for a local artifact, or an empty string."""
    return str(get_model_artifact(model_path).get("family", ""))


def is_tensor_parallel_cli_worker(model_path: str, role: str, tensor_parallel: bool) -> bool:
    """True when the role runs the plain ds4 CLI instead of the ds4-server daemon.

    The ds4 CLI has no HTTP listener, so it takes no --host/--port options.
    """
    return (
        bool(tensor_parallel)
        and str(role).lower() == "worker"
        and get_model_family(model_path) in TENSOR_PARALLEL_WORKER_BINARIES
    )


def resolve_server_binary(
    model_path: str,
    role: str,
    tensor_parallel: bool,
    default_binary: str = DEFAULT_SERVER_BINARY,
) -> str:
    """Return the server binary for a role, honouring family-specific TP workers."""
    if is_tensor_parallel_cli_worker(model_path, role, tensor_parallel):
        return TENSOR_PARALLEL_WORKER_BINARIES[get_model_family(model_path)]
    return default_binary


def get_artifact_role(model_path: str) -> str:
    """Classify main and auxiliary DS4 GGUFs without mixing their semantics."""
    model = get_model_artifact(model_path)
    if model:
        return str(model.get("artifact_role", "main"))

    filename = Path(model_path).name.lower()
    if "dspark-support" in filename:
        return "dspark_support"
    if "vision-encoder" in filename:
        return "vision_encoder"
    if "mtp" in filename:
        return "mtp"
    return "main"


def get_model_server_defaults(model_path: str) -> dict:
    filename = Path(model_path).name
    data = load_models()
    families = data.get("families", {})
    result = dict(data.get("default_server_defaults", {}))
    model = get_model_artifact(filename)
    if model:
        family = model.get("family")
        if family in families:
            result.update(families[family])
        result.update(model.get("server_defaults", {}))
        return result
    if "DEEPSEEK-V4.1-FLASH" in filename.upper():
        result.update(families.get("deepseek-v4.1-flash", {}))
    elif "GLM-5.3-FLASH" in filename.upper():
        result.update(families.get("glm-5.3-flash", {
            "standalone_ctx": 262144,
        }))
    elif "GLM" in filename.upper():
        # Unknown GLM artifacts must not inherit removed model-family policy.
        return result
    else:
        result.update(families.get("deepseek-v4", {
            "coordinator_layers": "0:21",
            "worker_layers": "22:output",
        }))
    return result
