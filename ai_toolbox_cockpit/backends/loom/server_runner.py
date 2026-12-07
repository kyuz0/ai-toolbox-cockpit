"""Pure container command builder for the official Loom server."""
import ipaddress
from pathlib import Path

from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from .model_manager import get_bundle, incomplete_files

CONTAINER_NAME = "loom-cockpit-server"


def effective_image(image, model):
    pin = model.get("image_pin", {})
    return pin["image"] if pin.get("toolbox_image") == image else image


def build_server_cmd(*, engine, image, engine_args, platform_id, model_id,
                     models_dir, host="127.0.0.1", port=8000, context_size=None,
                     speculation=None, draft_tokens=None, pool_backing=None, active_completion=None, memory_bytes=None):
    if platform_id != "strix-halo":
        raise ValueError("Loom supports Strix Halo (gfx1151) on this toolbox.")
    if engine not in {"podman", "docker"}:
        raise ValueError("Select Podman or Docker.")
    host = "127.0.0.1" if host.strip() == "localhost" else host.strip()
    try: ipaddress.ip_address(host)
    except ValueError as error: raise ValueError("Host must be an IP address or localhost.") from error
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    model = get_bundle(model_id)
    image = effective_image(image, model)
    context = model["context_size"] if context_size is None else context_size
    if type(context) is not int or context < 1:
        raise ValueError("Context must be a positive integer.")
    method = model.get("speculation", "dspark")
    speculation = method if speculation is None else speculation
    if speculation not in {"disabled", method}:
        raise ValueError("Select Disabled or " + method.upper() + " speculative decoding.")
    if draft_tokens is not None and (type(draft_tokens) is not int or draft_tokens < 1):
        raise ValueError("Draft tokens must be a positive integer or blank for Auto.")
    pool_backing = model.get("pool_backing", "elastic") if pool_backing is None else pool_backing
    if pool_backing not in {"elastic", "fixed"}:
        raise ValueError("Select Elastic or Fixed memory backing.")
    directory = Path(models_dir).expanduser().resolve()
    if ":" in str(directory): raise ValueError("Models directory cannot contain ':' in a volume mount.")
    missing = incomplete_files(model, directory)
    if missing:
        raise ValueError("Download / Repair the Loom package in Models first. Missing/incomplete: "
                         + ", ".join(x["path"] for x in missing))
    address = "[" + host + "]" if ":" in host else host
    command = [engine, "run", "--rm", "-it", "--name", CONTAINER_NAME,
               *upgrade_groups_for_podman(engine, engine_args),
               "--security-opt", "label=disable"]
    if engine == "podman": command += ["--userns=keep-id"]
    # Retain absolute checkpoint symlinks already used by local model packages.
    command += ["-v", f"{directory}:{directory}:ro"]
    command += ["-p", f"{address}:{port}:{port}", "-v", f"{directory}:/models:ro", image,
                "loom-server", "--package", "/models/" + model["directory"] + "/" + model["package"],
                "--model-name", model.get("model_name", "Inkling-2-Mini"), "--context", str(context), "--port", str(port),
                "--speculation", speculation, "--pool-backing", pool_backing]
    if model.get("preset"):
        command += ["--preset", model["preset"], "--rows", str(model.get("rows", 1))]
    if speculation != "disabled":
        draft = model.get("draft_tokens") if draft_tokens is None else draft_tokens
        if draft is not None:
            command += ["--draft-tokens", str(draft)]
    active = model.get("active_completion", False) if active_completion is None else active_completion
    if type(active) is not bool:
        raise ValueError("Active completion must be a boolean.")
    if active:
        command += ["--active-completion"]
    budget = model.get("memory_bytes") if memory_bytes is None else memory_bytes
    if budget is not None:
        if type(budget) is not int or budget < 1:
            raise ValueError("Memory bytes must be a positive integer.")
        command += ["--memory-bytes", str(budget)]
    return command
