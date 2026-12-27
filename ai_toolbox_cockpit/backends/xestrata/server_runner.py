"""Build the XeStrata loopback image server command."""
from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from .model_manager import FOLDER

CONTAINER_NAME = "xestrata-images"


def build_server_cmd(*, engine, image, engine_args, platform_id, model, directory, port, gpu):
    if platform_id != "intel-b70" or engine not in {"podman", "docker"}:
        raise ValueError("Select Podman or Docker on Intel B70")
    if not image or image.startswith("-"):
        raise ValueError("Select a XeStrata toolbox")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid API port")
    if type(gpu) is not int or gpu < 0:
        raise ValueError("GPU index must be a non-negative integer")
    if any(model.incomplete(directory)):
        raise ValueError("Download the image bundle in Models first")
    path = (directory / FOLDER).resolve()
    if ":" in str(path):
        raise ValueError("Choose a path without a colon")
    args = [engine, "run", "--rm", "-it", "--name", CONTAINER_NAME, "--init",
            "--network", "host", "--shm-size", "1g"]
    args.extend(upgrade_groups_for_podman(engine, list(engine_args)))
    if engine == "podman":
        args += ["--userns=keep-id", "--security-opt", "label=disable"]
    return args + [
        "-e", "HOME=/tmp", "-e", f"ONEAPI_DEVICE_SELECTOR=level_zero:{gpu}",
        "-v", f"{path}:/models/{FOLDER}:ro", image, "xestrata-images",
        "--models", "/models", "--port", str(port),
    ]
