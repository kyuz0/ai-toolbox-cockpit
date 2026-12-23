"""Build the dual B70 command with a mandatory model-specific drafter."""
from pathlib import PurePosixPath

from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman

CONTAINER_NAME = "bline-cockpit-server"


def build_server_cmd(*, engine, image, engine_args, platform_id, model, directory, port, context):
    if platform_id != "intel-b70" or engine not in {"podman", "docker"}:
        raise ValueError("Select Podman or Docker on Intel B70")
    if not image or image.startswith("-"):
        raise ValueError("Select a B-Line toolbox")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid API port")
    if type(context) is not int or context < 1:
        raise ValueError("Context must be a positive integer")
    if any(model.incomplete(directory)):
        raise ValueError("Download the model and drafter in Models first")
    args = [engine, "run", "--rm", "-it", "--name", CONTAINER_NAME]
    args.extend(upgrade_groups_for_podman(engine, list(engine_args)))
    if engine == "podman":
        args.extend(["--security-opt", "label=disable"])
    args.extend(["-p", f"127.0.0.1:{port}:8000"])
    for bundle in model.bundles:
        path = (directory / bundle.folder).resolve()
        if ":" in str(path):
            raise ValueError("Choose a path without a colon")
        args.extend(["-v", f"{path}:/models/{bundle.folder}:ro"])
    weights = f"/models/{model.model.folder}"
    draft = str(PurePosixPath("/models") / model.draft.folder / model.draft_subdir)
    if model.id == "bline-nano":
        return args + [
            "-e", "ONEAPI_DEVICE_SELECTOR=level_zero:0,1", image, "bline-server",
            "--served-model-name", model.served_name,
            "--vision", "1", "--vision-model", f"/models/{model.vision.folder}",
            "--model", weights, "--tp", "2", "--kv", model.kv, "--context", str(context),
            "--slots", "1", "--drafter", "1", "--drafter-model", draft,
            "--lookup", "0", "--graphs", "1", "--warmup", "1",
            "--temperature", "1", "--top-p", "1", "--top-k", "0", "--min-p", "0.005",
            "--host", "0.0.0.0", "--port", "8000", "--allow-insecure-bind",
        ]
    return args + [
        "-e", f"XEN_SERVED_NAME={model.served_name}",
        "-e", f"MODEL={weights}", "-e", f"DRAFTER={draft}", "-e", "HOST=0.0.0.0",
        "-e", "PORT=8000", "-e", f"XEN_CONTEXT={context}", "-e", f"XEN_KV={model.kv}",
        "-e", "XEN_DRAFTER=1", "-e", "XEN_ALLOW_INSECURE_BIND=1", image, "scripts/b70/serve-2card.sh",
    ]
