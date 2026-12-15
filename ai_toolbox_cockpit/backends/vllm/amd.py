"""Typed two-node vLLM-AMD launch configuration and pure command construction."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from importlib import resources
import ipaddress
import json
from pathlib import Path
import re

from .amd_profiles import runtime_profile, profile_defaults

CONTAINER_PREFIX = "ai-toolbox-cockpit-vllm-amd"
DEFAULT_SPECULATION = "dspark"


def _path(path: Path) -> Path:
    result = path.expanduser().resolve()
    if any(c in str(result) for c in (":", "\n", "\r", "\0")):
        raise ValueError("Model and cache paths cannot contain colons or control characters.")
    return result


def usb4_devices(layout: Path) -> tuple[str, ...]:
    """Require two complete links, preserving their declared stream order."""
    try:
        rows = json.loads(layout.read_text())
        links: dict[str, dict[str, str]] = {}
        for key, row in rows.items():
            if "/" not in key or not row.get("openable"):
                continue
            link, stream = key.rsplit("/", 1)
            if stream in {"data0", "data1"}:
                stream = stream[-1]
            device = row["device"]
            if stream not in {"0", "1"} or not re.fullmatch(r"/dev/tbstream[0-9]+", device):
                raise ValueError("USB4 layout contains an invalid stream.")
            slots = links.setdefault(link, {})
            if stream in slots:
                raise ValueError("USB4 layout repeats a stream on the same link.")
            slots[stream] = device
        if len(links) != 2 or any(set(streams) != {"0", "1"} for streams in links.values()):
            raise ValueError("Choose a USB4 layout with two links and two available streams per link.")
        devices = tuple(links[link][stream] for link in sorted(links) for stream in ("0", "1"))
        if len(set(devices)) != 4:
            raise ValueError("USB4 streams must identify four distinct devices.")
        return devices
    except (OSError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError("Select a valid two-link USB4 layout file.") from error


@dataclass(frozen=True)
class AmdNodeOptions:
    role: str
    coordinator: str
    local_address: str
    control_interface: str
    context: int | None = None
    concurrent_requests: int | None = None
    kv_cache_gib: int | float | None = None
    speculation: str | None = None
    draft_tokens: int | None = None
    master_port: int = 29500
    api_host: str = "127.0.0.1"
    api_port: int = 8080
    profile_id: str = "ds41"
    prompt_token_details: bool = False
    image_limit: int | None = None

    def __post_init__(self) -> None:
        if type(self.prompt_token_details) is not bool:
            raise ValueError("Per-request cache usage must be enabled or disabled.")
        profile=runtime_profile(self.profile_id)
        for key,value in profile_defaults(self.profile_id).items():
            if getattr(self,key) is None:object.__setattr__(self,key,value)
        if profile.get("image_input"):
            if type(self.image_limit) is not int or self.image_limit < 0:
                raise ValueError("Images per request must be a nonnegative integer; use 0 for text-only.")
        elif self.image_limit is not None:
            raise ValueError("This model profile has no image input control.")
        if self.role not in {"head", "worker"}:
            raise ValueError("Choose the API node or worker node.")
        for label, value in (("API node LAN address", self.coordinator), ("This computer’s LAN IP", self.local_address)):
            try:
                address = ipaddress.IPv4Address(value)
            except ipaddress.AddressValueError as error:
                raise ValueError(f"{label} must be an existing LAN IPv4 address.") from error
            if address.is_loopback or address.is_unspecified or address.is_multicast:
                raise ValueError(f"{label} must be a usable LAN IPv4 address.")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", self.control_interface):
            raise ValueError("Enter the existing control interface name.")
        if self.role == "worker" and self.local_address == self.coordinator:
            raise ValueError("Worker and coordinator must use different host addresses.")
        for label, value in (("Context", self.context), ("Concurrent requests", self.concurrent_requests)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer.")
        self.kv_cache_bytes
        if self.speculation not in {"baseline", profile["speculation"]["method"]}:
            raise ValueError("Choose Disabled or the model’s supported speculative method.")
        if self.speculation != "baseline" and (type(self.draft_tokens) is not int or self.draft_tokens < 1):
            raise ValueError("Draft tokens must be a positive integer.")
        ports = (self.master_port, self.api_port) if self.role == "head" else (self.master_port,)
        for value in ports:
            if type(value) is not int or not 1 <= value <= 65535:
                raise ValueError("Ports must be between 1 and 65535.")
        if self.role == "head":
            if self.master_port == self.api_port:
                raise ValueError("Use different API and coordinator ports.")
            ipaddress.ip_address(self.api_host)

    @property
    def kv_cache_bytes(self) -> int:
        try:
            count = Decimal(str(self.kv_cache_gib)) * 1024**3
            if not count.is_finite() or count <= 0 or count != count.to_integral_value():
                raise ValueError("KV cache must be positive and resolve to whole bytes.")
            return int(count)
        except InvalidOperation as error:
            raise ValueError("Enter a valid KV cache size in GiB.") from error

    @property
    def rank(self) -> int:
        return 0 if self.role == "head" else 1


def ds41_profile() -> dict:
    return json.loads(resources.files("ai_toolbox_cockpit").joinpath("assets/vllm-amd-ds41.json").read_text())


def build_amd_server_cmd(*, engine: str, image: str, model_directory: Path, cache_directory: Path,
                         layout: Path, options: AmdNodeOptions,
                         engram_source: Path | None = None, draft_directory: Path | None = None) -> list[str]:
    if engine != "podman":
        raise ValueError("This vLLM-AMD profile uses Podman.")
    if "/" not in image or not (":" in image or "@" in image) or any(c.isspace() for c in image):
        raise ValueError("Choose a complete vLLM-AMD image reference.")
    devices = usb4_devices(layout)
    model = _path(model_directory)
    cache = _path(cache_directory)
    if cache == model or cache in model.parents or model in cache.parents:
        raise ValueError("Keep model and runtime cache directories separate.")
    profile = runtime_profile(options.profile_id)
    mount = profile["model_mount"]
    args = list(profile["args"])
    if "--speculative-config" in args:
        position=args.index("--speculative-config")
        del args[position:position+2]
    for key, value in (("--max-model-len", options.context),
                       ("--max-num-seqs", options.concurrent_requests),
                       ("--kv-cache-memory-bytes", options.kv_cache_bytes)):
        args[args.index(key) + 1] = str(value)
    if "--speculative-config" in args:
        raise ValueError("The stored model profile contains an unexpected speculative configuration.")
    if profile.get("image_input"):
        limits=json.loads(args[args.index("--limit-mm-per-prompt")+1]);limits["image"]=options.image_limit
        args[args.index("--limit-mm-per-prompt")+1]=json.dumps(limits,separators=(",",":"))
    env = {
        **profile["env"],
        "HOME": "/workspace",
        "VLLM_CACHE_ROOT": "/workspace/.cache/vllm",
        "TRITON_CACHE_DIR": "/workspace/.cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/workspace/.cache/torchinductor",
        "HF_HOME": "/workspace/.cache/huggingface",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_STRIX_USB4": "1",
        "VLLM_STRIX_USB4_DEVICES": ",".join(devices),
        "VLLM_HOST_IP": options.local_address,
        "GLOO_SOCKET_IFNAME": options.control_interface,
    }
    if options.profile_id in {"ds41", "ds411214"}:
        env.update({"VLLM_STRIX_DS41_ROWS0":"1056", "VLLM_STRIX_DS41_ENGRAM":mount+"/engram/engram_manifest.json",
                    "VLLM_STRIX_DS41_ENGRAM_STUB":"0", "VLLM_STRIX_DS41_ENGRAM_K7":"1"})
    draft = None
    draft_mount = "/models/draft"
    if options.profile_id == "ds411214" and options.speculation == "dspark":
        draft = _path(model.parent / "dspark")
        draft_mount = "/models/dspark"
        if draft == cache or draft in cache.parents or cache in draft.parents:
            raise ValueError("Keep DSpark and runtime cache directories separate.")
    if options.speculation != "baseline" and profile["draft_kind"] == "external":
        if draft_directory is None:raise ValueError("Select the matching DSpark drafter directory.")
        draft=_path(draft_directory)
        if draft==model or draft in model.parents or model in draft.parents:
            raise ValueError("Use separate main and DSpark drafter directories.")
        if draft==cache or draft in cache.parents or cache in draft.parents:
            raise ValueError("Keep drafter and runtime cache directories separate.")
    command = [
        engine, "run", "--rm", "--pull=never", "--name", f"{CONTAINER_PREFIX}-rank{options.rank}",
        "--hostname", f"vllm-amd-rank{options.rank}", "--network=host", "--ipc=host",
        "--group-add", "keep-groups", "--security-opt", "label=disable",
        "--label", "ai-toolbox-cockpit.backend=vllm",
        "--label", "ai-toolbox-cockpit.engine=vllm-amd",
        "--device", "/dev/kfd", "--device", "/dev/dri",
    ]
    for device in devices:
        command += ["--device", device]
    for key, value in env.items():
        command += ["-e", f"{key}={value}"]
    command += ["-v", f"{model}:{mount}:ro", "-v", f"{cache}:/workspace"]
    if options.profile_id == "ds41" and engram_source is not None:
        command += ["-v", f"{_path(engram_source)}:/models/engram-source.gguf:ro"]
    if draft is not None:
        command += ["-v", f"{draft}:{draft_mount}:ro"]
    command += [
        "--entrypoint", "/opt/venv/bin/python", image, "-m", "vllm.entrypoints.cli.main", "serve", mount,
        "--served-model-name", profile["served_name"], *args,
        "--distributed-executor-backend", "mp", "--nnodes", "2", "--tensor-parallel-size", "2",
        "--master-addr", options.coordinator, "--master-port", str(options.master_port),
        "--node-rank", str(options.rank), "--distributed-timeout-seconds", "7200",
        "--cpu-distributed-timeout-seconds", "7200",
        "--kernel-config", '{"enable_rocm_segmented_attn_autotune":true}',
    ]
    if options.prompt_token_details:
        command += ["--enable-prompt-tokens-details"]
    if options.profile_id == "ds411214":
        command += ["--override-generation-config", '{"temperature":0.6,"top_p":0.95}']
    if options.speculation != "baseline":
        config = {**profile["speculation"], "num_speculative_tokens": options.draft_tokens}
        if "model" in config:config["model"] = draft_mount if draft is not None else mount
        command += ["--speculative-config", json.dumps(config, separators=(",", ":"))]
    if options.role == "head":
        command += ["--host", options.api_host, "--port", str(options.api_port)]
    else:
        command += ["--headless"]
    return command
