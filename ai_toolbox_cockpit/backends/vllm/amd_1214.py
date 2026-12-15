"""Stage the official 1214 rank with the pinned plugin's CPU-only tools."""
import json
from pathlib import Path
import subprocess

from .amd_discovery import prepared_rank
from .amd_profiles import checkpoint_profile

MODEL = "vllm-amd-deepseek41-flash1214-native"
PROFILE = "ds411214"


def local_paths(entry, paths):
    """Recognize a rank already installed in the catalogue directory."""
    if entry.get("id") != MODEL or paths.get("prepared") or paths.get("source"):
        return paths
    directory = Path(entry["download"]["directory"]).expanduser()
    matches = []
    for rank in (0, 1):
        root = directory / f"rank{rank}"
        if prepared_rank({"prepared": str(root)}) == rank:
            matches.append(root)
    if len(matches) == 1:
        return {"source": str(directory), "prepared": str(matches[0])}
    return paths


def rank_entry(entry, rank):
    if rank not in (0, 1):
        raise ValueError("Choose the API or worker node.")
    spec = checkpoint_profile(PROFILE)["ranks"][rank]
    files = {f["path"]: f["size_bytes"] for f in entry["download"]["files"]}
    files.update(spec["expected_files"])
    files.update({"engram/" + k: v for k, v in spec["engram_sizes"].items()})
    return {**entry, "download": {**entry["download"], "files": [
        {"path": name, "size_bytes": size} for name, size in files.items()
    ]}}


def prepare(directory: Path, rank: int, image: str):
    spec = checkpoint_profile(PROFILE)
    if rank not in (0, 1) or ":" in str(directory):
        raise ValueError("Choose the node and a valid 1214 installation directory.")
    root = directory / f"rank{rank}"
    draft = directory / "dspark"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / ".cockpit-1214.json"
    identity = {"rank": rank, "revision": spec["revision"], "image": image}
    if any(directory.iterdir()):
        if marker.is_symlink() or not marker.is_file() or json.loads(marker.read_text()) != identity:
            raise ValueError("Choose an empty folder or a matching interrupted 1214 download.")
        if any(p.is_symlink() for p in (root, draft)) or any(p.is_symlink() for p in root.rglob("*")):
            raise ValueError("The download destination contains unexpected symbolic links.")
    else:
        with marker.open("x") as stream:
            json.dump(identity, stream)
    root.mkdir(exist_ok=True)
    draft.mkdir(exist_ok=True)
    mount = "/models/deepseek"
    repo, rev = spec["repository"], spec["revision"]
    source = ["--repo", repo, "--rev", rev]

    def run(tool, *args, offline=False):
        mounts = ["-v", f"{root}:{mount}" + (":ro" if offline else "")]
        if offline:
            mounts += ["-v", f"{draft}:/models/dspark"]
        subprocess.run(["podman", "run", "--rm", "--pull=missing",
                        "--network=none" if offline else "--network=host",
                        "--security-opt", "label=disable", *mounts, "--entrypoint",
                        "/opt/venv/bin/python", image, f"/opt/vllm-strix/tools/ds41_{tool}.py",
                        *args], check=True)

    run("fetch_rank", *source, "--rank", str(rank), "--out", mount, "--fetch-meta")
    run("engram_extract", "--from-hf", repo, "--rev", rev, "--heads", "12-23" if rank else "0-11",
        "--out", mount + "/engram", "--src-headers", mount + "/src_headers.json", "--verify", "48", "--workers", "4")
    run("fetch_vision", mount, *source)
    run("make_dspark", "--src", mount, "--out", "/models/dspark", offline=True)
    return root
