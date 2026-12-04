"""Pinned native downloads and CPU preparation command construction."""
from pathlib import Path
import json

from .amd import _path, ds41_profile
from .amd_profiles import profile_for_model


PREPARATION = "vllm-amd-deepseek-native"


def download_entry(entry: dict, rank: int, placement: Path | None = None) -> dict:
    if rank not in (0, 1):
        raise ValueError("Choose the API node or worker node.")
    profile = profile_for_model(entry["id"])
    if (entry["repo"], entry["revision"]) != (profile["repository"], profile["revision"]):
        raise ValueError("Select the matching pinned vLLM-AMD checkpoint.")
    native = {"expected_files": {item["path"]: item["size_bytes"] for item in entry["download"]["files"]
                                  if item["path"].endswith(".safetensors")}}
    if profile.get('default_shard_placement'):
        native['default_shard_placement'] = profile['default_shard_placement']
    assigned = set(shard_placement(placement, profile=native)[f"rank{rank}"])
    files = [item for item in entry["download"]["files"]
             if not item["path"].endswith(".safetensors") or item["path"] in assigned]
    return {**entry, "download": {**entry["download"], "files": files}}


def shard_placement(path: Path | dict | None, profile=None):
    profile = profile or ds41_profile()
    main = {name for name in profile["expected_files"] if name.endswith(".safetensors")
            and not name.startswith("engram-projections-")}
    placement = path if isinstance(path, dict) else json.loads(path.read_text()) if path else profile.get('default_shard_placement', {"rank0": sorted(main), "rank1": []})
    if set(placement) != {"rank0", "rank1"} or any(not isinstance(placement[key], list) for key in placement):
        raise ValueError("Shard placement must contain rank0 and rank1 file lists.")
    left, right = placement["rank0"], placement["rank1"]
    if any(not isinstance(name, str) for name in left+right) or len(set(left+right)) != len(left+right) or set(left+right) != main:
        raise ValueError("Assign every native model shard to exactly one node.")
    return placement
