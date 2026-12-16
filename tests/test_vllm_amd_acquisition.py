import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_toolbox_cockpit.backends.vllm.amd_acquisition import (
    download_entry, shard_placement,
)
from ai_toolbox_cockpit.catalog.loader import load_model_catalog, load_toolbox_catalog


def entry():
    return next(item for item in load_model_catalog().backends["vllm"].entries if item["id"] == "vllm-amd-deepseek41-flash1017-native")


def test_default_acquisition_partitions_weights_without_omitting_metadata():
    main, worker = download_entry(entry(), 0), download_entry(entry(), 1)
    assert len(main["download"]["files"]) == 51
    assert len(worker["download"]["files"]) == 5
    assert all(not item["path"].endswith(".safetensors") for item in worker["download"]["files"])
    assert {item["path"] for item in worker["download"]["files"]} <= {item["path"] for item in main["download"]["files"]}


def test_balanced_placement_drives_both_download_lists(tmp_path):
    defaults = shard_placement(None)
    files = defaults["rank0"]
    placement = tmp_path/"placement.json"
    placement.write_text(json.dumps({"rank0": files[::2], "rank1": files[1::2]}))
    for rank in (0, 1):
        selected = download_entry(entry(), rank, placement)
        assert {item["path"] for item in selected["download"]["files"] if item["path"].endswith(".safetensors")} == set(files[rank::2])
    placement.write_text(json.dumps({"rank0": files, "rank1": files[:1]}))
    with pytest.raises(ValueError, match="exactly one"):
        shard_placement(placement)










def test_named_native_engine_exposes_qualified_main_models():
    catalog = load_toolbox_catalog()
    toolbox, = [t for t in catalog.platform_toolboxes("strix-halo")
                if t.backend_config.get("checkpoint_preparation") == "vllm-amd-deepseek-native"]
    assert toolbox.id == "strix-vllm-amd-usb4"
    assert catalog.resolve_toolbox_id("strix-vllm-amd-usb4-1214") == toolbox.id
    assert toolbox.backend_config["supported_model_ids"] == ["vllm-amd-deepseek41-flash1214-native", entry()["id"], "vllm-amd-glm53-reap25-mlx4", "vllm-amd-qwen38-flash-next-fp8", "vllm-amd-glm53-flash-nvfp4"]
    assert toolbox.backend_config["engine_selector"]["id"] == "vllm-amd"
    assert not toolbox.backend_config.get("local_image", False)
    assert toolbox.image.startswith("docker.io/kyuz0/vllm-therock-gfx1151@sha256:")
    from ai_toolbox_cockpit.runtime.engines import ContainerEngine
    from ai_toolbox_cockpit.runtime.images import ImageCommands
    assert ImageCommands(ContainerEngine.PODMAN).pull(toolbox.image) == ["podman", "pull", toolbox.image]
    assert not toolbox.toolbox_compatible


def test_reap_split_uses_its_own_shards_and_flash_keeps_separate_mtp_file(tmp_path):
    from ai_toolbox_cockpit.backends.vllm.amd_profiles import runtime_profile
    for key,names in [('glm53reap',['model-00001.safetensors','model-00030.safetensors']),
                      ('qwen38',['model-00001-of-00002.safetensors','model-00002-of-00002.safetensors']),
                      ('glm53',['model-00001-of-00001.safetensors','model_mtp.safetensors'])]:
        profile=runtime_profile(key)
        item={'id':profile['model_id'],'repo':profile['repository'],'revision':profile['revision'],
              'download':{'directory':'~/models/native','files':[{'path':name,'size_bytes':10} for name in names]+[{'path':'config.json','size_bytes':2}]}}
        placement=tmp_path/(key+'.json');placement.write_text(json.dumps({'rank0':names[:1],'rank1':names[1:]}))
        for rank in (0,1):
            selected=download_entry(item,rank,placement)
            assert [f['path'] for f in selected['download']['files']]==[names[rank],'config.json']
        with pytest.raises(ValueError,match='matching pinned'):
            download_entry({**item,'revision':'other'},0,placement)
