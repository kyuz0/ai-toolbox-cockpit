from dataclasses import replace
import json
from pathlib import Path

import pytest

from ai_toolbox_cockpit.backends.vllm.amd import AmdNodeOptions, build_amd_server_cmd, usb4_devices


@pytest.fixture
def layout(tmp_path):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps({
        "1-2.0/0": {"device": "/dev/tbstream0", "openable": True},
        "1-2.0/1": {"device": "/dev/tbstream1", "openable": True},
        "1-3.0/0": {"device": "/dev/tbstream2", "openable": True},
        "1-3.0/1": {"device": "/dev/tbstream3", "openable": True},
    }))
    return path


def options(**changes):
    return replace(AmdNodeOptions(role="head", coordinator="192.0.2.10",
                                  local_address="192.0.2.10", control_interface="eth0"), **changes)


def command(layout, opts):
    return build_amd_server_cmd(engine="podman", image="localhost/vllm-amd:qualified",
                                model_directory=Path("/data/checkpoint"), cache_directory=Path("/cache/runtime"),
                                layout=layout, options=opts)


@pytest.mark.parametrize("context", [1048576, 2097152, 4194304])
@pytest.mark.parametrize('profile_id', ['ds41', 'glm53'])
def test_explicit_context_above_native_passes_unchanged(layout, context, profile_id):
    opts=AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0',profile_id=profile_id,context=context)
    argv = command(layout, opts)
    assert argv[argv.index("--max-model-len") + 1] == str(context)
    assert argv.count("--max-model-len") == 1


def test_disabled_has_no_draft_or_speculative_configuration(layout):
    argv = command(layout, options(speculation="baseline"))
    assert "--speculative-config" not in argv
    assert not any("HF_TOKEN" in value for value in argv)
    assert "--pull=never" in argv
    assert "VLLM_STRIX_USB4_DEVICES=/dev/tbstream0,/dev/tbstream1,/dev/tbstream2,/dev/tbstream3" in argv


def test_dspark_uses_native_checkpoint_and_explicit_count(layout):
    argv = command(layout, options(speculation="dspark", draft_tokens=4))
    config = json.loads(argv[argv.index("--speculative-config") + 1])
    assert config == {"method": "dspark", "model": "/models/deepseek",
                      "num_speculative_tokens": 4, "enable_adaptive_verification": True}
    assert argv[argv.index("--kv-cache-memory-bytes") + 1] == str(2 * 1024**3)
    assert "--default-chat-template-kwargs" not in argv


def test_worker_has_correct_rank_without_api_listener(layout):
    argv = command(layout, options(role="worker", local_address="192.0.2.11"))
    assert argv[argv.index("--node-rank") + 1] == "1"
    assert "--headless" in argv and "--host" not in argv and "--port" not in argv
    assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
    assert "VLLM_HOST_IP=192.0.2.11" in argv and "GLOO_SOCKET_IFNAME=eth0" in argv


def test_single_link_layout_is_rejected(layout):
    rows = json.loads(layout.read_text())
    layout.write_text(json.dumps({k: v for k, v in rows.items() if k.startswith("1-2.0/")}))
    with pytest.raises(ValueError, match="two links"):
        usb4_devices(layout)


def test_layout_cannot_mount_arbitrary_device(layout):
    rows = json.loads(layout.read_text())
    rows["1-2.0/0"]["device"] = "/dev/mem"
    layout.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="invalid stream"):
        usb4_devices(layout)


@pytest.mark.parametrize("change", [{"context": 0}, {"context": True}, {"coordinator": "127.0.0.1"},
                                   {"control_interface": "eth0;touch bad"}, {"draft_tokens": 0}])
def test_invalid_node_inputs_are_rejected(change):
    with pytest.raises(ValueError):
        options(**change)


@pytest.mark.parametrize('profile_id,method,context,kv_bytes,draft_tokens',[
    ('ds41','dspark',262144,2147483648,4),
    ('glm53reap','dspark',65536,7851737088,8),
    ('qwen38','mtp',131072,17179869184,5),
    ('glm53','mtp',131072,17179869184,5),
])
def test_each_selected_model_uses_its_author_profile(layout,profile_id,method,context,kv_bytes,draft_tokens):
    opts=AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0',profile_id=profile_id)
    assert (opts.speculation,opts.context,opts.kv_cache_bytes,opts.draft_tokens)==(method,context,kv_bytes,draft_tokens)
    argv=build_amd_server_cmd(engine='podman',image='localhost/vllm-amd:qualified',model_directory=Path('/data/main'),
                             cache_directory=Path('/cache/runtime'),layout=layout,options=opts,draft_directory=Path('/data/draft'))
    assert argv[argv.index('--max-model-len')+1]==str(context)
    assert argv[argv.index('--kv-cache-memory-bytes')+1]==str(kv_bytes)
    assert argv.count('--speculative-config')==1
    config=json.loads(argv[argv.index('--speculative-config')+1])
    assert config['method']==method and config['num_speculative_tokens']==draft_tokens
    if method=='mtp':assert 'model' not in config
    elif profile_id=='glm53reap':assert config['model']=='/models/draft'
    else:assert config['model']=='/models/deepseek'
    env=[argv[i+1] for i,item in enumerate(argv[:-1]) if item=='-e']
    if profile_id!='ds41':assert not any(value.startswith('VLLM_STRIX_DS41_') for value in env)


@pytest.mark.parametrize('profile_id',['ds41','glm53reap','qwen38','glm53'])
def test_baseline_removes_all_speculation_and_ignores_dormant_sidecar(layout,profile_id):
    opts=AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0',profile_id=profile_id,speculation='baseline')
    argv=build_amd_server_cmd(engine='podman',image='localhost/vllm-amd:qualified',model_directory=Path('/data/main'),
                             cache_directory=Path('/cache/runtime'),layout=layout,options=opts,draft_directory=Path('/data/main'))
    assert '--speculative-config' not in argv
    assert not any(':/models/draft' in arg for arg in argv)


def test_reap_requires_its_separate_local_draft(layout):
    opts=AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0',profile_id='glm53reap')
    with pytest.raises(ValueError,match='matching DSpark drafter'):
        command(layout,opts)
    with pytest.raises(ValueError,match='separate main'):
        build_amd_server_cmd(engine='podman',image='localhost/vllm-amd:qualified',model_directory=Path('/data/main'),
                             cache_directory=Path('/cache/runtime'),layout=layout,options=opts,draft_directory=Path('/data/main'))


def test_unselected_or_incompatible_profile_is_rejected():
    with pytest.raises(ValueError,match='supported vLLM-AMD'):
        AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0',profile_id='unknown')
    with pytest.raises(ValueError,match='supported speculative'):
        AmdNodeOptions(role='head',coordinator='192.0.2.10',local_address='192.0.2.10',control_interface='eth0',profile_id='qwen38',speculation='dspark')


def test_public_driver_data_stream_keys_preserve_exact_generated_command(layout):
    original = command(layout, options())
    rows = json.loads(layout.read_text())
    layout.write_text(json.dumps({key.rsplit('/',1)[0]+'/data'+key.rsplit('/',1)[1]: value
                                 for key,value in rows.items()}))
    assert usb4_devices(layout) == tuple('/dev/tbstream'+str(i) for i in range(4))
    assert command(layout, options()) == original


@pytest.mark.parametrize('alias', ['0', 'data0'])
def test_duplicate_normalized_streams_are_rejected(layout, alias):
    rows = json.loads(layout.read_text())
    if alias == '0':
        rows['1-2.0/data0'] = rows['1-2.0/0']
    else:
        rows['1-2.0/data0'] = rows.pop('1-2.0/0')
        rows['1-2.0/0'] = rows['1-2.0/data0']
    layout.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='repeats a stream'):
        usb4_devices(layout)


def test_unrecognized_public_stream_name_is_rejected(layout):
    rows = json.loads(layout.read_text())
    rows['1-2.0/data2'] = rows.pop('1-2.0/0')
    layout.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='invalid stream'):
        usb4_devices(layout)


def test_prompt_token_details_is_explicit_and_preserves_source_default(layout):
    assert "--enable-prompt-tokens-details" not in command(layout, options())
    argv = command(layout, options(prompt_token_details=True, concurrent_requests=8))
    assert argv.count("--enable-prompt-tokens-details") == 1
    assert argv[argv.index("--max-num-seqs")+1] == "8"
    with pytest.raises(ValueError, match="cache usage"):
        options(prompt_token_details="yes")


def test_qfn_vision_default_and_explicit_text_only(layout):
    opts = AmdNodeOptions(role="head", coordinator="192.0.2.10", local_address="192.0.2.10", control_interface="eth0", profile_id="qwen38")
    assert opts.image_limit == 32
    for limit in (32, 0, 64):
        argv=command(layout, replace(opts, image_limit=limit))
        assert json.loads(argv[argv.index("--limit-mm-per-prompt")+1]) == {"image":limit,"video":0}
    with pytest.raises(ValueError, match="no image input"):
        replace(opts, profile_id="glm53reap", image_limit=1)


def test_image_disabled_profile_retains_its_original_cli(layout):
    opts=AmdNodeOptions(role="head",coordinator="192.0.2.10",local_address="192.0.2.10",control_interface="eth0",profile_id="glm53")
    assert opts.image_limit is None
    argv=command(layout,opts)
    assert json.loads(argv[argv.index("--limit-mm-per-prompt")+1]) == {"image":0,"video":0}
    with pytest.raises(ValueError, match="no image input"):
        replace(opts,image_limit=1)


def test_deepseek_image_control_uses_requested_default_and_preserves_overrides(layout):
    opts=options()
    assert opts.image_limit==128
    for limit in (128,0,32,256):
        argv=command(layout,replace(opts,image_limit=limit))
        assert json.loads(argv[argv.index("--limit-mm-per-prompt")+1])=={"image":limit}


@pytest.mark.parametrize("role,rank", [("head", 0), ("worker", 1)])
def test_official_1214_separate_rank_draft(layout, role, rank):
    from ai_toolbox_cockpit.backends.vllm.amd_profiles import profile_for_model
    from ai_toolbox_cockpit.backends.vllm.amd_1214 import MODEL
    from ai_toolbox_cockpit.catalog.loader import load_toolbox_catalog

    profile = profile_for_model(MODEL)
    boxes = load_toolbox_catalog().toolboxes
    box = boxes["strix-vllm-amd-usb4-1214"]
    assert box.backend_config["supported_model_ids"] == [MODEL]
    assert box.image != boxes["strix-vllm-amd-usb4"].image
    opts = AmdNodeOptions(role=role, coordinator="192.0.2.10", local_address=f"192.0.2.{10+rank}",
                          profile_id=profile["profile_id"], control_interface="eth0", context=2097152)
    args = command(layout, opts)
    assert args[args.index("--max-model-len")+1] == "2097152"
    assert "VLLM_STRIX_DS41_REPLAY=2" in args
    assert "/data/dspark:/models/dspark:ro" in args
    assert json.loads(args[args.index("--override-generation-config")+1]) == {"temperature": .6, "top_p": .95}
    assert json.loads(args[args.index("--speculative-config")+1]) == {
        "method": "dspark", "model": "/models/dspark", "num_speculative_tokens": 4,
        "enable_adaptive_verification": True}
    assert args[args.index("--node-rank")+1] == str(rank)
