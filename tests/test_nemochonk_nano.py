"""One Nano checkpoint shared by the Gufo and Loom server profiles."""

from ai_toolbox_cockpit.backends.gufo import model_manager as gufo, server_runner as gufo_runner
from ai_toolbox_cockpit.backends.loom import model_manager as loom, server_runner as loom_runner


def test_nano_shared_download_and_launch(tmp_path, monkeypatch):
    suffix = "nemochonk-nano-95b-ud-q4-k-xl"
    model = gufo.get_model("gufo-" + suffix)
    bundle = loom.get_bundle("loom-" + suffix)
    monkeypatch.setattr(gufo, "search_roots", lambda: (tmp_path,))
    commands = gufo.get_download_commands(model, tmp_path, include_vision=True)
    assert len(commands) == 1
    assert model["revision"] in commands[0]
    directory = tmp_path / bundle["directory"]
    assert directory / "parameter" == tmp_path / model["directory"]
    for item in bundle["files"]:
        path = directory / item["path"]
        if path.suffix == ".gguf":
            assert item["source"]["revision"] == model["revision"]
            assert item["source"]["path"] in commands[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            file.truncate(item["size_bytes"])
    assert not gufo.missing_files(model, include_vision=True)
    assert not loom.download_files(bundle, tmp_path)
    common = dict(engine="podman", image="local", engine_args=[], platform_id="strix-halo")
    g = gufo_runner.build_server_cmd(**common, model_id=model["id"],
                                     speculation_mode="mtp", vision_enabled=True)
    assert "--mmproj" in g and "--mtp-model" in g
    assert g[g.index("--speculative") + 1] == "mtp"
    l = loom_runner.build_server_cmd(**common, model_id=bundle["id"], models_dir=tmp_path)
    for flag, value in [("--preset", "chat-1m"), ("--rows", "4"),
                        ("--draft-tokens", "7"), ("--speculation", "mtp")]:
        assert l[l.index(flag) + 1] == value
    for cmd in (g, l):
        assert cmd[cmd.index("--context") + 1] == "1048576"
    for runner, entry, kwargs in [(gufo_runner, model, {}), (loom_runner, bundle, {"models_dir": tmp_path})]:
        cmd = runner.build_server_cmd(**common, model_id=entry["id"], context_size=1100000, **kwargs)
        assert cmd[cmd.index("--context") + 1] == "1100000"
