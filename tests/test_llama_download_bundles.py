"""Exact Engram bundles retain their companion, pin and complete byte count."""
from unittest.mock import patch

import pytest

from ai_toolbox_cockpit.backends.llama_cpp.model_manager import get_download_cmd, is_download_bundle_installed
from ai_toolbox_cockpit.backends.llama_cpp.models import LlamaCppModelPanel, get_download_sources
from ai_toolbox_cockpit.catalog import load_model_catalog
from ai_toolbox_cockpit.catalog.schema import CatalogError, _validate_model_entry

REPO = "example/Model-GGUF"
FILES = [{"path": "Q4/Model-Q4-00001-of-00002.gguf", "size_bytes": 4},
         {"path": "engram/table.gguf_file", "size_bytes": 5}]
ENTRY = {"id": "model-q4", "name": "Model Q4", "repo": REPO,
         "download_bundles": {"Q4 with Q8 table": FILES}}


def test_exact_bundle_command_omits_the_unselected_stock_table(tmp_path):
    with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=tmp_path):
        command = get_download_cmd(REPO, "Q4 with Q8 table", "a" * 40, files=[row["path"] for row in FILES])
    assert command[-2:] == [row["path"] for row in FILES]
    assert command[command.index("--revision") + 1] == "a" * 40
    assert "--include" not in command
    assert command[command.index("--local-dir") + 1] == str(tmp_path / "Model-GGUF")


def test_bundle_installed_requires_every_final_file_and_size(tmp_path):
    directory = tmp_path / "example/Model-GGUF"
    with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=tmp_path):
        for row in FILES:
            file = directory / row["path"]
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"x" * row["size_bytes"])
        assert is_download_bundle_installed(REPO, FILES)
        table = directory / FILES[1]["path"]
        table.write_bytes(b"shorter than selected")
        assert not is_download_bundle_installed(REPO, FILES)
        table.rename(str(table) + ".part")
        assert not is_download_bundle_installed(REPO, FILES)


def test_download_source_preserves_bundle_and_actual_repository():
    source = get_download_sources([ENTRY])[0]
    assert source["download_bundles"] == ENTRY["download_bundles"]
    panel = LlamaCppModelPanel(load_model_catalog().backends["llama_cpp"])
    with patch("ai_toolbox_cockpit.backends.llama_cpp.models.get_download_cmd", return_value=["hf"]) as build:
        assert panel._download_command(source, "Q4 with Q8 table") == ["hf"]
    build.assert_called_once_with(REPO, "Q4 with Q8 table", "", files=[row["path"] for row in FILES])


@pytest.mark.parametrize("path", ["../table.gguf", "/table.gguf", "--table.gguf", "Q4/*.gguf", "Q4\\table.gguf", "config.json"])
def test_bundle_rejects_non_exact_or_unsafe_paths(path):
    entry = {**ENTRY, "download_bundles": {"Q4": [{"path": path, "size_bytes": 4}]}}
    with pytest.raises(CatalogError):
        _validate_model_entry("llama_cpp", entry, "fixture")


def test_bundle_and_explicit_large_context_are_valid_catalogue_data():
    _validate_model_entry("llama_cpp", {**ENTRY, "server_defaults": {"context_size": 16777216}}, "fixture")


def test_other_publisher_cannot_satisfy_the_curated_bundle(tmp_path):
    directory = tmp_path / "other/Model-GGUF"
    for row in FILES:
        file = directory / row["path"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x" * row["size_bytes"])
    with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=tmp_path):
        assert not is_download_bundle_installed(REPO, FILES)
