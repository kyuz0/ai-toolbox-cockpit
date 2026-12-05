"""Engram companions and external numbered shards remain exact read-only inputs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_toolbox_cockpit.backends.llama_cpp.model_manager import get_local_engram_models
from ai_toolbox_cockpit.backends.llama_cpp.server_runner import build_server_cmd


class LlamaEngramTests(unittest.TestCase):
    def command(self, root, model, config=None, **overrides):
        options = dict(engine="podman", image="docker.io/example/llama:test", model_path=str(model),
                       context_size=1048576, use_fa=False, use_no_mmap=False,
                       custom_args="--jinja", engine_args=[])
        options.update(overrides)
        with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=root), patch(
            "ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config", return_value=config or {}
        ):
            return build_server_cmd(**options)

    def test_external_sibling_is_mounted_as_an_exact_file_with_its_original_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "models"
            sidecars = Path(directory) / "sidecars"
            root.mkdir(); sidecars.mkdir()
            first = root / "Example-00001-of-00002.gguf"
            second = sidecars / "Example-00002-of-00002.gguf"
            first.write_bytes(b"main")
            second.write_bytes(b"table")
            (sidecars / "unrelated-private-file").write_text("private")
            (root / second.name).symlink_to(second)
            command = self.command(root, first)
            self.assertEqual(command[command.index("-m") + 1], "/run/cockpit/model-shards/" + first.name)
            self.assertIn(f"{first}:/run/cockpit/model-shards/{first.name}:ro", command)
            self.assertIn(f"{second}:/run/cockpit/model-shards/{second.name}:ro", command)
            self.assertFalse(any(argument.startswith(str(sidecars) + ":") for argument in command))
            self.assertNotIn("--ple", command)

    def test_missing_last_shard_requires_the_declared_engram_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "Example-00001-of-00002.gguf"
            table = root / "table.gguf_file"
            model.write_bytes(b"main"); table.write_bytes(b"table")
            with self.assertRaisesRegex(ValueError, "Missing GGUF shard"):
                self.command(root, model, engram_model_path=str(table))
            config = {"engram": {"required": True, "replaceable_last_shards": ["Example-00002-of-00002.gguf"]}}
            with self.assertRaisesRegex(ValueError, "Select a downloaded Engram"):
                self.command(root, model, config)
            command = self.command(root, model, config, engram_model_path=str(table))
            self.assertEqual(command[command.index("--ple") + 1], "/run/cockpit/engram/table.gguf_file")

    def test_an_engram_cannot_hide_a_missing_trunk_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "Example-00001-of-00003.gguf"
            first.write_bytes(b"main")
            table = root / "table.gguf_file"; table.write_bytes(b"table")
            config = {"engram": {"replaceable_last_shards": ["Example-00003-of-00003.gguf"]}}
            with self.assertRaisesRegex(ValueError, "00002-of-00003"):
                self.command(root, first, config, engram_model_path=str(table))

    def test_external_engram_mount_and_explicit_large_context_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "models"; root.mkdir()
            model = root / "Example.gguf"; model.write_bytes(b"main")
            table = Path(directory) / "a table.gguf_file"; table.write_bytes(b"table")
            command = self.command(root, model, engram_model_path=str(table), context_size=2097152)
            self.assertIn(f"{table}:/run/cockpit/engram/{table.name}:ro", command)
            self.assertEqual(command[command.index("-c") + 1], "2097152")
            self.assertLess(command.index(f"{table}:/run/cockpit/engram/{table.name}:ro"), command.index("docker.io/example/llama:test"))

    def test_incomplete_companion_is_rejected_by_its_curated_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "Example.gguf"; model.write_bytes(b"main")
            table = root / "table.gguf_file"; table.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "wrong size"):
                self.command(root, model, {"engram": {"size_bytes": 32}}, engram_model_path=str(table))

    def test_wrong_same_sized_engram_cannot_replace_a_declared_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "Example-00001-of-00002.gguf"
            model.write_bytes(b"main")
            wrong = root / "Example-00002-of-00002.gguf"
            wrong.write_bytes(b"table")
            config = {"engram": {"patterns": ["selected.gguf_file"], "size_bytes": 5,
                                 "replaceable_last_shards": [wrong.name]}}
            with self.assertRaisesRegex(ValueError, "matching Engram"):
                self.command(root, model, config, engram_model_path=str(wrong))

    def test_discovery_stays_with_the_selected_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "Example-GGUF"; quant = repo / "Q4"
            quant.mkdir(parents=True)
            model = quant / "Example-Q4-00001-of-00002.gguf"; model.touch()
            (repo / "engram").mkdir()
            table = repo / "engram/table.gguf_file"; table.touch()
            (root / "table.gguf_file").touch()
            with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=root):
                self.assertEqual(get_local_engram_models(str(model), ["table.gguf_file"]), [table])


if __name__ == "__main__":
    unittest.main()
