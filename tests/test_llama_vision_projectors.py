import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_toolbox_cockpit.backends.llama_cpp.config import get_vision_projector_config, load_models
from ai_toolbox_cockpit.backends.llama_cpp.model_manager import get_local_vision_projectors, scan_local_models
from ai_toolbox_cockpit.backends.llama_cpp.server_runner import build_server_cmd


class VisionProjectorsTest(unittest.TestCase):
    def test_catalog_marks_muse_and_all_curated_qwen_entries_as_vision_models(self):
        configs = {model["repo"]: model for model in load_models()}
        expected_repos = {
            "unsloth/Muse-Glimmer-30B-GGUF",
            "unsloth/Qwen3.5-122B-A10B-GGUF",
            "unsloth/Qwen3.5-122B-A10B-MTP-GGUF",
            "unsloth/Qwen3.6-27B-GGUF",
            "unsloth/Qwen3.8-27B-GGUF",
            "kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF",
            "cafonez/Qwen3.8-27B-ROCmI4-MTP-GGUF",
            "unsloth/Qwen3.6-27B-MTP-GGUF",
            "unsloth/Qwen3.6-35B-A3B-GGUF",
            "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
            "unsloth/GLM-5.3-Flash-GGUF",
        }

        for repo in expected_repos:
            self.assertEqual(
                get_vision_projector_config(configs[repo])["patterns"],
                ["mmproj-*.gguf"],
            )

    def test_qwen4_q4_and_q8_download_the_exact_default_projector(self):
        configs = {model.get("id"): model for model in load_models()}
        for quant in ("q4xl", "q8xl"):
            with self.subTest(quant=quant):
                model = configs["llama-unsloth-qwen4-35b-a3b-" + quant + "-q8-engram"]
                self.assertTrue(model["vision_projector"]["default"])
                self.assertEqual(model["vision_projector"]["size_bytes"], 902822144)
                projector = next(x for x in model["auxiliary_downloads"] if x["role"] == "vision_projector")
                self.assertEqual(projector["revision"], model["revision"])
                files = projector["download_bundles"][projector["recommended_pattern"]]
                self.assertEqual(files, [{"path": "mmproj-BF16.gguf", "size_bytes": 902822144}])

    def test_projectors_are_discovered_beside_the_model_but_not_listed_as_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            models_dir = Path(temporary)
            model_dir = models_dir / "Muse-Glimmer-30B-GGUF"
            model_dir.mkdir()
            model = model_dir / "Muse-Glimmer-30B-UD-Q4_K_XL.gguf"
            projector = model_dir / "mmproj-Muse-Glimmer-30B-BF16.gguf"
            model.touch()
            projector.touch()

            self.assertEqual(
                get_local_vision_projectors(str(model), ["mmproj-*.gguf"]),
                [projector],
            )
            with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=models_dir):
                discovered = scan_local_models()

            self.assertEqual([entry["path"] for entry in discovered], [str(model)])

    def test_sharded_quant_finds_shared_projector_without_searching_other_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "DeepSeek-V4-Flash-Vision-Exp-GGUF"
            quant = repo / "UD-Q2_K_XL"
            quant.mkdir(parents=True)
            model = quant / "DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00001-of-00003.gguf"
            model.touch()
            projector = repo / "mmproj-BF16.gguf"
            projector.touch()
            other = root / "mmproj-other.gguf"
            other.touch()
            self.assertEqual(get_local_vision_projectors(str(model), ["mmproj-*.gguf"]), [projector])
            flat = repo / "DeepSeek-V4-Flash-Vision-Exp-UD-Q2_K_XL-00001-of-00003.gguf"
            flat.touch()
            self.assertEqual(get_local_vision_projectors(str(flat), ["mmproj-*.gguf"]), [projector])

    def test_linked_shard_group_discovers_source_projector_and_mounts_only_that_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source" / "UD-Q4_K_XL"
            source.mkdir(parents=True)
            target = source / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
            target.write_bytes(b"GGUF")
            second = target.with_name(target.name.replace("00001", "00002"))
            second.write_bytes(b"GGUF")
            projector = source.parent / "mmproj-BF16.gguf"
            projector.write_bytes(b"GGUF")
            models = root / "models"
            alias = models / "bundle" / "UD-Q4_K_XL"
            alias.mkdir(parents=True)
            (alias / target.name).symlink_to(target)
            (alias / second.name).symlink_to(second)
            grouped = str(alias / "Qwen4-35B-A3B-UD-Q4_K_XL-*-of-*.gguf")
            self.assertEqual(get_local_vision_projectors(grouped, [projector.name]), [projector])
            with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=models), patch("ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config", return_value={}):
                cmd = build_server_cmd(engine="podman", image="own/llama:tested", model_path=grouped, context_size=8192, use_fa=True, use_no_mmap=True, custom_args="", engine_args=[], vision_projector_path=str(projector))
            inside = "/run/cockpit/projector/mmproj-BF16.gguf"
            self.assertIn(f"{projector}:{inside}:ro", cmd)
            self.assertIn(f"{target}:/run/cockpit/model-shards/{target.name}:ro", cmd)
            self.assertIn(f"{second}:/run/cockpit/model-shards/{second.name}:ro", cmd)
            self.assertEqual(cmd[cmd.index("--mmproj") + 1], inside)
            self.assertNotIn(str(source.parent) + ":/models:ro", cmd)

    def test_internal_absolute_shard_links_use_resolved_readonly_file_mounts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            actual = root / "source"
            actual.mkdir()
            alias = root / "alias"
            alias.mkdir()
            paths = []
            for index in (1, 2):
                name = f"model-0000{index}-of-00002.gguf"
                file = actual / name
                file.write_bytes(b"GGUF")
                (alias / name).symlink_to(file)
                paths.append(file)
            with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=root), patch("ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config", return_value={}):
                cmd = build_server_cmd(engine="podman", image="own/llama:tested", model_path=str(alias / paths[0].name), context_size=8192, use_fa=True, use_no_mmap=True, custom_args="", engine_args=[])
            for file in paths:
                self.assertIn(f"{file}:/run/cockpit/model-shards/{file.name}:ro", cmd)
            self.assertIn(f"/run/cockpit/model-shards/{paths[0].name}", cmd)

    def test_absolute_directory_link_uses_canonical_path_inside_the_bind(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            target = source / "model.gguf"
            target.write_bytes(b"GGUF")
            alias = root / "alias"
            alias.symlink_to(source, target_is_directory=True)
            with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=root), patch("ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config", return_value={}):
                cmd = build_server_cmd(engine="podman", image="own/llama:tested", model_path=str(alias / target.name), context_size=8192, use_fa=True, use_no_mmap=True, custom_args="", engine_args=[])
            self.assertIn("/models/source/model.gguf", cmd)
            self.assertNotIn("/models/alias/model.gguf", cmd)

    def test_projector_must_be_a_matching_complete_regular_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "model.gguf"
            target.write_bytes(b"GGUF")
            kwargs = dict(engine="podman", image="own/llama:tested", model_path=str(target), context_size=8192, use_fa=True, use_no_mmap=True, custom_args="", engine_args=[])
            with patch("ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir", return_value=root), patch("ai_toolbox_cockpit.backends.llama_cpp.config.get_model_config", return_value={"vision_projector": {"patterns": ["mmproj-BF16.gguf"], "size_bytes": 5}}):
                for path in (root / "missing.gguf", root):
                    with self.subTest(path=path), self.assertRaisesRegex(ValueError, "regular file"):
                        build_server_cmd(vision_projector_path=str(path), **kwargs)
                wrong = root / "wrong.gguf"
                wrong.write_bytes(b"GGUF!")
                with self.assertRaisesRegex(ValueError, "matching vision projector"):
                    build_server_cmd(vision_projector_path=str(wrong), **kwargs)
                correct = root / "mmproj-BF16.gguf"
                correct.write_bytes(b"GGUF")
                with self.assertRaisesRegex(ValueError, "wrong size"):
                    build_server_cmd(vision_projector_path=str(correct), **kwargs)

    def test_server_adds_only_the_explicitly_selected_vision_projector(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary) / "Muse-Glimmer-30B-GGUF"
            model_dir.mkdir()
            model = model_dir / "Muse-Glimmer-30B-UD-Q4_K_XL.gguf"
            projector = model_dir / "mmproj-Muse-Glimmer-30B-BF16.gguf"
            model.touch()
            projector.touch()
            kwargs = dict(
                engine="podman",
                image="docker.io/example/llama-rocm:latest",
                model_path=str(model),
                context_size=65536,
                use_fa=True,
                use_no_mmap=True,
                platform_id="strix-halo",
                engine_args=[],
                custom_args="",
            )
            with patch(
                "ai_toolbox_cockpit.backends.llama_cpp.model_manager.get_models_dir",
                return_value=Path(temporary),
            ):
                text_only = build_server_cmd(**kwargs)
                vision = build_server_cmd(
                    vision_projector_path=str(projector), **kwargs
                )

            self.assertNotIn("--mmproj", text_only)
            projector_index = vision.index("--mmproj")
            self.assertEqual(
                vision[projector_index + 1],
                "/models/Muse-Glimmer-30B-GGUF/mmproj-Muse-Glimmer-30B-BF16.gguf",
            )


if __name__ == "__main__":
    unittest.main()
