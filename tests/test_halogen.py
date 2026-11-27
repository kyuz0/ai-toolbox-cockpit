import copy
import json
import os
import runpy
import subprocess
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from textual.widgets import Button, Input, Label, TabbedContent

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.backends.halogen.model_manager import (
    bundle_directory, fast_draft_download, get_bundle, get_download_commands, get_models_dir, incomplete_files, load_bundles, required_files, save_models_dir,
)
from ai_toolbox_cockpit.backends.halogen.runner import CONTAINER_NAME, build_server_cmd
from ai_toolbox_cockpit.backends.halogen.models import HalogenModelPanel
from ai_toolbox_cockpit.catalog import load_model_catalog, load_toolbox_catalog
from ai_toolbox_cockpit.catalog.schema import CatalogError, ModelCatalog, ToolboxCatalog
from ai_toolbox_cockpit.runtime.engines import ContainerEngine
from ai_toolbox_cockpit.runtime.images import LocalImage, inspect_local_images
from ai_toolbox_cockpit.runtime.interactive import InteractiveBackend, InteractiveRuntime
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.views.toolboxes import ToolboxesView
from ai_toolbox_cockpit.widgets import CockpitCheckbox, SearchableSelect


ROOT = Path(__file__).resolve().parents[1]
TOOLBOX_ID = "strix-halo-halogen-flash"
V2_ID = "qwen38-flash-next-v2"
ORCA_ID = "qwen38-flash-next-orca-vision"


def small_bundle(directory: Path, entry: dict | None = None) -> dict:
    """Small fixture files exercise real inventory checks without any weights."""
    bundle = copy.deepcopy(entry if entry is not None else load_bundles()[0])
    directory = bundle_directory(bundle, directory)
    for item in required_files(bundle):
        item["size_bytes"] = 4
        path = directory / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"HGN1" if item["path"] == bundle.get("fast_draft_head", {}).get("path") else b"test")
    return bundle


class HalogenTests(TestCase):
    def test_qwen4_bundle_directory_link_uses_actual_disk_and_mounts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configured = root / "configured"
            configured.mkdir()
            bundle = small_bundle(root / "other-disk", get_bundle("qwen4-35b-a3b-ht4-vision"))
            target = root / "other-disk" / bundle["subdirectory"]
            (configured / bundle["subdirectory"]).symlink_to(target, target_is_directory=True)
            self.assertEqual(bundle_directory(bundle, configured), target)
            self.assertEqual(get_download_commands(bundle, configured), [])
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                command = build_server_cmd(engine="podman", image="example:latest", engine_args=[],
                    platform_id="strix-halo", models_dir=configured, bundle_id=bundle["id"])
            self.assertIn(f"{target / bundle['checkpoint']}:/models/{bundle['checkpoint']}:ro", command)
            (target / bundle["checkpoint"]).unlink()
            download, = get_download_commands(bundle, configured)
            self.assertEqual(download[-1], str(target))

    def test_qwen4_file_and_tokenizer_links_outside_bundle_stop_repair_and_launch(self):
        for kind in ("file", "directory"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                bundle = small_bundle(root / "models", get_bundle("qwen4-35b-a3b-ht4-vision"))
                target = bundle_directory(bundle, root / "models")
                outside = root / "outside"
                outside.mkdir()
                if kind == "file":
                    path = target / bundle["vision_tower"]
                    path.unlink()
                    other = outside / "tower.hgn"
                    other.write_bytes(b"test")
                    path.symlink_to(other)
                else:
                    path = target / "tokenizer"
                    path.rename(target / "original-tokenizer")
                    path.symlink_to(outside, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "outside the selected bundle directory"):
                    get_download_commands(bundle, root / "models")
                with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                    with self.assertRaises(ValueError):
                        build_server_cmd(engine="podman", image="example:latest", engine_args=[],
                            platform_id="strix-halo", models_dir=root / "models", bundle_id=bundle["id"])
                panel = HalogenModelPanel(load_model_catalog().backends["halogen"])
                panel._pending_bundle = bundle
                panel._pending_directory = root / "models"
                with patch.object(panel, "notify") as notify:
                    panel._confirm_download()
                    self.assertIn("Repair its link", notify.call_args.args[0])

    def test_qwen4_owner_generation_allowances_reach_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            bundle = small_bundle(directory, get_bundle("qwen4-35b-a3b-ht4-vision"))
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                command = build_server_cmd(engine="podman", image="example:latest", engine_args=[],
                    platform_id="strix-halo", models_dir=directory, bundle_id=bundle["id"])
            for setting in ("MAX_TOKENS_DEFAULT=393216", "MAX_TOKENS_CAP=393216",
                            "MAX_THINKING_TOKENS=262144", "THINKING_ANSWER_ROOM=131072"):
                self.assertIn("HALOGEN_" + setting, command)

    def test_qwen4_bundle_repair_detects_invalid_default_head_signature(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            bundle = small_bundle(directory, get_bundle("qwen4-35b-a3b-ht4-vision"))
            self.assertEqual(incomplete_files(bundle, directory), [])
            head = bundle["fast_draft_head"]
            (bundle_directory(bundle, directory) / head["path"]).write_bytes(b"oops")
            self.assertEqual(incomplete_files(bundle, directory), [head])
            self.assertIn(head["path"], get_download_commands(bundle, directory)[0])

    def test_source_import_preserves_curated_halogen_bundles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = {
                "llama-models": "[]", "ds4-models": '{"repo": "example/models", "models": []}',
                "vllm-models": "MODEL_TABLE = {}", "comfy-manager": "MODEL_FAMILIES = []",
            }
            argv = ["import_source_catalogs.py"]
            for flag, content in sources.items():
                path = root / flag
                path.write_text(content)
                argv.extend([f"--{flag}", str(path)])
            output = root / "models.json"
            argv.extend(["--comfy-workflows", str(root), "--output", str(output)])
            with patch("sys.argv", argv):
                runpy.run_path(str(ROOT / "scripts/import_source_catalogs.py"), run_name="__main__")
            imported = ModelCatalog.from_dict(json.loads(output.read_text()))
            self.assertEqual(imported.backends["halogen"], load_model_catalog().backends["halogen"])

    def test_catalog_is_strix_only_and_server_only(self):
        catalog = load_toolbox_catalog()
        item = catalog.toolboxes[TOOLBOX_ID]
        self.assertFalse(item.toolbox_compatible)
        self.assertEqual(item.image, "ghcr.io/peonist-ai/halogen-flash-server:latest")
        self.assertEqual(item.feature_state("interactive"), "unavailable")
        for platform in catalog.platforms:
            self.assertEqual("halogen" in catalog.platform_backend_ids(platform.id), platform.id == "strix-halo")
        self.assertTrue(catalog.toolboxes["strix-halo-llama-rocm-10-0"].toolbox_compatible)
        self.assertEqual(load_model_catalog().backends["halogen"].kind, "hgn_bundle")

    def test_schema_rejects_inconsistent_server_only_flag(self):
        original = json.loads((ROOT / "ai_toolbox_cockpit/assets/toolboxes.json").read_text())
        for flag in ("false", 0):
            data = copy.deepcopy(original)
            next(entry for entry in data["toolboxes"] if entry["backend"] == "halogen")["toolbox_compatible"] = flag
            with self.assertRaisesRegex(CatalogError, "must be boolean"):
                ToolboxCatalog.from_dict(data)
        next(entry for entry in original["toolboxes"] if entry["backend"] == "halogen")["features"]["interactive"] = "supported"
        with self.assertRaisesRegex(CatalogError, "server-only"):
            ToolboxCatalog.from_dict(original)

    def test_bundle_schema_requires_sidecar_tokenizer_and_safe_paths(self):
        original = json.loads((ROOT / "ai_toolbox_cockpit/assets/models.json").read_text())
        for filename in ("qwen38-flash-next-w4b.overlay.hgn", "tokenizer/tokenizer.json"):
            data = copy.deepcopy(original)
            entry = data["backends"]["halogen"]["models"][0]
            entry["files"] = [item for item in entry["files"] if item["path"] != filename]
            with self.assertRaisesRegex(CatalogError, "must include"):
                ModelCatalog.from_dict(data)
        for filename in ("../escape.hgn", "/escape.hgn", "--bad.hgn"):
            data = copy.deepcopy(original)
            data["backends"]["halogen"]["models"][0]["files"][0]["path"] = filename
            with self.assertRaisesRegex(CatalogError, "invalid or duplicate path"):
                ModelCatalog.from_dict(data)

    def test_download_selects_exact_precision_and_pins_revision(self):
        quality, speed = load_bundles()[:2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for bundle in load_bundles():
                if bundle.get("embedded_ngram"):
                    continue
                command, = get_download_commands(bundle, directory)
                self.assertIn(bundle["checkpoint"], command)
                self.assertIn(bundle.get("overlay", bundle.get("ngram_table")), command)
                self.assertIn("tokenizer/chat_template.jinja", command)
                self.assertIn("tokenizer/tokenizer_config.json", command)
                self.assertEqual(command[command.index("--revision") + 1], bundle["revision"])
                self.assertEqual(command[-1], str(bundle_directory(bundle, directory)))
                if bundle.get("vision_tower"):
                    self.assertIn(bundle["vision_tower"], command)
            self.assertNotIn(speed["overlay"], get_download_commands(quality, directory)[0])
            self.assertNotIn(quality["overlay"], get_download_commands(speed, directory)[0])

    def test_qwen4_bundle_keeps_its_tokenizer_separate_and_includes_current_drafter(self):
        bundle = get_bundle("qwen4-35b-a3b-ht4-vision")
        self.assertEqual(bundle["revision"], "b49f2a553122bd316b53a805952126355a44ea9e")
        self.assertEqual(bundle["default_draft_head"], "fast")
        self.assertEqual(len(required_files(bundle)), 10)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command, = get_download_commands(bundle, root)
            self.assertEqual(command[-1], str(root / "qwen4-35b-a3b-ht4"))
            for filename in ("qwen4-35b-a3b-drafter-v2.hgn", "qwen4-35b-a3b-vision.hgn",
                             "tokenizer/generation_config.json"):
                self.assertIn(filename, command)
            fixture = small_bundle(root, bundle)
            self.assertFalse(incomplete_files(fixture, root))
            self.assertFalse((root / "tokenizer/tokenizer.json").exists())
            self.assertTrue((root / bundle["subdirectory"] / "tokenizer/tokenizer.json").is_file())

    def test_qwen4_defaults_mount_current_head_and_vision_and_preserve_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = small_bundle(root, get_bundle("qwen4-35b-a3b-ht4-vision"))
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                options = dict(engine="podman", image="halogen:test", engine_args=[],
                               platform_id="strix-halo", models_dir=root, bundle_id=bundle["id"])
                command = build_server_cmd(**options)
                self.assertNotIn("HALOGEN_CK_OVERLAY=none", command)
                self.assertIn("HALOGEN_REASONING_EFFORT=high", command)
                self.assertIn("HALOGEN_VISION_TOWER=/models/qwen4-35b-a3b-vision.hgn", command)
                self.assertIn(str(root / bundle["subdirectory"] / "qwen4-35b-a3b-drafter-v2.hgn")
                              + ":/models/qwen4-35b-a3b-drafter-v2.hgn:ro", command)
                override = build_server_cmd(**options, context_size=2097152, reasoning_effort="xhigh")
                self.assertIn("HALOGEN_CTX=2097152", override)
                self.assertIn("HALOGEN_KV_POOL_POSITIONS=2097152", override)
                self.assertIn("HALOGEN_REASONING_EFFORT=xhigh", override)
                disabled = build_server_cmd(**options, speculation="disabled")
                for flag in ("HALOGEN_MTP=0", "HALOGEN_PLD=0", "HALOGEN_PLD_SAMPLED=0",
                             "HALOGEN_GRAMMAR_DRAFT=0", "HALOGEN_CONC_MODE=0"):
                    self.assertIn(flag, disabled)

    def test_qwen4_catalog_rejects_bad_storage_and_draft_defaults(self):
        original = json.loads((ROOT / "ai_toolbox_cockpit/assets/models.json").read_text())
        for key, value in (("subdirectory", "../escape"), ("default_draft_head", "unknown"),
                           ("reasoning_effort", "invented")):
            data = copy.deepcopy(original)
            entry = next(e for e in data["backends"]["halogen"]["models"]
                         if e["id"] == "qwen4-35b-a3b-ht4-vision")
            entry[key] = value
            with self.assertRaises(CatalogError):
                ModelCatalog.from_dict(data)

    def test_faster_head_is_a_separate_pinned_download_shared_by_v2_bundles(self):
        text = get_bundle(V2_ID)
        vision = get_bundle(f"{V2_ID}-vision")
        self.assertEqual(text["fast_draft_head"], vision["fast_draft_head"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            head = text["fast_draft_head"]
            command, = get_download_commands(fast_draft_download(text), root)
            self.assertEqual(command[2:], [
                head["source"]["repo"], "qwen38-flash-next-drafter-r2-ht4.hgn",
                "--revision", "05ec74b75cd68c4d6486d15825f2fc73b2ffe304",
                "--local-dir", str(root),
            ])
            bundle_command, = get_download_commands(vision, root)
            self.assertNotIn(head["path"], bundle_command)

    def test_v2_launch_selects_head_and_draft_limits(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for bundle_id in (V2_ID, f"{V2_ID}-vision"):
                with self.subTest(bundle_id=bundle_id):
                    bundle = small_bundle(root, get_bundle(bundle_id))
                    head = bundle["fast_draft_head"]
                    head["size_bytes"] = 4
                    head_file = root / head["path"]
                    mount = f"{head_file}:/models/{head['path']}:ro"
                    args = dict(engine="podman", image=toolbox.image, engine_args=[],
                                platform_id="strix-halo", models_dir=root, bundle_id=bundle_id)
                    with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                        builtin = build_server_cmd(**args)
                        self.assertIn("HALOGEN_CK_OVERLAY=none", builtin)
                        self.assertNotIn(mount, builtin)
                        self.assertFalse(any(arg.startswith("HALOGEN_MTP_DEPTH=") for arg in builtin))
                        with self.assertRaisesRegex(ValueError, "Download or repair the Faster MTP head"):
                            build_server_cmd(**args, draft_head="fast")
                        head_file.write_bytes(b"test")
                        with self.assertRaisesRegex(ValueError, "Download or repair the Faster MTP head"):
                            build_server_cmd(**args, draft_head="fast")
                        head_file.write_bytes(b"HGN1")
                        fast = build_server_cmd(**args, draft_head="fast",
                                                greedy_draft_tokens=4, sampled_draft_tokens=6)
                        self.assertIn(mount, fast)
                        self.assertFalse(any(arg.startswith("HALOGEN_CK_OVERLAY=") for arg in fast))
                        self.assertIn("HALOGEN_MTP_DEPTH=4", fast)
                        self.assertIn("HALOGEN_SAMPLED_DEPTH=6", fast)
                        self.assertEqual(any(arg.startswith("HALOGEN_VISION_TOWER=") for arg in fast),
                                         "vision_tower" in bundle)
                        disabled = build_server_cmd(**args, speculation="disabled", draft_head="fast")
                        self.assertIn("HALOGEN_MTP=0", disabled)
                        self.assertNotIn(mount, disabled)
                        with self.assertRaisesRegex(ValueError, "integer from 1 to 7"):
                            build_server_cmd(**args, greedy_draft_tokens=8)
                        head_file.unlink()

    def test_orca_download_pins_both_sources_and_reuses_complete_files(self):
        entry = next(bundle for bundle in load_bundles() if bundle["id"] == ORCA_ID)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, companions = get_download_commands(entry, root)
            self.assertEqual(checkpoint[2:6], [entry["repo"], "Q38FN.hgn", "--revision", entry["revision"]])
            self.assertIn("tokenizer/tokenizer.json", companions)
            self.assertIn(entry["vision_tower"], companions)
            self.assertEqual(companions[2], "peonist-ai/halogen-qwen3.8-flash-next")
            self.assertEqual(companions[companions.index("--revision") + 1],
                             "05ec74b75cd68c4d6486d15825f2fc73b2ffe304")
            bundle = small_bundle(root, entry)
            (root / entry["vision_tower"]).unlink()
            command, = get_download_commands(bundle, root)
            self.assertEqual(command[2:4], [companions[2], entry["vision_tower"]])
            self.assertNotIn("Q38FN.hgn", command)

    def test_orca_launch_uses_validated_defaults_and_preserves_context_override(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        entry = next(bundle for bundle in load_bundles() if bundle["id"] == ORCA_ID)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = small_bundle(root, entry)
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                options = dict(engine="podman", image=toolbox.image, engine_args=[], platform_id="strix-halo",
                               models_dir=root, bundle_id=ORCA_ID)
                command = build_server_cmd(**options)
                for setting in (
                    "HALOGEN_CHECKPOINT=/models/Q38FN.hgn",
                    "HALOGEN_CK_OVERLAY=none",
                    "HALOGEN_VISION_TOWER=/models/qwen38-flash-next-vision.hgn",
                    "HALOGEN_MODEL_ID=Qwen3.8-Flash-Next-Uncensored",
                    "HALOGEN_CTX=262144",
                    "HALOGEN_KV_POOL_POSITIONS=262144",
                    "HALOGEN_KV_SLOTS=1",
                ):
                    self.assertIn(setting, command)
                self.assertFalse(any(arg.startswith(("HALOGEN_NGRAM_TABLE=", "HALOGEN_MTP_HEAD="))
                                     for arg in command))
                overridden = build_server_cmd(**options, context_size=400000)
                self.assertIn("HALOGEN_CTX=400000", overridden)
                self.assertIn("HALOGEN_KV_POOL_POSITIONS=400000", overridden)

    def test_v2_schema_requires_exactly_one_complete_companion(self):
        original = json.loads((ROOT / "ai_toolbox_cockpit/assets/models.json").read_text())
        index = next(i for i, entry in enumerate(original["backends"]["halogen"]["models"])
                     if entry["id"] == "qwen38-flash-next-v2")
        for companion in (None, "missing.hgn", "tokenizer/tokenizer.json", "", True):
            data = copy.deepcopy(original)
            entry = data["backends"]["halogen"]["models"][index]
            if companion is None:
                del entry["ngram_table"]
            else:
                entry["ngram_table"] = companion
            with self.subTest(companion=companion), self.assertRaises(CatalogError):
                ModelCatalog.from_dict(data)
        entry = original["backends"]["halogen"]["models"][index]
        entry["overlay"] = "qwen38-flash-next-w4b.overlay.hgn"
        with self.assertRaisesRegex(CatalogError, "exactly one"):
            ModelCatalog.from_dict(original)

    def test_v2_launch_mounts_table_without_w4b_files_and_blocks_incomplete_table(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        self.assertEqual([entry["id"] for entry in load_bundles() if entry.get("recommended")],
                         ["qwen38-flash-next-v2"])
        for entry in load_bundles():
            if entry["checkpoint"] != "qwen38-flash-next-v2.hgn":
                continue
            with self.subTest(bundle=entry["id"]), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                bundle = small_bundle(root, entry)
                with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                    for engine in ("podman", "docker"):
                        options = dict(engine=engine, image=toolbox.image, engine_args=[],
                                       platform_id="strix-halo", models_dir=root, bundle_id=bundle["id"])
                        command = build_server_cmd(**options)
                        self.assertIn("HALOGEN_CHECKPOINT=/models/qwen38-flash-next-v2.hgn", command)
                        self.assertIn("HALOGEN_NGRAM_TABLE=/models/qwen38-flash-next-ngram.hgn", command)
                        self.assertIn("HALOGEN_CK_OVERLAY=none", command)
                        self.assertNotIn("w4b", " ".join(command))
                        self.assertIn("--network=none", command)
                        mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]
                        self.assertEqual(mounts, [f"{root / item['path']}:/models/{item['path']}:ro"
                                                  for item in bundle["files"]])
                        table = root / bundle["ngram_table"]
                        for content in (b"bad", None):
                            if content is None:
                                table.unlink()
                            else:
                                table.write_bytes(content)
                            with self.assertRaisesRegex(ValueError, "Missing/incomplete.*ngram"):
                                build_server_cmd(**options)
                        table.write_bytes(b"test")

    def test_vision_schema_requires_a_listed_hgn_sidecar(self):
        original = json.loads((ROOT / "ai_toolbox_cockpit/assets/models.json").read_text())
        for tower in ("missing.hgn", "../escape.hgn", "tokenizer/tokenizer.json", "", True):
            data = copy.deepcopy(original)
            data["backends"]["halogen"]["models"][0]["vision_tower"] = tower
            with self.subTest(tower=tower), self.assertRaisesRegex(CatalogError, "vision_tower"):
                ModelCatalog.from_dict(data)

    def test_vision_launch_requires_complete_sidecar_and_text_leaves_it_off(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        for entry in load_bundles():
            with self.subTest(bundle=entry["id"]), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                bundle = small_bundle(root, entry)
                options = dict(engine="podman", image=toolbox.image, engine_args=[],
                               platform_id="strix-halo", models_dir=root, bundle_id=bundle["id"])
                with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                    command = build_server_cmd(**options)
                    tower = bundle.get("vision_tower")
                    if tower:
                        self.assertIn(f"HALOGEN_VISION_TOWER=/models/{tower}", command)
                        for content in (b"", b"par"):
                            (bundle_directory(bundle, root) / tower).write_bytes(content)
                            self.assertEqual(incomplete_files(bundle, root), [next(f for f in bundle["files"] if f["path"] == tower)])
                            with self.assertRaisesRegex(ValueError, "Missing/incomplete.*vision"):
                                build_server_cmd(**options)
                        (bundle_directory(bundle, root) / tower).unlink()
                        with self.assertRaisesRegex(ValueError, "Missing/incomplete.*vision"):
                            build_server_cmd(**options)
                    else:
                        # A sidecar left by a previous vision download must not enable images.
                        (root / "qwen38-flash-next-vision.hgn").write_bytes(b"test")
                        self.assertFalse(any(arg.startswith("HALOGEN_VISION_TOWER=")
                                             for arg in build_server_cmd(**options)))

    def test_directory_creation_persistence_and_invalid_paths(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict("os.environ", {"XDG_CONFIG_HOME": temporary}):
            self.assertEqual(get_models_dir(), Path("~/halogen-models").expanduser().resolve())
            path = Path(temporary) / "new" / "models with spaces"
            self.assertTrue(save_models_dir(str(path)))
            self.assertTrue(path.is_dir())
            self.assertEqual(get_models_dir(), path)
            self.assertFalse(save_models_dir(""))
            bad = Path(temporary) / "file"
            bad.touch()
            self.assertFalse(save_models_dir(str(bad)))
            self.assertEqual(get_models_dir(), path)

    def test_inventory_detects_truncated_sidecar_and_external_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = small_bundle(root / "models")
            self.assertEqual(incomplete_files(bundle, root / "models"), [])
            overlay = root / "models" / bundle["overlay"]
            overlay.write_bytes(b"bad")
            self.assertEqual([item["path"] for item in incomplete_files(bundle, root / "models")], [bundle["overlay"]])
            overlay.unlink()
            outside = root / "outside.hgn"
            outside.write_bytes(b"test")
            overlay.symlink_to(outside)
            self.assertEqual(len(incomplete_files(bundle, root / "models")), 1)

    def test_native_commands_preserve_entrypoint_and_isolate_network_and_mounts(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        profile = load_toolbox_catalog().runtime_profiles[toolbox.runtime_profile]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models with spaces"
            bundle = small_bundle(root)
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                for engine in ("podman", "docker"):
                    command = build_server_cmd(engine=engine, image=toolbox.image,
                                               engine_args=list(profile.engine_args), platform_id="strix-halo",
                                               models_dir=root, bundle_id=bundle["id"], port=9000)
                    self.assertEqual(command[-1], toolbox.image)
                    self.assertIn("--pull=always", command[:command.index(toolbox.image)])
                    self.assertNotIn("--entrypoint", command)
                    self.assertNotIn("-p", command)
                    self.assertIn("--network=none", command)
                    self.assertIn("--cap-drop=NET_ADMIN", command)
                    self.assertIn("--cap-drop=NET_RAW", command)
                    self.assertIn("no-new-privileges", command)
                    self.assertIn("HALOGEN_API_PORT=9000", command)
                    self.assertIn(f"HALOGEN_CK_OVERLAY=/models/{bundle['overlay']}", command)
                    self.assertIn("HALOGEN_TOKENIZER=/models/tokenizer", command)
                    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]
                    self.assertEqual(mounts, [f"{root / item['path']}:/models/{item['path']}:ro"
                                              for item in bundle["files"]])
                    self.assertIn("--ipc=host", command)
                    self.assertIn("memlock=-1:-1", command)
                    self.assertEqual("keep-groups" in command, engine == "podman")
                    self.assertEqual("render" in command, engine == "docker")
                    self.assertNotIn("HALOGEN_DOWNLOAD", " ".join(command))
                    self.assertIn(CONTAINER_NAME, command)

    def test_disk_cache_options_mount_writable_cache_and_set_flags(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = small_bundle(root)
            cache = root / "prompt-cache"
            options = dict(engine="podman", image=toolbox.image, engine_args=[], platform_id="strix-halo",
                           models_dir=root, bundle_id=bundle["id"])
            ro_mounts = [f"{root / item['path']}:/models/{item['path']}:ro" for item in bundle["files"]]
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                def flags(command):
                    return sorted(arg for arg in command if arg.startswith("HALOGEN_CACHE"))

                def mounts(command):
                    return [command[i + 1] for i, arg in enumerate(command) if arg == "-v"]

                off = build_server_cmd(**options)
                self.assertEqual(flags(off), [])
                self.assertEqual(mounts(off), ro_mounts)

                on = build_server_cmd(**options, cache_dir=str(cache))
                self.assertEqual(flags(on), ["HALOGEN_CACHE_DIR=/cache"])
                self.assertEqual(mounts(on), [*ro_mounts, f"{cache}:/cache:rw"])

                self.assertIn("HALOGEN_CACHE_DISK_GIB=128",
                             build_server_cmd(**options, cache_dir=str(cache), cache_disk_gib=128))
                self.assertIn("HALOGEN_CACHE_DISK_GIB=0",
                             build_server_cmd(**options, cache_dir=str(cache), cache_disk_gib=0))
                self.assertIn("HALOGEN_CACHE_PRUNE_OLD=1",
                             build_server_cmd(**options, cache_dir=str(cache), cache_prune_old=True))
                # The size and cleanup flags only mean something with a cache directory to bound.
                self.assertEqual(flags(build_server_cmd(**options, cache_disk_gib=128, cache_prune_old=True)), [])

                for invalid in ({"cache_disk_gib": -1}, {"cache_disk_gib": "8"}, {"cache_disk_gib": 1.5},
                                {"cache_dir": str(root)}, {"cache_dir": f"{root}:cache"}):
                    with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                        build_server_cmd(**{**options, **invalid})

    def test_profile_cannot_override_network_or_add_host_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = small_bundle(root)
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                for args in (["--network=host"], ["--net", "bridge"], ["--privileged"],
                             ["-v", "/:/host"], ["--mount=type=bind,src=/,dst=/host"],
                             ["--device", "/dev/infiniband"], ["--cap-add=NET_ADMIN"],
                             ["--pid=host"], ["--env", "HF_TOKEN=secret"],
                             ["--security-opt", "label=disable"], ["--device"]):
                    for engine in ("podman", "docker"):
                        with self.subTest(args=args, engine=engine), self.assertRaisesRegex(ValueError, "isolation"):
                            build_server_cmd(engine=engine, image="example/image:latest", engine_args=args,
                                             platform_id="strix-halo", models_dir=root, bundle_id=bundle["id"])

    def test_builder_refuses_invalid_settings_and_incomplete_bundles(self):
        toolbox = load_toolbox_catalog().toolboxes[TOOLBOX_ID]
        with tempfile.TemporaryDirectory() as temporary:
            bundle = small_bundle(Path(temporary))
            options = dict(engine="podman", image=toolbox.image, engine_args=[], platform_id="strix-halo",
                           models_dir=Path(temporary), bundle_id=bundle["id"])
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                for invalid in ({"platform_id": "r9700"}, {"engine": "toolbox"}, {"port": 65536},
                                {"context_size": 0}, {"kv_pool_positions": 1}, {"kv_slots": 0},
                                {"prompt_cache": "3"}, {"host": ""}, {"cache_disk_gib": -1}):
                    with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                        build_server_cmd(**{**options, **invalid})
                (Path(temporary) / bundle["overlay"]).unlink()
                with self.assertRaisesRegex(ValueError, "Missing/incomplete.*overlay"):
                    build_server_cmd(**options)

    def test_image_inspection_falls_back_to_docker_without_starting_anything(self):
        image = load_toolbox_catalog().toolboxes[TOOLBOX_ID].image
        def runner(command, **kwargs):
            self.assertEqual(command[1:3], ["image", "inspect"])
            if command[0] == "podman":
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(command, 0, '[{"Created": "2026-09-05"}]')
        result = inspect_local_images((image,), (ContainerEngine.PODMAN, ContainerEngine.DOCKER), runner)
        self.assertEqual(result[image].engine, ContainerEngine.DOCKER)
        self.assertEqual(result[image].created, "2026-09-05")


class HalogenAppTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.temporary = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.stack.enter_context(patch.dict("os.environ", {"XDG_CONFIG_HOME": self.temporary}))
        for target in (
            "ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed",
            "ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update",
            "ai_toolbox_cockpit.app.available_update",
        ):
            self.stack.enter_context(patch(target, return_value=None))
        self.stack.enter_context(patch("ai_toolbox_cockpit.backends.halogen.server.detect_container_engines",
                                      return_value=(ContainerEngine.PODMAN,)))

    async def test_orca_server_refresh_preserves_saved_context_override(self):
        self.assertTrue(save_backend_settings("halogen", {"bundle_id": ORCA_ID, "context": "400000"}))
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            app.query_one("#server-panel-halogen").refresh_model_inventory()
            await pilot.pause()
            self.assertEqual(app.query_one("#halogen-model", SearchableSelect).value, ORCA_ID)
            self.assertEqual(app.query_one("#halogen-context", Input).value, "400000")
            self.assertEqual(app.query_one("#halogen-context", Input).placeholder, "262144")
            self.assertEqual(app.query_one("#halogen-slots", Input).placeholder, "1")

    async def test_qwen4_selects_current_drafter_and_keeps_context_and_method_choices(self):
        self.assertTrue(save_backend_settings("halogen", {"bundle_id": "qwen4-35b-a3b-ht4-vision",
                                                         "context": "2097152"}))
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(150, 55)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            panel = app.query_one("#server-panel-halogen")
            self.assertEqual(panel.query_one("#halogen-model", SearchableSelect).value,
                             "qwen4-35b-a3b-ht4-vision")
            self.assertEqual(panel.query_one("#halogen-draft-head", SearchableSelect).value, "fast")
            self.assertEqual(panel.query_one("#halogen-speculation", SearchableSelect).value, "mtp")
            self.assertEqual(panel.query_one("#halogen-context", Input).value, "2097152")
            self.assertEqual(panel.query_one("#halogen-reasoning", SearchableSelect).value, "auto")
            panel.query_one("#halogen-speculation", SearchableSelect).value = "disabled"
            await pilot.pause()
            panel.refresh_model_inventory()
            await pilot.pause()
            self.assertEqual(panel.query_one("#halogen-speculation", SearchableSelect).value, "disabled")
            self.assertEqual(panel.query_one("#halogen-context", Input).value, "2097152")
            panel.query_one("#halogen-model", SearchableSelect).value = V2_ID
            await pilot.pause()
            self.assertEqual(panel.query_one("#halogen-draft-head", SearchableSelect).value, "builtin")

    async def test_server_image_pull_and_enter_need_no_toolbox_wrapper(self):
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            view = app.query_one(ToolboxesView)
            toolbox = app.toolbox_catalog.toolboxes[TOOLBOX_ID]
            view.selected_toolboxes = {TOOLBOX_ID}
            view.refresh_rows()
            self.assertFalse(app.query_one("#toolbox-enter", Button).disabled)
            with patch.object(view, "notify") as notify, patch("ai_toolbox_cockpit.views.toolboxes.enter_toolbox") as enter:
                view.enter_pressed()
                self.assertIn("Server Mode", notify.call_args.args[0])
                enter.assert_not_called()
            with patch("ai_toolbox_cockpit.views.toolboxes.detect_interactive_backend", return_value=None), \
                 patch("ai_toolbox_cockpit.views.toolboxes.detect_container_engines", return_value=(ContainerEngine.DOCKER,)):
                view.create_update_pressed()
                await pilot.pause()
                message = str(app.screen.query_one("#confirm_message", Label).render())
                self.assertIn(f"docker pull {toolbox.image}", message)
                self.assertNotIn("toolbox create", message)
                await pilot.click("#btn_no")
                await pilot.pause()
                with patch.object(app, "suspend", return_value=nullcontext()), \
                     patch("ai_toolbox_cockpit.views.toolboxes.subprocess.run") as run, \
                     patch("ai_toolbox_cockpit.views.toolboxes.create_toolbox") as create:
                    view._create_update_confirmed(True)
                    run.assert_called_once_with(["docker", "pull", toolbox.image], check=True)
                    create.assert_not_called()

    async def test_server_image_update_and_delete_use_image_store(self):
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            view = app.query_one(ToolboxesView)
            toolbox = app.toolbox_catalog.toolboxes[TOOLBOX_ID]
            view.selected_toolboxes = {TOOLBOX_ID}
            view.server_images = {toolbox.image: LocalImage(toolbox.image, ContainerEngine.DOCKER)}
            view.refresh_rows()
            self.assertFalse(app.query_one("#toolbox-delete", Button).disabled)
            with patch("ai_toolbox_cockpit.views.toolboxes.get_remote_image_date") as remote:
                view.create_update_pressed()
                await pilot.pause()
                self.assertIn("docker pull", str(app.screen.query_one("#confirm_message", Label).render()))
                remote.assert_not_called()
                await pilot.click("#btn_no")
                await pilot.pause()
            view.delete_pressed()
            await pilot.pause()
            self.assertIn("docker image rm", str(app.screen.query_one("#confirm_message", Label).render()))
            await pilot.click("#btn_no")
            await pilot.pause()
            with patch.object(app, "suspend", return_value=nullcontext()), \
                 patch("ai_toolbox_cockpit.views.toolboxes.subprocess.run") as run, \
                 patch("ai_toolbox_cockpit.views.toolboxes.delete_toolbox") as delete:
                view._delete_confirmed(True)
                run.assert_called_once_with(["docker", "image", "rm", toolbox.image], check=True)
                delete.assert_not_called()

    async def test_mixed_batch_pulls_server_and_creates_only_real_toolbox(self):
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            view = app.query_one(ToolboxesView)
            toolbox = app.toolbox_catalog.toolboxes["strix-halo-llama-rocm-10-0"]
            server = app.toolbox_catalog.toolboxes[TOOLBOX_ID]
            view.selected_toolboxes = {toolbox.id, server.id}
            runtime = InteractiveRuntime(InteractiveBackend.TOOLBOX, ContainerEngine.PODMAN)
            with patch("ai_toolbox_cockpit.views.toolboxes.detect_interactive_backend", return_value=runtime), \
                 patch("ai_toolbox_cockpit.views.toolboxes.detect_container_engines", return_value=(ContainerEngine.PODMAN,)):
                view.create_update_pressed()
                await pilot.pause()
                await pilot.click("#btn_no")
                await pilot.pause()
                with patch.object(app, "suspend", return_value=nullcontext()), \
                     patch("ai_toolbox_cockpit.views.toolboxes.subprocess.run") as run, \
                     patch("ai_toolbox_cockpit.views.toolboxes.create_toolbox") as create:
                    view._create_update_confirmed(True)
                    run.assert_called_once_with(["podman", "pull", server.image], check=True)
                    self.assertEqual(create.call_count, 1)
                    self.assertEqual(create.call_args.args[1], toolbox.container_name)

    async def test_download_uses_edited_path_and_refreshes_server(self):
        app = AiToolboxCockpitApp()
        directory = Path(self.temporary) / "new models"
        async with app.run_test(size=(180, 45)) as pilot:
            panel = app.query_one("#model-panel-halogen")
            app.query_one(TabbedContent).active = "tab-models"
            app.query_one("#model-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            app.query_one("#halogen-models-dir", Input).value = str(directory)
            self.assertTrue(await pilot.click("#halogen-download"))
            await pilot.pause()
            await pilot.click("#hf-token-anonymous")
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            self.assertIn(str(directory), message)
            self.assertEqual(app.query_one("#halogen-download-model", SearchableSelect).value,
                             "qwen38-flash-next-v2")
            self.assertIn("qwen38-flash-next-v2.hgn", message)
            self.assertIn("qwen38-flash-next-ngram.hgn", message)
            self.assertNotIn("overlay.hgn", message)
            self.assertIn("tokenizer/tokenizer.json", message)
            self.assertFalse(directory.exists())
            await pilot.click("#btn_no")
            await pilot.pause()
            with patch.object(app, "suspend", return_value=nullcontext()), \
                 patch("ai_toolbox_cockpit.backends.halogen.models.subprocess.run") as run:
                panel._download_confirmed(True)
                self.assertEqual(run.call_args.args[0][-1], str(directory))
            self.assertTrue(directory.is_dir())
            self.assertEqual(app.query_one("#halogen-server-dir", Input).value, str(directory))
            self.assertEqual(get_models_dir(), directory)

    async def test_server_requires_bundle_then_previews_and_suspends(self):
        app = AiToolboxCockpitApp()
        directory = Path(self.temporary) / "models"
        bundle = small_bundle(directory)
        async with app.run_test(size=(180, 45)) as pilot:
            panel = app.query_one("#server-panel-halogen")
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            self.assertEqual(app.query_one("#halogen-model", SearchableSelect).value,
                             "qwen38-flash-next-v2")
            app.query_one("#halogen-server-dir", Input).value = str(directory)
            with patch.object(panel, "notify") as notify:
                panel.start_pressed()
                self.assertIn("Download or repair", notify.call_args.args[0])
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                panel.start_pressed()
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            self.assertIn("HALOGEN_CK_OVERLAY", message)
            self.assertIn("Host API relay: 127.0.0.1:8731", message)
            self.assertIn("--network=none", message)
            await pilot.click("#btn_no")
            await pilot.pause()
            suspended = []
            from contextlib import contextmanager
            @contextmanager
            def suspension():
                suspended.append(True)
                yield
                suspended.pop()
            def run(*args, **kwargs):
                self.assertEqual(suspended, [True])
                self.assertEqual(args[2], CONTAINER_NAME)
                self.assertEqual(kwargs["isolated_api"], ("127.0.0.1", 8731))
            with patch.object(app, "suspend", side_effect=suspension), \
                 patch("ai_toolbox_cockpit.backends.halogen.server.run_foreground_server", side_effect=run) as runner:
                panel._start_confirmed(True)
                runner.assert_called_once()

    async def test_v2_head_download_and_saved_server_controls(self):
        directory = Path(self.temporary) / "models"
        self.assertTrue(save_backend_settings("halogen", {
            "bundle_id": V2_ID, "models_dir": str(directory), "draft_head": "fast",
            "greedy_draft_tokens": "4", "sampled_draft_tokens": "6",
        }))
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(110, 38)) as pilot:
            tabs = app.query_one(TabbedContent)
            tabs.active = "tab-models"
            app.query_one("#model-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            model_panel = app.query_one("#model-panel-halogen")
            button = model_panel.query_one("#halogen-download-fast-head", Button)
            self.assertTrue(button.display)
            self.assertTrue(await pilot.click("#halogen-download-fast-head"))
            await pilot.pause()
            await pilot.click("#hf-token-anonymous")
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            self.assertIn("qwen38-flash-next-drafter-r2-ht4.hgn", message)
            self.assertNotIn("qwen38-flash-next-ngram.hgn", message)
            await pilot.click("#btn_no")
            await pilot.pause()

            tabs.active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            server_panel = app.query_one("#server-panel-halogen")
            server_panel.refresh_model_inventory()
            await pilot.pause()
            head = server_panel.query_one("#halogen-draft-head", SearchableSelect)
            self.assertEqual(head.value, "fast")
            self.assertGreater(server_panel.query_one("#halogen-draft-head-label").region.width, 0)
            self.assertEqual(server_panel.query_one("#halogen-greedy-draft-tokens", Input).value, "4")
            self.assertIn("Download or repair the faster MTP head in Models",
                          str(server_panel.query_one("#halogen-draft-head-status").render()))
            method = server_panel.query_one("#halogen-speculation", SearchableSelect)
            method.value = "disabled"
            await pilot.pause()
            self.assertTrue(head.disabled)
            model = server_panel.query_one("#halogen-model", SearchableSelect)
            model.value = ORCA_ID
            await pilot.pause()
            self.assertFalse(server_panel.query_one("#halogen-speculation-settings").display)
            model.value = f"{V2_ID}-vision"
            method.value = "mtp"
            await pilot.pause()
            self.assertFalse(head.disabled)
            self.assertEqual(head.value, "builtin")

    async def test_disk_cache_controls_round_trip_settings_and_reach_the_command(self):
        directory = Path(self.temporary) / "models"
        bundle = small_bundle(directory)
        cache = Path(self.temporary) / "prompt-cache"
        self.assertTrue(save_backend_settings("halogen", {
            "cache_dir": str(cache), "cache_disk_gib": "128", "cache_prune_old": True,
        }))
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            panel = app.query_one("#server-panel-halogen")
            self.assertTrue(app.query_one("#halogen-cache-disk-enabled", CockpitCheckbox).value)
            self.assertEqual(app.query_one("#halogen-cache-dir", Input).value, str(cache))
            self.assertEqual(app.query_one("#halogen-cache-gib", Input).value, "128")
            self.assertEqual(app.query_one("#halogen-cache-prune", SearchableSelect).value, "remove")
            self.assertFalse(app.query_one("#halogen-cache-gib", Input).disabled)
            app.query_one("#halogen-server-dir", Input).value = str(directory)
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                panel.start_pressed()
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            self.assertIn("HALOGEN_CACHE_DIR=/cache", message)
            self.assertIn("HALOGEN_CACHE_DISK_GIB=128", message)
            self.assertIn("HALOGEN_CACHE_PRUNE_OLD=1", message)
            self.assertIn(f"{cache}:/cache:rw", message)
            self.assertIn("read-write", message)
            await pilot.click("#btn_no")
            await pilot.pause()
            self.assertEqual(panel._pending_settings["cache_dir"], str(cache))
            self.assertEqual(panel._pending_settings["cache_disk_gib"], "128")
            self.assertTrue(panel._pending_settings["cache_prune_old"])
            self.assertTrue(cache.is_dir())

            app.query_one("#halogen-cache-disk-enabled", CockpitCheckbox).value = False
            await pilot.pause()
            self.assertTrue(app.query_one("#halogen-cache-dir", Input).disabled)
            self.assertTrue(app.query_one("#halogen-cache-gib", Input).disabled)
            self.assertTrue(app.query_one("#halogen-cache-prune", SearchableSelect).disabled)
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle):
                panel.start_pressed()
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            self.assertNotIn("HALOGEN_CACHE", message)
            self.assertNotIn("/cache:rw", message)
            self.assertFalse(panel._pending_settings["cache_disk_enabled"])
            self.assertEqual(panel._pending_settings["cache_dir"], str(cache))
            await pilot.click("#btn_no")

    async def test_disk_cache_controls_start_disabled_without_a_directory(self):
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            self.assertFalse(app.query_one("#halogen-cache-disk-enabled", CockpitCheckbox).value)
            self.assertEqual(app.query_one("#halogen-cache-dir", Input).value, "")
            self.assertTrue(app.query_one("#halogen-cache-dir", Input).disabled)
            self.assertTrue(app.query_one("#halogen-cache-gib", Input).disabled)
            self.assertTrue(app.query_one("#halogen-cache-prune", SearchableSelect).disabled)

            app.query_one("#halogen-cache-disk-enabled", CockpitCheckbox).value = True
            await pilot.pause()
            self.assertEqual(app.query_one("#halogen-cache-dir", Input).value, "~/halogen-cache")
            self.assertFalse(app.query_one("#halogen-cache-dir", Input).disabled)
            self.assertFalse(app.query_one("#halogen-cache-gib", Input).disabled)
            self.assertFalse(app.query_one("#halogen-cache-prune", SearchableSelect).disabled)

    async def test_disk_cache_with_a_blank_path_uses_the_default_directory(self):
        directory = Path(self.temporary) / "models"
        bundle = small_bundle(directory)
        default_cache = Path(self.temporary) / "halogen-cache"
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            panel = app.query_one("#server-panel-halogen")
            app.query_one("#halogen-server-dir", Input).value = str(directory)
            app.query_one("#halogen-cache-disk-enabled", CockpitCheckbox).value = True
            await pilot.pause()
            app.query_one("#halogen-cache-dir", Input).value = ""
            await pilot.pause()
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle), \
                 patch.dict(os.environ, {"HOME": self.temporary}):
                panel.start_pressed()
            await pilot.pause()
            message = str(app.screen.query_one("#confirm_message", Label).render())
            self.assertIn("HALOGEN_CACHE_DIR=/cache", message)
            self.assertIn(f"{default_cache}:/cache:rw", message)
            self.assertEqual(panel._pending_settings["cache_dir"], str(default_cache))
            self.assertTrue(default_cache.is_dir())
            await pilot.click("#btn_no")

    async def test_disk_cache_rejects_non_numeric_size_limit(self):
        directory = Path(self.temporary) / "models"
        bundle = small_bundle(directory)
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            app.query_one(TabbedContent).active = "tab-servers"
            app.query_one("#server-backend-select", SearchableSelect).value = "halogen"
            await pilot.pause()
            panel = app.query_one("#server-panel-halogen")
            app.query_one("#halogen-server-dir", Input).value = str(directory)
            app.query_one("#halogen-cache-disk-enabled", CockpitCheckbox).value = True
            app.query_one("#halogen-cache-dir", Input).value = str(Path(self.temporary) / "cache")
            app.query_one("#halogen-cache-gib", Input).value = "lots"
            await pilot.pause()
            with patch("ai_toolbox_cockpit.backends.halogen.runner.get_bundle", return_value=bundle), \
                 patch.object(panel, "notify") as notify:
                panel.start_pressed()
            self.assertIn("whole number of GiB", notify.call_args.args[0])
            self.assertEqual(panel._pending_command, [])

    async def test_halogen_selects_have_visible_labels(self):
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(180, 45)) as pilot:
            for tab, backend, ids in (
                ("tab-servers", "#server-backend-select",
                 ("engine", "image", "model", "prompt-cache", "cache-dir", "cache-gib", "cache-prune")),
                ("tab-models", "#model-backend-select", ("download-model",)),
            ):
                app.query_one(TabbedContent).active = tab
                app.query_one(backend, SearchableSelect).value = "halogen"
                await pilot.pause()
                for control in ids:
                    label = app.query_one(f"#halogen-{control}-label", Label)
                    self.assertTrue(label.visible)
                    self.assertGreater(label.region.width, 0)
