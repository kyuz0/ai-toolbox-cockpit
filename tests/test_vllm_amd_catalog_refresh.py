"""The supported catalogue refresh retains the native checkpoint mapping."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ai_toolbox_cockpit.catalog.loader import load_model_catalog, load_toolbox_catalog


class NativeCatalogRefreshTests(unittest.TestCase):
    def test_refresh_retains_exact_native_record_and_resolvable_toolbox_mapping(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fixtures = {'llama.json': '[]', 'ds4.json': '{"models":[],"repo":"example/model"}',
                        'vllm.py': 'MODEL_TABLE = {}', 'comfy.py': 'MODEL_FAMILIES = []'}
            for name, content in fixtures.items():
                (directory/name).write_text(content)
            output = directory/'models.json'
            subprocess.run([sys.executable, str(root/'scripts/import_source_catalogs.py'),
                            '--llama-models', str(directory/'llama.json'),
                            '--ds4-models', str(directory/'ds4.json'),
                            '--vllm-models', str(directory/'vllm.py'),
                            '--comfy-manager', str(directory/'comfy.py'),
                            '--comfy-workflows', str(directory), '--output', str(output)], check=True)
            generated = json.loads(output.read_text())['backends']['vllm']['models']
            native = [entry for entry in load_model_catalog().backends['vllm'].entries
                      if 'strix-vllm-amd-usb4' in entry.get('toolbox_ids', [])]
            assert generated == native
            assert {entry['id'] for entry in generated} == {
                'vllm-amd-deepseek41-flash1214-native', 'vllm-amd-deepseek41-flash1017-native', 'vllm-amd-glm53-reap25-mlx4',
                'vllm-amd-glm53-reap25-dspark-bf16', 'vllm-amd-qwen38-flash-next-fp8', 'vllm-amd-glm53-flash-nvfp4'}
            ids = {entry['id'] for entry in generated}
            toolbox = load_toolbox_catalog().toolboxes['strix-vllm-amd-usb4']
            assert set(toolbox.backend_config['supported_model_ids']) <= ids
