import unittest
from pathlib import Path
from unittest.mock import patch

from textual.app import App, ComposeResult
from textual.widgets import Input

from ai_toolbox_cockpit.backends.gufo.model_manager import get_model, get_download_commands, model_size
from ai_toolbox_cockpit.backends.gufo.server import GufoServerPanel
from ai_toolbox_cockpit.backends.gufo.server_runner import build_server_cmd
from ai_toolbox_cockpit.catalog import load_toolbox_catalog
from ai_toolbox_cockpit.widgets import SearchableSelect

MODEL = 'gufo-deepseek-v41-flash-1017-ud-iq2xxs-dspark'

def resolved(model):
    root=Path('/models')/model['directory']
    return {'targets':{f['path']:root/f['path'] for f in model['files']},
            'model':root/model['model_path'], 'sidecar':root/model.get('speculation',{}).get('path','draft.gguf'),
            'vision':root/model.get('vision',{}).get('path','mmproj.gguf')}

class DeepSeek41ProfileTests(unittest.TestCase):
    def test_exact_recommended_bundle_and_qualified_defaults(self):
        model=get_model(MODEL)
        self.assertEqual(model_size(model,include_vision=True),306370714523)
        self.assertEqual(len(model['files']),6)
        self.assertEqual(model['revision'],'dfcee0ec8d6b874c6663eca0fc55d90ab32534c8')
        self.assertEqual(model['speculation']['revision'],'ba58445f0818edfc69e680390bc9b4873af8a621')
        self.assertEqual(model['context_size'],1048576)
        self.assertEqual(model['tested_input_tokens'],1048320)
        self.assertTrue(model['default_vision'])
        self.assertNotIn('draft_tokens',model['speculation'])
        commands=get_download_commands(model,Path('/models'),include_vision=True)
        self.assertEqual(len(commands),2)
        self.assertTrue(any('mmproj-BF16.gguf' in c for c in commands))
        self.assertTrue(any(model['speculation']['path'] in c for c in commands))

    def test_native_dspark_vision_and_larger_explicit_context(self):
        model=get_model(MODEL)
        toolbox=load_toolbox_catalog().toolboxes['strix-halo-gufo-rocm-10-0']
        with patch('ai_toolbox_cockpit.backends.gufo.server_runner.resolved_files',return_value=resolved(model)):
            for context in (None,2097152):
                for vision in (False,True):
                    command=build_server_cmd(engine='podman',image=toolbox.image,
                        engine_args=['--device','/dev/kfd','--device','/dev/dri','--group-add','render'],
                        platform_id='strix-halo',model_id=MODEL,speculation_mode='dspark',
                        context_size=context,vision_enabled=vision)
                    self.assertIn(model['image_pin']['image'],command)
                    self.assertEqual(command[command.index('--context')+1],str(context or 1048576))
                    self.assertEqual(command[command.index('--max-tokens')+1],'-1')
                    self.assertIn('--dspark-model',command)
                    self.assertNotIn('--draft-tokens',command)
                    self.assertEqual('--mmproj' in command,vision)
                    self.assertEqual(command[command.index('--reasoning-effort')+1],'high')
                    self.assertEqual(command[command.index('--temperature')+1],'1.0')

class DeepSeek41PanelTests(unittest.IsolatedAsyncioTestCase):
    async def test_defaults_and_explicit_overrides_survive_refresh_and_reload(self):
        class PanelApp(App):
            active_platform_id='strix-halo'
            toolbox_catalog=load_toolbox_catalog()
            def compose(self) -> ComposeResult:
                yield GufoServerPanel(id='panel')
        for saved in ({},{'model_id':MODEL,'context':'2097152','vision_model_id':MODEL,'vision_enabled':False}):
            with patch('ai_toolbox_cockpit.backends.gufo.server.get_backend_settings',return_value=saved), \
                 patch('ai_toolbox_cockpit.backends.gufo.server.detect_container_engines',return_value=[]), \
                 patch('ai_toolbox_cockpit.backends.gufo.server.resolved_files',side_effect=resolved):
                app=PanelApp()
                async with app.run_test(size=(160,60)) as pilot:
                    app.query_one('#gufo-model',SearchableSelect).value=MODEL
                    await pilot.pause()
                    panel=app.query_one('#panel',GufoServerPanel)
                    context=app.query_one('#gufo-context',Input)
                    vision=app.query_one('#gufo-vision',SearchableSelect)
                    self.assertEqual(context.value,saved.get('context','1048576'))
                    self.assertEqual(vision.value,'off' if saved else 'on')
                    self.assertEqual(app.query_one('#gufo-speculation',SearchableSelect).value,'dspark')
                    self.assertFalse(app.query_one('#gufo-draft-row').display)
                    context.value='2097152'
                    vision.value='off'
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    self.assertEqual(context.value,'2097152')
                    self.assertEqual(vision.value,'off')
