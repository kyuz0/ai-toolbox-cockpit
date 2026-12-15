import asyncio
from unittest.mock import patch

import pytest
from textual.widgets import TabbedContent, TextArea

from ai_toolbox_cockpit.app import AiToolboxCockpitApp
from ai_toolbox_cockpit.runtime.container_args import parse_container_args


@pytest.mark.parametrize('text', ['-v', '-e --volume', '--name other', 'image', '-v "bad', '--env='])
def test_reject_invalid_run_options(text):
    with pytest.raises(ValueError):
        parse_container_args(text)


def test_saved_options_shared_across_servers():
    async def exercise():
        app = AiToolboxCockpitApp()
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one(TabbedContent).active = 'tab-servers'
            await pilot.pause()
            assert app.query_one('#edit-container-args').region.right <= app.size.width
            await pilot.click('#edit-container-args')
            text = '-v "/my certs/root.pem:/ca.pem:ro"\n-e SSL_CERT_FILE=/ca.pem'
            app.screen.query_one(TextArea).text = text
            await pilot.click('#save-container-args')
            await pilot.pause()
            for engine, backend in [('podman', 'vllm'), ('docker', 'llama_cpp')]:
                cmd = [engine, 'run', '--rm', 'image', 'serve', '--port', '8000']
                app.query_one('#server-panel-' + backend).apply_container_args(cmd)
                assert cmd == [engine, 'run', '-v', '/my certs/root.pem:/ca.pem:ro',
                               '-e', 'SSL_CERT_FILE=/ca.pem', '--rm', 'image', 'serve', '--port', '8000']
            await pilot.click('#edit-container-args')
            assert app.screen.query_one(TextArea).text == text
            app.screen.query_one(TextArea).text = ''
            await pilot.click('#save-container-args')
            await pilot.pause()
            cmd = ['docker', 'run', 'image']
            app.query_one('#server-panel-vllm').apply_container_args(cmd)
            assert cmd == ['docker', 'run', 'image']

    with (patch('ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed'),
          patch.object(AiToolboxCockpitApp, 'check_application_update', return_value=None),
          patch('ai_toolbox_cockpit.app.available_update', return_value=None)):
        asyncio.run(exercise())
