from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static, TextArea

from ai_toolbox_cockpit.runtime.container_args import SETTING, VALUE_OPTIONS, parse_container_args
from ai_toolbox_cockpit.settings import get_setting, set_setting


class ContainerArgsModal(ModalScreen):
    BINDINGS = [('escape', 'dismiss', 'Cancel')]
    DEFAULT_CSS = '''
    ContainerArgsModal { align: center middle; background: rgba(0,0,0,0.7); }
    ContainerArgsModal Vertical {
        width: 90%; max-width: 90; height: auto; max-height: 95%; overflow-y: auto;
        border: solid #f2b544; background: #25292e; padding: 1 2;
    }
    ContainerArgsModal TextArea { height: 7; margin: 1 0; }
    ContainerArgsModal Horizontal { height: auto; align: center middle; }
    '''

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label('Extra container arguments')
            yield Static('Applies to Docker and Podman servers except Halogen. '
                         'Use absolute paths and quote spaces. Values are saved and shown in previews. '
                         'For secrets, use --env-file with a file path.')
            yield Static('Supported: ' + ', '.join(sorted(VALUE_OPTIONS)))
            saved = get_setting(SETTING, '')
            yield TextArea(saved if isinstance(saved, str) else '', id='container-args')
            with Horizontal():
                yield Button('Save', id='save-container-args', variant='primary')
                yield Button('Cancel', id='cancel-container-args')

    @on(Button.Pressed, '#cancel-container-args')
    def cancel(self) -> None:
        self.dismiss()

    @on(Button.Pressed, '#save-container-args')
    def save(self) -> None:
        text = self.query_one(TextArea).text.strip()
        try:
            parse_container_args(text)
        except ValueError as error:
            self.notify(str(error), severity='error')
            return
        if not set_setting(SETTING, text):
            self.notify('Could not save extra container arguments.', severity='error')
            return
        self.dismiss()
