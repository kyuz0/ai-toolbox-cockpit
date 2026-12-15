"""User-supplied Docker/Podman options shared by Server Mode panels."""

import shlex

from ai_toolbox_cockpit.settings import get_setting


SETTING = 'extra_container_args'
# Accept only options with a known arity. A positional argument could replace
# the selected image, or consume one of Cockpit's lifecycle flags as a value.
VALUE_OPTIONS = {'-v', '--volume', '--mount', '-e', '--env', '--env-file',
                 '--add-host', '--dns', '--shm-size', '--ulimit'}


def parse_container_args(text: str) -> list[str]:
    if not isinstance(text, str) or '\0' in text:
        raise ValueError('Invalid extra container arguments.')
    tokens = shlex.split(text)
    remaining = iter(tokens)
    for token in remaining:
        option, equals, value = token.partition('=')
        if option not in VALUE_OPTIONS:
            raise ValueError(f'Unsupported container option: {option}')
        if not equals:
            value = next(remaining, '')
        if not value or value.startswith('-'):
            raise ValueError(f'Provide a value for {option}.')
    return tokens


def apply_container_args(command: list[str]) -> None:
    """Update the launch plan before preview, copying or execution."""
    command[2:2] = parse_container_args(get_setting(SETTING, ''))
