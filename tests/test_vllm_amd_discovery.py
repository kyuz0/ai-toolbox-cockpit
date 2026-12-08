"""Local setup discovery must not open stream devices or change host setup."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_toolbox_cockpit.backends.vllm.amd_discovery import (
    LanAddress, lan_addresses, prepared_rank, usb4_layout,
)


def link(root, name, indices):
    service = root/'kernel/config/thunderbolt/stream'/name
    service.mkdir(parents=True)
    target = root/'devices'/name.rsplit('.', 1)[0]/name
    target.mkdir(parents=True)
    driver = root/'drivers/thunderbolt_stream'
    driver.mkdir(parents=True, exist_ok=True)
    (target/'driver').symlink_to(driver)
    bus = root/'bus/thunderbolt/devices'
    bus.mkdir(parents=True, exist_ok=True)
    (bus/name).symlink_to(target)
    for number, index in enumerate(indices):
        stream = service/f'data{number}'
        stream.mkdir()
        for key, value in {'index': index, 'in_hopid': 8+number, 'out_hopid': 8+number}.items():
            (stream/key).write_text(str(value))
    return service


def test_two_physical_links_have_four_streams_without_opening_devices(tmp_path):
    link(tmp_path, '0-2.0', (0, 1))
    link(tmp_path, '1-2.0', (2, 3))
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        assert not str(path).startswith('/dev/tbstream'), 'must not open streams'
        return original_open(path, *args, **kwargs)
    with patch('ai_toolbox_cockpit.backends.vllm.amd_discovery._device_available', return_value=True), patch.object(Path, 'open', guarded_open):
        layout, note = usb4_layout(tmp_path)
    assert len(layout) == 4
    assert {row['device'] for row in layout.values()} == {f'/dev/tbstream{i}' for i in range(4)}
    assert '2 links' in note


@pytest.mark.parametrize('second,indices,available', [
    ('0-2.1', (2, 3), True),  # another service on the same cable
    ('1-2.0', (0, 1), True),  # duplicate devices
    ('1-2.0', (2, 3), False), # inaccessible devices
])
def test_ambiguous_or_unavailable_streams_are_not_autofilled(tmp_path, second, indices, available):
    link(tmp_path, '0-2.0', (0, 1))
    link(tmp_path, second, indices)
    with patch('ai_toolbox_cockpit.backends.vllm.amd_discovery._device_available', return_value=available):
        layout, note = usb4_layout(tmp_path)
    assert layout is None
    assert note


def test_missing_stream_setup_has_actionable_help(tmp_path):
    layout, note = usb4_layout(tmp_path)
    assert layout is None
    assert 'host setup' in note


def test_lan_returns_all_physical_ethernet_choices_without_guessing(tmp_path):
    rows = []
    for name, address in [('eth0', '192.0.2.10'), ('eth1', '192.0.2.11'), ('wlan0', '192.0.2.12'), ('tailscale0', '100.64.0.1')]:
        node = tmp_path/'class/net'/name
        node.mkdir(parents=True)
        if name != 'tailscale0':
            (node/'device').mkdir()
        if name == 'wlan0':
            (node/'wireless').mkdir()
        rows.append({'ifname': name, 'addr_info': [{'local': address, 'scope': 'global'}]})
    with patch('subprocess.check_output', return_value=json.dumps(rows)):
        assert lan_addresses(tmp_path) == (LanAddress('eth0', '192.0.2.10'), LanAddress('eth1', '192.0.2.11'))


def test_prepared_role_uses_manifest_not_directory_name(tmp_path):
    (tmp_path/'vllm-amd-storage.json').write_text('{"rank":1}')
    assert prepared_rank({'prepared': str(tmp_path)}) == 1
    (tmp_path/'vllm-amd-storage.json').write_text('{"rank":true}')
    assert prepared_rank({'prepared': str(tmp_path)}) is None
