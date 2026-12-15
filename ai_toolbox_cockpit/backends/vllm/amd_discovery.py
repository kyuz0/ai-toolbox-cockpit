"""Read local LAN/USB4 configuration without opening streams or changing hosts."""
from dataclasses import dataclass
import ipaddress
import json
from pathlib import Path
import re
import stat
import os
import subprocess


@dataclass(frozen=True)
class LanAddress:
    interface: str
    address: str

    @property
    def value(self) -> str:
        return f"{self.interface}|{self.address}"


@dataclass(frozen=True)
class LocalSetup:
    addresses: tuple[LanAddress, ...]
    layout: dict | None
    usb_note: str
    lan_note: str = ""


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def lan_addresses(sysfs: Path = Path('/sys')) -> tuple[LanAddress, ...]:
    rows = json.loads(subprocess.check_output(
        ['ip', '-j', '-4', 'address', 'show', 'up', 'scope', 'global'],
        text=True, timeout=3, stderr=subprocess.PIPE,
    ))
    result = set()
    for row in rows:
        name = row.get('ifname', '')
        if row.get('operstate') == 'DOWN' or 'NO-CARRIER' in row.get('flags', []):
            continue
        node = sysfs/'class/net'/name
        if (not name or not (node/'device').exists() or (node/'wireless').exists()
                or (node/'device/driver').resolve().name == 'thunderbolt-net'):
            continue
        for item in row.get('addr_info', []):
            try:
                address = ipaddress.IPv4Address(item['local'])
            except (KeyError, ValueError):
                continue
            if item.get('scope') == 'global' and not (
                address.is_loopback or address.is_unspecified or address.is_multicast
            ):
                result.add((name, str(address)))
    return tuple(LanAddress(*item) for item in sorted(result))


def _device_available(path: Path) -> bool:
    try:
        return stat.S_ISCHR(path.stat().st_mode) and os.access(path, os.R_OK | os.W_OK)
    except OSError:
        return False


def usb4_layout(sysfs: Path = Path('/sys'), dev: Path = Path('/dev')) -> tuple[dict | None, str]:
    root = sysfs/'kernel/config/thunderbolt/stream'
    try:
        services = sorted(root.iterdir())
    except OSError:
        return None, 'USB4 streams not found. Connect both cables and complete the USB4 host setup on both computers.'
    selected = {}
    physical_links = set()
    unavailable = False
    for service in services:
        match = re.fullmatch(r'(\d+)-([0-9a-fA-F]+)\.\d+', service.name)
        if not match:
            continue
        device = sysfs/'bus/thunderbolt/devices'/service.name
        if not device.exists() or (device/'driver').resolve().name != 'thunderbolt_stream':
            continue
        parent = device.resolve().parent
        if parent.name != service.name.rsplit('.', 1)[0]:
            continue
        # Multiple services or downstream routes on one cable are not two cables.
        physical = (int(match[1]), int(match[2], 16) & 0xff)
        rows = {}
        for number in (0, 1):
            stream = service/f'data{number}'
            try:
                index = int(_read(stream/'index'))
                hops = (int(_read(stream/'in_hopid')), int(_read(stream/'out_hopid')))
            except ValueError:
                unavailable = True
                continue
            node = dev/f'tbstream{index}'
            if index < 0 or min(hops) <= 0 or not _device_available(node):
                unavailable = True
                continue
            rows[f'{service.name}/data{number}'] = {'device': str(node), 'openable': True}
        if len(rows) != 2:
            continue
        if physical in physical_links:
            return None, 'Several USB4 services share a cable. Select an explicit layout in Connection details.'
        physical_links.add(physical)
        selected.update(rows)
    if len(physical_links) != 2 or len(selected) != 4:
        if len(physical_links) > 2:
            return None, 'More than two USB4 links found. Select the intended pair with a layout in Connection details.'
        if unavailable:
            return None, 'USB4 streams are incomplete or inaccessible. Check both cables and host-setup permissions, then detect again.'
        return None, 'Two USB4 links are required. Connect both cables and complete the host setup on both computers.'
    if len({row['device'] for row in selected.values()}) != 4:
        return None, 'USB4 links do not identify four distinct devices. Check the host setup, then detect again.'
    return selected, 'Local USB4: 2 links, 4 accessible streams detected.'


def discover_local_setup() -> LocalSetup:
    note = ''
    try:
        addresses = lan_addresses()
    except (OSError, ValueError, subprocess.SubprocessError):
        addresses = ()
        note = 'LAN discovery failed. Enter this computer’s LAN address and interface in Connection details.'
    layout, usb_note = usb4_layout()
    if not addresses and not note:
        note = 'No active Ethernet IPv4 address found. Check the LAN connection or enter it in Connection details.'
    return LocalSetup(addresses, layout, usb_note, note)


def prepared_rank(paths: dict) -> int | None:
    directory = paths.get('prepared', '')
    if not directory:
        return None
    root = Path(directory).expanduser()
    for name in ('vllm-amd-storage.json', 'vllm-amd-pair-preparation.json', 'vllm-amd-reap-preparation.json', 'strix_shard.json'):
        try:
            value = json.loads((root/name).read_text()).get('rank')
        except (OSError, ValueError, AttributeError):
            continue
        if type(value) is int and value in (0, 1):
            return value
    return None
