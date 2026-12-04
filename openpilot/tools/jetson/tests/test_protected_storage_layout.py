import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import protected_install as install
from openpilot.selfdrive.carrot.server.services import jetson_hud_updater as updater

V2 = {'format': 2, 'layout': 'carrot-r2-sd-nvme'}
V1 = {'format': 1, 'root': '/dev/mmcblk0p1', 'data': '/dev/mmcblk0p17', 'setup': '/dev/mmcblk0p16'}
APP_UUID = 'd3fb8cf2-60ea-44b1-bec1-63a7417719cf'


def topology(disk='nvme1n2'):
  devs = [{'type': 'disk', 'kname': disk, 'size': 512_000_000_000, 'partuuid': None, 'maj:min': '259:0'}]
  for n, label, fs in [(1, None, 'ext4'), (10, None, 'vfat'), (16, 'CARROTSETUP', 'vfat'), (17, 'CARROTDATA', 'ext4')]:
    devs.append({'kname': f'{disk}p{n}', 'pkname': disk, 'type': 'part', 'maj:min': f'259:{n}',
                 'partuuid': APP_UUID if n == 1 else f'35400011-0000-0000-0001-{n:012d}',
                 'fstype': fs, 'ro': n == 1, 'label': label})
  mounts = [{'target': path, 'maj:min': number, 'fsroot': fsroot, 'fstype': 'ext4', 'options': options}
            for path, number, fsroot, options in [('/', '259:1', '/', 'ro'), ('/run/carrot-data', '259:17', '/', 'rw'),
                                                  ('/opt/carrot-jetlink', '259:17', '/runtime', 'rw')]]
  return mounts, devs


def kernel_number(path):
  return '259:' + path.name.rsplit('p', 1)[1]


@pytest.mark.parametrize('disk,marker,medium', [('mmcblk0', V1, 'microSD'), ('mmcblk2', V2, 'microSD'), ('nvme1n2', V2, 'NVMe SSD')])
def test_supported_storage(monkeypatch, disk, marker, medium):
  monkeypatch.setattr(install, 'block_number', kernel_number)
  result = install.protected_layout(marker, *topology(disk))
  assert result['medium'] == medium and result['format'] == marker['format'] and result['app_read_only']
  assert result['partitions']['setup'] == f'/dev/{disk}p16'


@pytest.mark.parametrize('change', ['writable_app', 'unprotected_app', 'wrong_root', 'wrong_app_uuid', 'other_data',
                                    'readonly_data', 'readonly_bind', 'base_bind', 'wrong_bind', 'wrong_setup',
                                    'wrong_parent', 'wrong_device', 'duplicate_app', 'duplicate_data', 'unsupported', 'legacy_nvme'])
def test_unsafe_disk_rejected(monkeypatch, change):
  mounts, devs = topology()
  marker = V2
  identity = kernel_number
  if change == 'writable_app': mounts[0]['options'] = 'rw'
  if change == 'unprotected_app': devs[1]['ro'] = False
  if change == 'wrong_root': mounts[0]['maj:min'] = '259:17'
  if change == 'wrong_app_uuid': devs[1]['partuuid'] = 'aaaaaaaa-0000-0000-0000-000000000000'
  if change == 'other_data': mounts[1]['maj:min'] = '8:17'
  if change == 'readonly_data': devs[-1]['ro'] = True
  if change == 'readonly_bind': mounts[2]['options'] = 'ro'
  if change == 'base_bind': mounts[2]['fsroot'] = '/'
  if change == 'wrong_bind': mounts[2]['maj:min'] = '8:17'
  if change == 'wrong_setup': devs[3]['label'] = 'OTHER'
  if change == 'wrong_parent': devs[-1]['pkname'] = 'mmcblk0'
  if change == 'wrong_device': identity = lambda _: '8:1'
  if change.startswith('duplicate_'):
    devs.append({**devs[1 if change == 'duplicate_app' else -1], 'kname': 'sda1', 'pkname': 'sda', 'maj:min': '8:1'})
  if change == 'unsupported': marker = {'format': True}
  if change == 'legacy_nvme': marker = V1
  monkeypatch.setattr(install, 'block_number', identity)
  with pytest.raises(ValueError):
    install.protected_layout(marker, mounts, devs)


@pytest.mark.parametrize('efi', ['unmounted', 'mounted', 'wrong_disk', 'writable'])
def test_guard_and_readonly_status(tmp_path, monkeypatch, efi):
  root = tmp_path / 'runtime'
  root.mkdir()
  monkeypatch.setattr(install, 'DATA', tmp_path)
  monkeypatch.setattr(install, 'ROOT', root)
  for name, data in [('STORAGE_CONFIG', V2), ('STORAGE_STATE', {'state': 'protected', 'system_read_only': True})]:
    path = tmp_path / name
    path.write_text(json.dumps(data))
    monkeypatch.setattr(install, name, path)
  (root / 'protected-runtime.json').write_text('{"format":1}')
  monkeypatch.setattr(os, 'geteuid', lambda: 0)
  monkeypatch.setattr(os, 'uname', lambda: SimpleNamespace(machine='aarch64'))
  mounts, devs = topology()
  view = dict(zip([Path('/'), tmp_path, root], mounts))
  efi_path = Path('/boot/efi')
  monkeypatch.setattr(Path, 'is_mount', lambda path: path == efi_path and efi != 'unmounted')
  view[efi_path] = {'maj:min': '8:10' if efi == 'wrong_disk' else '259:10', 'fsroot': '/',
                    'fstype': 'vfat', 'options': 'rw' if efi == 'writable' else 'ro'}
  monkeypatch.setattr(install, 'mounted_at', view.__getitem__)
  monkeypatch.setattr(install, 'block_number', kernel_number)
  monkeypatch.setattr(install, 'run', lambda *args: json.dumps({'blockdevices': devs}) if args[0] == 'lsblk' else '36.4.7-test')
  result = install.storage_status()
  if efi in ('wrong_disk', 'writable'):
    assert not result['verified'] and 'EFI mount' in result['error']
    return
  assert result['verified'], result
  assert result['data_total_bytes'] >= result['data_free_bytes'] > 0
  (root / 'cache').symlink_to(tmp_path)
  result = install.storage_status()
  assert not result['verified'] and 'escapes DATA' in result['error']


def test_direct_block_device_rejects_links(tmp_path):
  target = tmp_path / 'devnode'
  target.symlink_to('/dev/null')
  with pytest.raises(ValueError, match='direct block'):
    install.block_number(target)


def test_storage_failure_has_own_code_and_guidance():
  code, advice, retry = updater.classify_failure('transferring', ValueError('PROTECTED_STORAGE: Duplicate app PARTUUID'))
  assert code == 'PROTECTED_STORAGE' and 'DATA' in advice and not retry
  assert updater.export_update_diagnostic({'stage': 'failed', 'failure_code': code})['failure_code'] == code
