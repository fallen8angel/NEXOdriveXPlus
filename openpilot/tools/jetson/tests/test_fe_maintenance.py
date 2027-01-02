"""Offline kit routing and proof boundaries. Never open a device."""
import hashlib
import io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from openpilot.tools.nexo_usb import fe_check, fe_maintenance as station


def test_kit_pin_and_independent_entry(tmp_path, monkeypatch):
  assert station.SOURCE == fe_check.BOOT_COMMIT
  archive = io.BytesIO()
  with zipfile.ZipFile(archive, 'w') as base:
    base.writestr('LICENSE.jetlink', b'license')
    base.writestr('__main__.py', b'raise SystemExit(77)')
  data = archive.getvalue()
  with pytest.raises(ValueError, match='SHA-256'):
    station.package(data)
  monkeypatch.setattr(station, 'KIT', hashlib.sha256(data).hexdigest())
  kit = tmp_path/'offline.pyz'
  kit.write_bytes(station.package(data))
  assert station.package(data) == kit.read_bytes()
  with zipfile.ZipFile(kit) as result:
    assert result.read('LICENSE.jetlink') == b'license'
  assert b'--verify-readonly' in subprocess.check_output([sys.executable, '-ISB', kit, '--help'], cwd=tmp_path)
  for flags in ([], ['--register', '--check'], ['--register', '--self-test'], ['--verify-readonly', '--register']):
    assert subprocess.run([sys.executable, '-ISB', kit, *flags], cwd=tmp_path, capture_output=True).returncode == 2


@pytest.mark.parametrize('uid', [None, True, 0, 999, 65534, '1001'])
def test_no_inferred_uid(uid):
  with pytest.raises(ValueError):
    station.fingerprints(None, uid)


@pytest.mark.parametrize('fault', ['none', 'check', 'register', 'missing', 'rw', 'superblock', 'changed', 'contents', 'collision'])
def test_separate_registration_and_cold_readback(monkeypatch, fault):
  mounts = [Path('/first'), Path('/second')]
  calls = []
  expected = dict(comma='a'*64, jetson='b'*64)
  monkeypatch.setattr(station, 'fingerprints', lambda *_: expected)

  def inventory(_):
    lines = []
    for i, path in enumerate(mounts):
      mode = 'rw' if fault == 'rw' and i == 1 else 'ro'
      fs = 'rw' if fault == 'superblock' and i == 0 else 'ro'
      entry = i+42 + int(bool(calls) and fault == 'changed')
      lines.append(f'{entry} 9 8:{i} / {path} {mode},nodev - ext4 /dev/sda{i+1} {fs}')
    return '\n'.join(lines)

  def maintain(a, b, uid, *, apply):
    assert [a, b] == mounts and uid == 1001
    calls.append(apply)
    rows = {k: dict(present=True, sha256=v) for k, v in expected.items()}
    if fault == 'contents':
      rows['jetson']['sha256'] = expected['comma']
    if fault in ('missing', 'check'):
      rows['comma']['present'] = False
    return dict(roots=rows, registration_verified=all(row['present'] for row in rows.values()))

  monkeypatch.setattr(Path, 'read_text', inventory)
  def run():
    return station.maintenance(SimpleNamespace(pair=None, maintain=maintain), mounts, 1001,
                               verify=fault not in ('register', 'check'), register=fault in ('register', 'collision'))
  if fault in ('none', 'check', 'register'):
    report = run()
    assert report['registration_verified'] == (fault != 'check')
    assert report['readonly_verified'] == (fault == 'none')
    assert not any(report[k] for k in ('boot_verified', 'roundtrip_verified', 'gpu_verified', 'driving_approved'))
    assert calls == [fault == 'register']
  else:
    with pytest.raises((ValueError, RuntimeError)):
      run()
    assert calls == ([] if fault in ('rw', 'superblock', 'collision') else [False])
