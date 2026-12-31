"""Offline only. Never mount, manage a system service or connect to a device."""
import hmac
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tarfile
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from openpilot.tools.jetson.transport import ffs
from openpilot.tools.nexo_usb import agnos_image, agnos_owner, level5


def test_detached_assets_are_isolated_and_reproducible(tmp_path):
  overlay = tmp_path / 'new.tar'
  names = agnos_image.build(overlay)
  with pytest.raises(FileExistsError):
    agnos_image.build(overlay)
  assert len(names) == 5 and not any('set_adb' in n or n.startswith('/') or '..' in n for n in names)
  with tarfile.open(overlay) as tf:
    assert all(m.isfile() and m.uid == 0 and m.mode == 0o644 for m in tf)
    assert tf.extractfile('etc/nexo-fe-bench/detached').read() == b'NEXO FE detached bench\n'
    app = tf.extractfile('usr/lib/nexo-fe-bench/owner.pyz').read()
    assert app == agnos_image.archive()
    order = tf.extractfile('etc/systemd/system/adbd.service.d/90-nexo-fe-bench.conf').read().decode()
    unit = tf.extractfile('etc/systemd/system/nexo-fe-bulk.service').read().decode()
    assert 'Wants=nexo-fe-bulk.service' in order and 'After=nexo-fe-bulk.service' in order and 'Requires=' not in order
    assert 'Type=notify' in unit and 'Before=adbd.service' in unit and 'Restart=no' in unit
    assert 'PrivateMounts' not in unit and '/data/openpilot' not in unit and 'ExecStart=/usr/bin/python3 -I -S -B' in unit
  with zipfile.ZipFile(io.BytesIO(app)) as z:
    assert not z.testzip()
    data = {}
    exec(z.read('openpilot/tools/jetson/transport/ffs.py'), data)
    assert data['build_descriptors']() == ffs.build_descriptors()
    assert data['build_strings']('NEXO FE AI bench') == ffs.build_strings('NEXO FE AI bench')
  file = tmp_path / 'boot.pyz'
  file.write_bytes(app)
  # No imports from checkout, user site, PYTHONPATH or an activated venv.
  (tmp_path / 'openpilot.py').write_text("raise RuntimeError('unsafe import')")
  r = subprocess.run([sys.executable, '-I', '-S', '-B', str(file)], env={'PYTHONPATH': str(tmp_path)},
                     cwd=tmp_path, capture_output=True, timeout=10)
  assert r.returncode != 0 and b'NOTIFY_SOCKET' in r.stderr and b'unsafe import' not in r.stderr


def test_notification_releases_only_startup_barrier(tmp_path):
  path = str(tmp_path / 'notify')
  with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
    receiver.bind(path)
    receiver.settimeout(1)
    agnos_owner.ready(path)
    assert receiver.recv(200).startswith(b'READY=1\nSTATUS=Holding AI ep0')


@pytest.mark.parametrize('mode', ['match', 'wrong_slot', 'wrong_profile', 'stale_mount', 'other_ep0', 'untrusted', 'gone', 'symlink',
                                  'withdrawn', 'replaced', 'ep0_replaced', 'mount_float', 'ep0_float', 'overmount'])
def test_host_mapping_correlation(tmp_path, monkeypatch, mode):
  run, mount = tmp_path / 'run', tmp_path / 'ffs'
  run.mkdir(mode=0o755)
  mount.mkdir()
  control = mount / 'ep0'
  control.touch()
  mounts = tmp_path / 'mountinfo'
  mounts.write_text(f'71 1 0:26 / {mount} rw - functionfs nexo-ai rw\n')
  proof = dict(profile='18.4', mapped=True, mapped_since_ns=1, pid=os.getpid(), interface=3, mount_id=71, ep0=[control.stat().st_dev, control.stat().st_ino])
  if mode == 'mount_float':
    proof.update(mount_id=71.)
  if mode == 'ep0_float':
    proof['ep0'][1] = float(proof['ep0'][1])
  if mode == 'overmount':
    mounts.write_text(mounts.read_text() + f'72 1 0:27 / {mount} rw - tmpfs tmpfs rw\n')
  if mode == 'wrong_profile':
    proof.update(profile='20.8')
  if mode == 'stale_mount':
    proof.update(mount_id=70)
  if mode == 'other_ep0':
    proof['ep0'][1] += 1
  if mode == 'gone':
    proof.update(pid=0)
  file = run / 'mapped.json'
  file.write_text(json.dumps(proof))
  if mode == 'symlink':
    file.rename(run / 'other')
    file.symlink_to(run / 'other')
  lstat = Path.lstat
  def owner(path):
    st = lstat(path)
    if path in (run, file):
      return SimpleNamespace(st_uid=1 if mode == 'untrusted' else 0, st_mode=st.st_mode & ~0o022, st_size=st.st_size,
                             st_dev=st.st_dev, st_ino=st.st_ino, st_ctime_ns=st.st_ctime_ns)
    return st
  monkeypatch.setattr(Path, 'lstat', owner)
  read = Path.read_text
  def during_mount_check(path, *args, **kwargs):
    if path == mounts:
      # AGNOS can withdraw the receipt without unbinding the shared UDC.
      if mode == 'withdrawn':
        file.unlink()
      if mode == 'replaced':
        pending = run / 'pending'
        pending.write_bytes(file.read_bytes())
        pending.replace(file)
      if mode == 'ep0_replaced':
        control.rename(mount / 'previous')
        control.touch()
    return read(path, *args, **kwargs)
  monkeypatch.setattr(Path, 'read_text', during_mount_check)
  if mode == 'match':
    assert level5.agnos_owner_proof(3, run, mount, mounts) == proof
  else:
    with pytest.raises((ValueError, FileNotFoundError) if mode == 'withdrawn' else ValueError):
      level5.agnos_owner_proof(2 if mode == 'wrong_slot' else 3, run, mount, mounts)


@pytest.mark.parametrize('mode', ['ok', 'plus', 'road', 'missing', 'off', 'slow', 'state', 'carrier', 'enabled',
                                  'symlink', 'long', 'index', 'deadline', 'replaced'])
def test_guard_reads_new_state_every_frame(tmp_path, monkeypatch, mode):
  net = tmp_path / 'usb0'
  net.mkdir()
  markers = {'IsOffroad': '1', 'IsOnroad': '0', 'current_speed': 'super-speed', 'state': 'configured', 'usb0/carrier': '1'}
  for path, value in markers.items():
    (tmp_path / path).write_text(value+'\n')
  enabled = tmp_path / 'active'
  index = [11]
  monkeypatch.setattr(socket, 'if_nametoindex', lambda name: index[0])
  now = [1.]
  monkeypatch.setattr(level5.time, 'monotonic', lambda: now[0])
  check = level5.home_frame_guard(SimpleNamespace(UDC=tmp_path, NET=tmp_path), 11, 2, params=tmp_path, enabled=enabled)
  assert check() >= 0
  if mode in ('ok', 'plus'):
    if mode == 'plus':
      (tmp_path / 'current_speed').write_text('super-speed-plus')
    assert check() >= 0
    return
  if mode == 'enabled':
    enabled.touch()
  elif mode == 'symlink':
    enabled.symlink_to(tmp_path / 'missing')
  elif mode == 'index':
    index[0] = 12
  elif mode == 'deadline':
    now[0] = 2.
  elif mode == 'missing':
    (tmp_path / 'IsOnroad').unlink()
  elif mode == 'replaced':
    new = tmp_path / 'new'
    new.write_text('1')
    new.replace(tmp_path / 'IsOnroad')
  else:
    path, text = {'off': ('IsOffroad', '0'), 'road': ('IsOnroad', '1'), 'slow': ('current_speed', 'high-speed'),
                  'state': ('state', 'suspended'), 'carrier': ('usb0/carrier', '0'), 'long': ('IsOnroad', '0'+' '*64+'1')}[mode]
    (tmp_path / path).write_text(text)
  with pytest.raises((RuntimeError, ValueError, OSError)):
    check()


def test_direct_bulk_fill_and_authentication():
  rng = np.random.default_rng(219)
  planes = rng.integers(0, 256, size=(6, 128, 256), dtype=np.uint8)
  wire = np.empty((2, level5.IMAGE_SIZE+2096), np.uint8)
  old, new = level5.PanelFrames(planes), level5.PanelFrames(planes, wire=wire)
  endpoint = level5.bulk_ffs(-1, -1)
  secret = bytes(range(32))
  for i in [0, 1, 2, 127, 128, 255, 256, 7043, 9000]:
    packet = memoryview(wire[i % 2])
    new(i)
    state = level5.bridge_state(level5.usb_controls(i, np.ones(512, np.float32)))
    packet[level5.IMAGE_SIZE:] = state
    reference = old(i).tobytes()+state
    assert packet == reference
    received = []
    endpoint.send = lambda k, seq, parts, timeout, records=received: records.append(parts)
    endpoint.send_tagged(secret, 2, i, packet, .02)
    (tag, view), = received
    assert view is packet and tag == hmac.digest(secret, struct.pack('<II', 2, i)+reference, 'sha256')


@pytest.mark.parametrize('mode', ['--require-home-bulk', '--prefer-home-bulk'])
@pytest.mark.parametrize('fault', ['invalid_profile', 'unknown_owner', 'no_record'])
def test_unverified_owner_stops_before_ssh(monkeypatch, capsys, mode, fault):
  def missing(interface):
    assert interface == 3 and fault != 'invalid_profile'
    raise (FileNotFoundError if fault == 'no_record' else ValueError)('missing proof')
  monkeypatch.setattr(level5, 'agnos_profile', lambda: dict(agnos_owner.PROFILE, version='20.8' if fault == 'invalid_profile' else '18.4'))
  monkeypatch.setattr(level5, 'bulk_gadget', lambda: (0x04d8, 0x1234))
  monkeypatch.setattr(level5, 'agnos_owner_proof', missing)
  monkeypatch.setattr(level5, 'run_cli', lambda *args: pytest.fail('unexpected connection'))
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench', '--test-jetlink-home-hud', mode])
  assert level5.main() == 1
  report = json.loads(capsys.readouterr().out)
  assert report['phase'] == 'agnos_owner' and report['ai_path_measured'] is None and report['home_bench']['passed'] is False
  assert level5.HOME_BULK is None


@pytest.mark.parametrize('change', [None, {}, {'mapped': False}, {'profile': '20.8'}, {'interface': 1}, {'mapped_since_ns': 0}])
def test_boot_verdict_requires_kernel_and_host(change):
  proof = dict(profile='18.4', mapped=True, mapped_since_ns=1, interface=3)
  hello = dict(interface=3, elapsed_ns=100, request_wire_bytes=16384, agnos_owner=None if change is None else dict(proof, **change))
  usb = dict(received_sha256=level5.RENDERER_BASELINE, transport='ffs_bulk', frames=9001, bulk_hello=hello)
  row = dict(output_sha256=level5.RENDERER_BASELINE, usb=usb, bulk=dict(interface=3, frames=9001))
  report = dict(status='native_usb_measured', frames=9001, usb_inference_measured=True, paths=dict(native_tuned=row),
                bulk_probe='dedicated function present', ai_path_requested='ffs_bulk', ai_path_measured='ffs_bulk', agnos_owner_required=True)
  verdict = level5.home_verdict(report)
  assert verdict['transport'] and verdict['boot_mapping'] is (change == {}) and not verdict['passed']
  assert not verdict['ncm_during_bulk']
  usb['ncm_monitor'] = dict(samples=451, max_gap_ns=1_050_000_000, passed=True)
  assert level5.home_verdict(report)['ncm_during_bulk']
  for bad in (dict(samples=1), dict(passed=False), dict(max_gap_ns=3_000_000_001)):
    usb['ncm_monitor'] = dict(dict(samples=451, max_gap_ns=1_050_000_000, passed=True), **bad)
    assert not level5.home_verdict(report)['ncm_during_bulk']
  hello['interface'] = 2
  verdict = level5.home_verdict(report)
  assert not verdict['boot_mapping'] and not verdict['transport']
