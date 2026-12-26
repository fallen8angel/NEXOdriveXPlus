"""Offline archives, simulated USB identities and local socketpairs only."""
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import sys
import tarfile
import threading
from types import SimpleNamespace as NS
import zipfile

import pytest

from openpilot.tools.nexo_usb import parked_cpu as c, parked_image as image


TARGET = (1, 7, 1, 3, 129, 2)


@pytest.mark.parametrize('uid', [None, 1001])
def test_boot_packages_are_separate_and_reproducible(tmp_path, uid):
  tar = tmp_path/'overlay.tar'
  image.build(tar, uid)
  with pytest.raises(FileExistsError):
    image.build(tar, uid)
  with tarfile.open(tar) as files:
    assets = image.assets(uid)
    assert sorted(files.getnames()) == sorted(assets)
    for row in files:
      assert row.uid == row.gid == 0 and not row.name.startswith('/') and '..' not in Path(row.name).parts
      if row.issym():
        assert row.linkname == '../'+Path(row.name).name
      else:
        assert row.mode == 0o644 and files.extractfile(row).read() == assets[row.name]
  if uid:
    unit = assets['etc/systemd/system/nexo-fe-ai3.socket'].decode()
    assert 'SocketUser=1001' in unit and 'SocketMode=0600' in unit
    assert 'etc/systemd/system/sockets.target.wants/nexo-fe-ai3.socket' in assets
    script = assets['usr/lib/nexo-fe-parked/ai3.py'].decode()
    compile(script, 'ai3.py', 'exec')
    assert 'openpilot' not in script and '1 << interface' in script and 'handoff(1001)' in script
  else:
    assert 'etc/systemd/system/adbd.service.wants/nexo-fe-parked.service' in assets
    assert 'Before=adbd.service' in image.UNIT and 'Type=notify' in image.UNIT and 'Requires=' not in image.UNIT
    source = assets['usr/lib/nexo-fe-parked/owner.pyz']
    with zipfile.ZipFile(io.BytesIO(source)) as z:
      for name in z.namelist():
        assert b'daemon-reload' not in z.read(name) and b'arm-disconnected-bench' not in z.read(name)
    app = tmp_path/'owner.pyz'
    app.write_bytes(source)
    script = """import sys
sys.path.insert(0, sys.argv[1])
from openpilot.tools.nexo_usb import parked_boot as b
assert b.v.home_ncm_snapshot(b.Path('missing'), b.Path('missing'))['port7000_listeners'] == []
assert b.__file__.startswith(sys.argv[1]+'/')
"""
    subprocess.run([sys.executable, '-I', '-S', '-B', '-c', script, str(app)], cwd=tmp_path, check=True, timeout=10)


@pytest.mark.parametrize('uid', [0, True, -1, 65534, 'user'])
def test_disallow_unscoped_accounts(uid):
  with pytest.raises(ValueError):
    image.assets(uid)


@pytest.mark.parametrize('fault', [None, 'uid', 'socket', 'short', 'long', 'address', 'caller', 'untrusted'])
def test_fixed_broker_entry(monkeypatch, fault):
  argv = ['ai3.py']
  calls = []
  packet = struct.pack('16p4I', b'enx123', 1, 7, 2 if fault == 'address' else 129, 2)
  from contextlib import nullcontext
  channel = NS(family=socket.AF_UNIX, type=socket.SOCK_SEQPACKET, settimeout=lambda _: None,
               getsockname=lambda: 'bad' if fault == 'socket' else '/run/nexo-fe-ai3.sock',
               getsockopt=lambda *a: struct.pack('3i', 41, 1002 if fault == 'uid' else 1001, 1),
               recv=lambda n: packet[:30] if fault == 'short' else packet+(b'0' if fault == 'long' else b''))
  monkeypatch.setattr(image, 'sys', NS(argv=argv, flags=NS(isolated=True, no_site=True)))
  monkeypatch.setattr(image, 'os', NS(geteuid=lambda: 1 if fault == 'untrusted' else 0, getppid=lambda: 42 if fault == 'caller' else 1))
  monkeypatch.setattr(socket, 'socket', lambda fileno: nullcontext(channel))
  monkeypatch.setattr(image, 'send_ai_fd', lambda: calls.append(argv.copy()))
  if fault:
    with pytest.raises(ValueError):
      image.handoff(1001)
    assert not calls
  else:
    image.handoff(1001)
    assert calls == [['ai3.py', 'enx123', '1', '7', '1', '3', '129', '2']]


def restricted_worker():
  ns = {}
  source = c.worker_program(True, restricted=True)
  assert 'sudo' not in source and 'send_ai_fd' not in source and 'def parked_fd(' in source
  exec(source, ns)
  return ns


@pytest.mark.parametrize('fault', [None, 'changed', 'uid', 'device', 'double', 'tag', 'timeout', 'interrupted'])
def test_descriptor_receipt_and_release(monkeypatch, fault):
  ns = restricted_worker()
  ns.update(ai3_socket=lambda: True, bulk_target=lambda *_: () if fault == 'changed' else TARGET)
  rx, tx = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  real_recv, real_fstat = socket.recv_fds, os.fstat
  opened = []
  class Endpoint:
    def __enter__(self): return self
    def __exit__(self, *_): rx.close()
    def settimeout(self, n): rx.settimeout(n)
    def connect(self, path): assert path == '/run/nexo-fe-ai3.sock'
    def getsockopt(self, *args): return struct.pack('3i', 1, 1 if fault == 'uid' else 0, 0)
    def sendall(self, data):
      assert struct.unpack('16p4I', data) == (b'enx123', 1, 7, 129, 2)
      with open(os.devnull, 'rb') as f:
        socket.send_fds(tx, [b'bad' if fault == 'tag' else b'AI3'], [f.fileno()]*(2 if fault == 'double' else 1))
  def receive(*args):
    if fault == 'timeout':
      raise TimeoutError
    receipt = real_recv(rx, 4, 2)
    opened.extend(receipt[1])
    return receipt
  def fake_stat(fd):
    if fd in opened and fault != 'device':
      return NS(st_mode=stat.S_IFCHR, st_rdev=os.makedev(189, 6))
    return real_fstat(fd)
  with tx, rx, monkeypatch.context() as patch:
    patch.setattr(socket, 'socket', lambda *a: Endpoint())
    patch.setattr(socket, 'recv_fds', receive)
    patch.setattr(os, 'fstat', fake_stat)
    if fault:
      with pytest.raises((ValueError, TimeoutError, InterruptedError)):
        with ns['ai_usb_fd']('enx123', TARGET):
          assert fault == 'interrupted'
          raise InterruptedError
    else:
      with ns['ai_usb_fd']('enx123', TARGET) as fd:
        assert opened == [fd] and not os.get_inheritable(fd)
  for fd in opened:
    with pytest.raises(OSError):
      real_fstat(fd)


@pytest.mark.parametrize('present', [False, True])
def test_no_broker_never_falls_back_to_raw_device(monkeypatch, present):
  import importlib.util
  ns = restricted_worker()
  written = []
  ns.update(ai3_socket=lambda: present, bulk_target=lambda *_: TARGET,
            os=NS(urandom=bytes, write=lambda _, data: written.append(data) or len(data)))
  monkeypatch.setattr(importlib.util, 'find_spec', lambda name: object())
  assert ns['bulk_session']('enx123') == (bytes(32) if present else None)
  assert written == [b'K'+bytes(32) if present else b'D']


def test_no_automatic_promotion_from_socket_or_mapping():
  row = dict(restricted=True, bulk=dict(status='mapped_only', boot_observed=True),
             host_usb=dict(status='observed', usbfs_rw=False, usb1=True, superspeed=True, ai_interfaces=1, ai3_socket=True))
  assert 'restricted_ai3_unverified' in c.live_blockers(row)
  row['bulk'].update(ai3_replay_verified=True)
  assert 'bulk_mapped_only' in c.live_blockers(row)
  row['host_usb']['ai3_socket'] = False
  assert 'host_ai3_socket_missing' in c.live_blockers(row)


@pytest.mark.parametrize('fault', [None, 'failed', 'park'])
def test_blank_camera_allocation_does_not_block_park_checks(fault):
  main = threading.get_ident()
  unblock = threading.Event()
  trace, ids = {}, []
  def check():
    assert threading.get_ident() == main
    if trace['ram_watch']['checks'] == 4:
      unblock.set()
      if fault == 'park':
        raise ValueError('park lost')
  def alloc():
    ids.append(threading.get_ident())
    assert unblock.wait(timeout=1)
    if fault == 'failed':
      raise MemoryError
    return b'blank'
  with ThreadPoolExecutor(max_workers=1) as pool:
    if fault:
      with pytest.raises(MemoryError if fault == 'failed' else ValueError):
        c.prepare_camera_ram(alloc, check, trace, pool)
    else:
      assert c.prepare_camera_ram(alloc, check, trace, pool) == b'blank'
    assert len(ids) == 1 and ids[0] != main and trace['ram_watch']['checks'] >= 4


@pytest.mark.parametrize('fault', [None, 'socket', 'scope', 'challenge', 'timing', 'digest', 'panel', 'cpu'])
def test_restricted_inference_retains_each_independent_gate(fault):
  import hashlib
  from openpilot.tools.jetson.tests.test_nexo_parked_live import hud
  report = dict(restricted=True, cpu_bit_exact=True, verified_recovery_cases=7, isolated_recovery_verified=True,
                local_model_overlap_observed=True, compared_values=61824, bound_cpu_ms={'over_50ms': int(fault == 'cpu')},
                cpu_hud=c.hud_writes(hud()), bulk=dict(status='timed_replay', boot_observed=True, frames=24, slot_ms=[45]*24),
                host_usb=dict(status='observed', usbfs_rw=False, usb1=True, superspeed=True, ai_interfaces=1, ai3_socket=fault != 'socket'))
  report['bulk']['image'] = dict.fromkeys(('unit', 'program', 'wants', 'opt_in'), 'present')
  report['host_usb'].update(worker_uid=1093, ai3_state='present', image=dict.fromkeys(('unit', 'program', 'wants', 'broker'), 'present'))
  result = bytes(2*c.ROW_BYTES)
  trial = NS(row=report['bulk'], owner={'scope': 'wrong' if fault == 'scope' else 'fe_parked_transport_v1'},
             next=24 if fault == 'challenge' else 25,
             outputs=hashlib.sha256(b'wrong' if fault == 'digest' else result[:c.ROW_BYTES]))
  if fault == 'timing':
    trial.row['slot_ms'][-1] = 50.0001
  panel = dict(hud(), writes=4501, worst_interval_mean_ms=100.) if fault == 'panel' else hud()
  if fault in ('socket', 'scope', 'challenge', 'timing', 'digest'):
    with pytest.raises(ValueError):
      c.verify_windows(report, result, dict(bulk_window=panel), trial)
    assert not trial.row.get('ai3_replay_verified') and trial.row['status'] == 'timed_replay'
  else:
    c.verify_windows(report, result, dict(bulk_window=panel), trial)
    assert trial.row['ai3_replay_verified']
  assert bool(c.live_blockers(report)) == bool(fault)


@pytest.mark.parametrize('board', ['comma', 'jetson'])
def test_passive_image_inventory_matches_offline_unit_paths(monkeypatch, tmp_path, board):
  root = tmp_path/'root'
  assets = image.assets(None if board == 'comma' else 1001)
  assert set(c.image_files(board, root).values()) == {'missing'}
  for name, content in assets.items():
    path = root/name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
      path.symlink_to(content)
      link = path
    else:
      path.write_bytes(content)
      path.chmod(0o644)
  real = type(root).lstat
  def trusted(path):
    st = real(path)
    return NS(st_uid=0, st_mode=st.st_mode, st_size=st.st_size)
  monkeypatch.setattr(type(root), 'lstat', trusted)
  assert set(c.image_files(board, root).values()) == {'present'}
  link.unlink()
  link.symlink_to('../unexpected.service')
  assert c.image_files(board, root)['wants'] == 'unexpected'
  program = root/'usr/lib/nexo-fe-parked'/('owner.pyz' if board == 'comma' else 'ai3.py')
  program.chmod(0o666)
  assert c.image_files(board, root)['program'] == 'unexpected'


@pytest.mark.parametrize('uid,mode,state', [
  (0, 0o600, 'account_mismatch'), (1002, 0o600, 'account_mismatch'), (1001, 0o600, 'present'),
  (1001, 0o660, 'invalid_socket'), (1001, 0o606, 'invalid_socket')])
def test_shipped_socket_observation_is_not_a_device_grant(uid, mode, state):
  ns = restricted_worker()
  ns['os'] = NS(geteuid=lambda: 1001)
  path = NS(lstat=lambda: NS(st_uid=uid, st_mode=stat.S_IFSOCK | mode))
  assert ns['ai3_state'](path) == state
  assert ns['ai3_socket'](path) is (state == 'present')
  assert ns['ai3_state'](NS(lstat=lambda: NS(st_uid=uid, st_mode=stat.S_IFLNK | mode))) == 'invalid_socket'


@pytest.mark.parametrize('fault', [None, 'wrong_count', 'no_stages', 'over_peak', 'impossible_sum', 'no_prime', 'wrong_hash'])
def test_late_cast_proof_never_promotes_to_live(fault):
  import hashlib
  import numpy as np
  expected = np.zeros((24, c.OUTPUTS), '<f2')
  row = dict(ns=[60_000_000]*23+[65_000_000], process_ns=[140_000_000]*24, stage_max_ms=[20]*4, stage_mean_ms=[15]*4,
             setup_ns=90, prime_ns=1000, policy_weights=43, late_weights=8, worst_stages_ms=[14, 14, 18, 17],
             status='measured', first_changed_input_index={}, comparison={}, sha256=hashlib.sha256(expected).hexdigest())
  report = dict(cpu_comparison={}, bind_policy=True, bind_late=True)
  if fault:
    row.update(dict(wrong_count={'late_weights': 7}, no_stages={'worst_stages_ms': None}, over_peak={'worst_stages_ms': [5, 5, 21, 5]},
                    impossible_sum={'worst_stages_ms': [20]*4}, no_prime={'prime_ns': 0}, wrong_hash={'sha256': '0'*64})[fault])
    with pytest.raises(ValueError):
      c.verify_split(report, row, expected)
    assert not report['arm_split']['bit_exact']
  else:
    c.verify_split(report, row, expected)
    assert report['arm_split']['bit_exact'] and report['arm_split']['worst_frame'] == 24
    assert report['arm_split']['over_50ms'] == 24 and 'live' not in report


def test_late_weights_require_graph_and_policy_binding():
  with pytest.raises(ValueError, match='Late vision requires'):
    c.worker_source('ab'*32, screen_split=True, bind_late=True)
  source = c.worker_source('ab'*32, screen_split=True, bind_policy=True, bind_late=True)
  assert 'bind_late=True' in source
  ns = restricted_worker()
  with pytest.raises(ValueError, match='Unexpected policy source'):
    ns['policy_bindings'](b'wrong', late_vision=True)
