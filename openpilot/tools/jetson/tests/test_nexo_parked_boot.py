"""Temporary files, mocked configfs and in-process pipes only. No system manager or USB access."""
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.tools.jetson.tests.test_nexo_bulk_prebind import agnos, gadget  # noqa: F401
from openpilot.tools.nexo_usb import parked_boot as boot, parked_cpu as c


@pytest.fixture
def stock(agnos, monkeypatch, tmp_path):  # noqa: F811
  root = tmp_path/'parked'
  root.mkdir()
  current = tmp_path/'boot'
  current.write_text('c'*36)
  (root/'requested').write_text(boot.SCOPE+' '+current.read_text())
  adb = tmp_path/'adb'
  adb.write_text('1')
  state = agnos.controllers/boot.CONTROLLER/'state'
  state.write_text('not attached')
  monkeypatch.setattr(boot, 'BOOT', current)
  monkeypatch.setattr(boot, 'RUN', root)
  monkeypatch.setattr(c, 'BOOT_ID', current)
  monkeypatch.setattr(c, 'PARKED_RUN', root)
  monkeypatch.setattr(boot.agnos_owner, 'RUN', tmp_path/'bench')
  monkeypatch.setattr(boot.agnos_owner, 'ADB', adb)
  monkeypatch.setattr(boot.agnos_session, 'STAGE', tmp_path/'other')
  monkeypatch.setattr(boot.agnos_session, 'stock', lambda: None)
  monkeypatch.setattr(boot.agnos_session, 'current_manager', lambda: ('stable', 40))
  monkeypatch.setattr(boot.agnos_session, 'offroad', lambda: 'stable')
  monkeypatch.setattr(boot.agnos_session, 'heartbeat', lambda: 41)
  monkeypatch.setattr(boot.fcntl, 'ioctl', lambda fd, op, n: 0 if (op, n) == (0x6780, 3) else 1)
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[78717])
  after = dict(before)
  monkeypatch.setattr(c.v, 'home_ncm_snapshot', lambda: dict(after))
  original = c.v.agnos_owner_proof
  monkeypatch.setattr(c.v, 'agnos_owner_proof', lambda i, run=tmp_path/'bench': original(i, run, agnos.mount, agnos.mounts))
  original_stat = Path.lstat
  def trusted(path):
    st = original_stat(path)
    if path == root or path.parent == root:
      return NS(st_uid=0, st_mode=st.st_mode & ~0o022, st_size=st.st_size, st_dev=st.st_dev, st_ino=st.st_ino)
    return st
  monkeypatch.setattr(Path, 'lstat', trusted)
  return NS(g=agnos, state=state, before=before, after=after, record=root/'mapped.json', adb=adb)


@pytest.mark.parametrize('fault', ['active', 'attached', 'onroad', 'stale', 'adb', 'owner', 'opt_in', 'bench', 'manager'])
def test_stock_refusal_and_prebind_rollback(stock, monkeypatch, fault):
  g = stock.g
  if fault == 'active':
    g.bind.write_text(boot.CONTROLLER)
  if fault == 'attached':
    stock.state.write_text('configured')
  if fault == 'onroad':
    monkeypatch.setattr(boot.hook.lte_share, 'offroad', lambda: False)
  if fault == 'stale':
    boot.BOOT.write_text('b'*36)
  if fault == 'adb':
    stock.adb.write_text('0')
  if fault == 'opt_in':
    (boot.RUN/'requested').unlink()
  if fault == 'bench':
    boot.agnos_owner.RUN.mkdir()
  if fault == 'manager':
    monkeypatch.setattr(boot.agnos_session, 'heartbeat', lambda: 39)
  with pytest.raises((RuntimeError, FileNotFoundError)):
    boot.prepare_before_bind(exclusive_owner=fault != 'owner')
  assert not g.link.is_symlink() and not g.function.exists() and not g.mount.exists()
  assert g.calls == (['/bin/mount', '/bin/umount'] if fault == 'manager' else [])
  assert g.bind.read_text() == (boot.CONTROLLER if fault == 'active' else '')


@pytest.mark.parametrize('loss', ['listener', 'carrier', 'ifindex', 'boot', 'mount', 'adb', 'ticket', 'revmap', 'gap', 'removed'])
def test_boot_transport_only_and_revoke_without_disconnect(stock, monkeypatch, loss):
  g = stock.g
  lease = boot.prepare_before_bind(exclusive_owner=True)
  assert not g.bind.read_text() and g.link.is_symlink()
  assert not lease.sample() and not stock.record.exists()
  g.bind.write_text(boot.CONTROLLER)
  stock.state.write_text('configured')
  assert lease.sample()
  report = dict(request_bulk=True, ncm_start=stock.before)
  proof = c.parked_mapping(report)
  assert proof['scope'] == boot.SCOPE and report['bulk']['status'] == 'mapped_only'
  assert not report['bulk']['simultaneous_sample'] and report['bulk']['boot_observed']
  trial = c.BulkTrial(report, proof, None, None, None)
  assert lease.sample()
  observed = {}
  with c.protected_bulk(trial, lambda wait=0: None, observed) as check:
    check()
    trial.confirm_mapping()
  assert observed['passed']
  with pytest.raises(ValueError, match='Boot NCM'):
    c.boot_link(proof, dict(stock.before, port7000_listeners=[99]))
  if loss == 'listener':
    stock.after['port7000_listeners'] = [2]
  if loss == 'ifindex':
    stock.after['usb0_ifindex'] += 1
  if loss == 'carrier':
    stock.after['carrier'] = False
  if loss == 'boot':
    boot.BOOT.write_text('a'*36)
  if loss == 'mount':
    g.mount_id += 1
  if loss == 'adb':
    stock.adb.write_text('0')
  if loss == 'ticket':
    (boot.RUN/'requested').unlink()
  if loss == 'revmap':
    monkeypatch.setattr(boot.fcntl, 'ioctl', lambda *a: 1)
  if loss == 'gap':
    lease.last_sample -= 1_000_000_000
  if loss == 'removed':
    stock.record.unlink()
    (boot.RUN/'requested').unlink()
    boot.RUN.rmdir()
  assert not lease.sample() and not stock.record.exists()
  stock.after.update(stock.before)
  assert not lease.sample()
  with pytest.raises(FileNotFoundError):
    trial.confirm_mapping()
  with pytest.raises(RuntimeError, match='bound'):
    lease.release_after_unbind()
  assert g.bind.read_text() == boot.CONTROLLER and g.link.is_symlink() and lease.prepared.ep0 is not None
  assert g.calls == ['/bin/mount']
  g.mount_id = 35
  g.bind.write_text('')
  lease.release_after_unbind()
  assert not g.link.is_symlink() and g.calls[-1] == '/bin/umount'


@pytest.mark.parametrize('fault', ['expired', 'future', 'wrong_boot', 'bench'])
def test_old_or_unrelated_mapping_evidence_is_rejected(stock, fault):
  lease = boot.prepare_before_bind(exclusive_owner=True)
  stock.g.bind.write_text(boot.CONTROLLER)
  stock.state.write_text('configured')
  assert lease.sample()
  row = json.loads(stock.record.read_bytes())
  if fault == 'expired':
    row.update(mapped_since_ns=1, sampled_ns=time.monotonic_ns()-1_000_000_000)
  if fault == 'future':
    row.update(sampled_ns=time.monotonic_ns()+2_000_000_000)
  if fault == 'wrong_boot':
    row.update(boot_id='b'*36)
  if fault == 'bench':
    row.pop('scope')
  stock.record.write_text(json.dumps(row))
  with pytest.raises(ValueError, match='boot evidence'):
    c.transport_identity()
  stock.g.bind.write_text('')
  lease.release_after_unbind()


def test_partial_token_and_expiry(monkeypatch):
  seen = []
  monkeypatch.setattr(c, 'select', NS(select=lambda *args: ([1], [], [])))
  data = iter([b'ab', b'cde', b'12345', b'12345'])
  monkeypatch.setattr(c, 'os', NS(read=lambda *_: next(data)))
  for value in (b'abcde', b'12345'):
    assert c.cpu_token(1, lambda: seen.append(True), time.monotonic()+1) == value
  assert seen == [True]
  with pytest.raises(ValueError, match='Expired'):
    c.cpu_token(1, lambda: None, 0)


@pytest.mark.parametrize('args,source', [(b'', 'no_override'), (b'--fps=20', 'explicit'), (b'--fps\x0020', 'explicit'),
                                          (b'--fps', 'unverified'), (b'--fps=10\x00--fps=20', 'unverified')])
def test_hud_arguments_are_not_accepted_as_writes(tmp_path, args, source):
  (tmp_path/'42').mkdir()
  (tmp_path/'42/cmdline').write_bytes(b'python\x00/opt/test/hud.py\x00'+args+b'\x00')
  row = c.hud_arguments(42, tmp_path)
  assert row['source'] == source and 'writes_20fps' not in row
  if source == 'explicit':
    assert row['fps'] == 20


def test_host_permissions_and_missing_function_are_independent():
  report = dict(bulk=dict(status='no_dedicated_function'), host_usb=dict(status='observed', usb1=True,
                ai_interfaces=0, superspeed=True, usbfs_rw=False))
  assert set(c.live_blockers(report)) >= {'host_usbfs_access_denied', 'host_invalid_ai_interface', 'bulk_no_dedicated_function'}


@pytest.mark.parametrize('fault', [None, 'size', 'process', 'times', 'setup'])
def test_bound_stage_evidence(fault):
  expected = np.zeros((24, c.OUTPUTS), '<f2')
  row = dict(ns=[60_000_000]*24, process_ns=[140_000_000]*24, stage_max_ms=[14, 15, 20, 18], stage_mean_ms=[11, 14, 18, 17],
             setup_ns=99999, policy_weights=43, status='measured', first_changed_input_index={}, comparison={},
             sha256=c.hashlib.sha256(expected).hexdigest())
  report = dict(cpu_comparison={}, bind_policy=True)
  if fault:
    row.update(dict(size={'policy_weights': 42}, process={'process_ns': [True]*24}, times={'stage_mean_ms': [15]*4},
                    setup={'setup_ns': None})[fault])
    with pytest.raises(ValueError, match='binding receipt'):
      c.verify_split(report, row, expected)
  else:
    c.verify_split(report, row, expected)
    assert report['arm_split']['bit_exact'] and report['arm_split']['over_50ms'] == 24


@pytest.mark.parametrize('fault', [None, 'stopped', 'other_boot', 'watcher', 'before_ready', 'notify', 'shutdown', 'cold', 'withdrawn'])
def test_parked_image_entry_runs_only_between_stock_setup_and_bind(stock, monkeypatch, fault):
  monkeypatch.setattr(boot.agnos_session, 'PARAMS', boot.RUN)
  monkeypatch.setattr(boot.agnos_session, 'WATCH', boot.RUN/'watch')
  for name, value in (('IsOffroad', '1'), ('IsOnroad', '0'), ('watch', str(time.monotonic()))):
    (boot.RUN/name).write_text(value)
  marker = boot.RUN/'marker'
  marker.write_text(boot.SCOPE if fault != 'other_boot' else 'wrong')
  monkeypatch.setattr(boot, 'MARKER', marker)
  (boot.RUN/'requested').unlink()
  monkeypatch.setattr(boot.agnos_session, 'field', lambda name, field: 'inactive' if fault == 'watcher' else 'activating')
  calls, ready = [], []
  if fault == 'cold':
    (boot.RUN/'IsOffroad').unlink()
    monkeypatch.setattr(boot.hook.lte_share, 'offroad', lambda: (boot.RUN/'IsOffroad').exists())
  if fault == 'withdrawn':
    monkeypatch.setattr(boot.agnos_session, 'field', lambda *_: 'inactive' if stock.g.link.is_symlink() else 'activating')
  def stopping():
    calls.append(True)
    return fault == 'stopped' or fault == 'before_ready' and len(calls) > 1 or fault == 'shutdown' and len(calls) > 3
  def notify(address):
    assert address == 'test' and not stock.g.bind.read_text() and stock.g.link.is_symlink()
    if fault == 'notify':
      raise OSError
    ready.append(address)
    stock.g.bind.write_text(boot.CONTROLLER)
    stock.state.write_text('configured')
  def sleep(delay):
    if fault == 'cold' and not ready:
      assert not stock.g.calls and not stock.g.link.is_symlink()
      (boot.RUN/'IsOffroad').write_text('1')
      calls.clear()
      calls.append(True)
      return
    assert delay == .25 and len(calls) <= 4
    assert stock.g.bind.read_text() == boot.CONTROLLER and stock.g.link.is_symlink()
    if len(calls) == 3:
      assert c.transport_identity()['scope'] == boot.SCOPE
      stock.after['carrier'] = False
    else:
      assert not stock.record.exists()
      stock.g.bind.write_text('')
  monkeypatch.setattr(boot.agnos_owner, 'ready', notify)
  monkeypatch.setattr(boot, 'time', NS(monotonic_ns=time.monotonic_ns, sleep=sleep))
  if fault in (None, 'shutdown', 'cold'):
    boot.startup('test', stopping)
    assert ready == ['test'] and not stock.record.exists()
  else:
    with pytest.raises((OSError, RuntimeError)):
      boot.startup('test', stopping)
    assert not ready
  assert not stock.g.bind.read_text() and not stock.g.link.is_symlink()
  assert stock.g.calls in ([], ['/bin/mount', '/bin/umount'])


@pytest.mark.parametrize('fault', [None, 'onroad', 'offroad_cleared', 'adb', 'expired', 'bound', 'stopped', 'replaced', 'missing_again'])
def test_first_boot_wait_never_manufactures_offroad(stock, monkeypatch, fault):
  params = boot.RUN/'initial'
  params.mkdir()
  watch = params/'watch'
  monkeypatch.setattr(boot.agnos_session, 'PARAMS', params)
  monkeypatch.setattr(boot.agnos_session, 'WATCH', watch)
  t = [0]
  def sleep(dt):
    assert dt <= .1 and not stock.g.calls and not stock.g.link.is_symlink()
    t[0] += dt
    if fault == 'expired':
      return
    if t[0] < .15 and not (params/'IsOnroad').exists():
      (params/'IsOnroad').write_text('1' if fault == 'onroad' else '0')
      if fault == 'adb':
        stock.adb.write_text('0')
      if fault == 'bound':
        stock.g.bind.write_text(boot.CONTROLLER)
    else:
      if fault == 'replaced':
        (params/'new').write_text('0')
        (params/'new').replace(params/'IsOnroad')
      if fault == 'missing_again':
        (params/'IsOnroad').unlink(missing_ok=True)
      (params/'IsOffroad').write_text('0' if fault == 'offroad_cleared' else '1')
      watch.write_text('0.2')
  monkeypatch.setattr(boot, 'time', NS(monotonic_ns=lambda: round(t[0]*1e9), sleep=sleep))
  def run():
    boot.wait_initial(lambda: fault == 'stopped')
  if fault is None:
    run()
    assert .15 <= t[0] <= .31
  else:
    with pytest.raises(RuntimeError):
      run()
  assert not stock.g.calls and not stock.g.link.is_symlink() and t[0] <= 1.001


@pytest.mark.parametrize('fault', ['replaced', 'future', 'aging', 'missing', 'malformed', 'never', 'late', 'onroad', 'attached', 'stop'])
def test_wait_for_atomic_watchdog_replacement_within_existing_budget(stock, monkeypatch, fault):
  params = boot.RUN/'first'
  params.mkdir()
  watch = params/'watch'
  monkeypatch.setattr(boot.agnos_session, 'PARAMS', params)
  monkeypatch.setattr(boot.agnos_session, 'WATCH', watch)
  (params/'IsOffroad').write_text('1')
  (params/'IsOnroad').write_text('0')
  now = [42_000_000_000]
  watch.write_text('nan' if fault == 'malformed' else '42.05' if fault in ('future', 'aging') else '10')
  def sleep(delay):
    assert 0 < delay <= .1 and not stock.g.calls
    now[0] += round(delay*1e9)
    if fault == 'missing':
      watch.unlink(missing_ok=True)
    elif fault == 'onroad':
      (params/'IsOnroad').write_text('1')
    elif fault == 'attached':
      stock.state.write_text('configured')
    elif fault in ('replaced', 'future') or (fault == 'late' and now[0] >= 43_000_000_000):
      (params/'new').write_text(str(now[0]/1e9))
      (params/'new').replace(watch)
  monkeypatch.setattr(boot, 'time', NS(monotonic_ns=lambda: now[0], sleep=sleep))
  if fault in ('replaced', 'future'):
    boot.wait_initial(lambda: False)
    assert now[0] == 42_100_000_000
  else:
    with pytest.raises(RuntimeError):
      boot.wait_initial(lambda: fault == 'stop')
  assert now[0] <= 43_000_000_000 and not stock.g.calls and not stock.g.link.is_symlink()
