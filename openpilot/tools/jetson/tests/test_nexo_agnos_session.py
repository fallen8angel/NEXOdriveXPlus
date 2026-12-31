"""Offline tests of the one-shot dependency. All service commands, mounts and gadget files are simulated."""

import errno
import hashlib
import io
from pathlib import Path
import re
import subprocess
import sys
import threading
from types import SimpleNamespace
import zipfile

import pytest

from openpilot.tools.jetson.tests.test_nexo_bulk_prebind import agnos, gadget  # noqa: F401
from openpilot.tools.nexo_usb import agnos_image, agnos_owner as owner, agnos_session as session, level5


def test_bundle_is_standalone_and_pinned(tmp_path):
  data = agnos_image.archive(session=True)
  shell = Path(agnos_image.__file__).with_name('home_session.sh')
  subprocess.run(['bash', '-n', str(shell)], check=True)
  (digest,) = re.findall(r'^digest=([a-f0-9]{64})$', shell.read_text(), re.M)
  assert hashlib.sha256(data).hexdigest() == digest
  with zipfile.ZipFile(io.BytesIO(data)) as f:
    assert not f.testzip() and f.read('LICENSE.jetlink') == (shell.parent.parent / 'jetson/LICENSE.jetlink').read_bytes()
    main = f.read('__main__.py').decode()
    assert '/run/nexo-fe-session/owner.pyz --stock-owner' in main and '/etc/' not in main
    assert 'RefuseManualStart=yes' in main and 'Wants=nexo-fe-bulk.service' in main
  path = tmp_path / 'session.pyz'
  path.write_bytes(data)
  run = subprocess.run([sys.executable, '-I', '-S', '-B', str(path)], capture_output=True, timeout=10)
  assert run.returncode and (b'Isolated system Python required' in run.stderr or b'Explicit disconnected bench' in run.stderr)


@pytest.fixture
def bench(agnos, tmp_path, monkeypatch):  # noqa: F811
  b = agnos
  b.now = 200.0
  b.bound = False
  b.activated = False
  b.tick = True
  b.on_wait = lambda: None
  b.system = tmp_path / 'system'
  b.system.mkdir()
  b.stage = tmp_path / 'stage'
  b.params = tmp_path / 'params'
  b.params.mkdir()
  b.watcher = tmp_path / 'watcher.path'
  b.watcher.write_bytes(b'fixture')
  b.clock = tmp_path / 'watchdog'
  b.clock.write_text(str(b.now))
  for k, v in [('IsOnroad', '0'), ('IsOffroad', '1'), ('AdbEnabled', '0')]:
    (b.params / k).write_text(v)
  b.state = b.controllers / 'a600000.dwc3/state'
  b.state.write_text('not attached')
  b.profile.update(owner.PROFILE)
  monkeypatch.setattr(owner, 'MARKER', tmp_path / 'image')
  monkeypatch.setattr(owner, 'RUN', tmp_path / 'run')
  monkeypatch.setattr(owner, 'ADB', b.params / 'AdbEnabled')
  monkeypatch.setattr(owner, 'agnos_profile', lambda: b.profile)
  for k, v in [
    ('SYSTEM', b.system),
    ('STAGE', b.stage),
    ('PARAMS', b.params),
    ('WATCH', b.clock),
    ('WATCHER', b.watcher),
    ('WATCHER_SHA', hashlib.sha256(b.watcher.read_bytes()).hexdigest()),
  ]:
    monkeypatch.setattr(session, k, v)
  b.commands = []
  b.bad_order = False
  b.override = None
  b.drop = b.system / session.DROP
  b.unit = b.system / session.SERVICE

  def systemctl(*args):
    b.commands.append(args)
    if args == ('daemon-reload',):
      return ''
    assert args[:2] == ('show', '--value')
    unit, prop = args[-1], args[-2].split('=')[1]
    if unit != session.SERVICE and prop == 'FragmentPath':
      return '/etc/systemd/system/'+unit if b.override == 'shadow' else str(b.watcher.with_name(unit))
    if unit.startswith('adb-param-watcher.') and prop == 'DropInPaths':
      return '/run/other.conf' if b.override == 'watcher_drop' else ''
    if unit == 'adbd.service':
      return {
        'ActiveState': 'active' if b.bound else 'inactive',
        'DropInPaths': str(b.drop) if b.drop.exists() else '',
        'Wants': session.SERVICE,
        'After': '' if b.bad_order else session.SERVICE,
      }[prop]
    if unit == 'adb-param-watcher.path':
      return 'waiting'
    if unit == 'adb-param-watcher.service':
      return 'activating' if b.activated else 'inactive'
    assert unit == session.SERVICE
    return {'LoadState': 'not-found', 'ActiveState': 'active' if b.bound else 'inactive', 'FragmentPath': str(b.unit), 'DropInPaths': ''}[prop]

  monkeypatch.setattr(session, 'systemctl', systemctl)
  original = Path.lstat

  def trusted(path):
    st = original(path)
    if path in (tmp_path, b.system, b.stage, b.drop.parent):
      return SimpleNamespace(st_uid=0, st_mode=st.st_mode & ~0o022)
    return st

  monkeypatch.setattr(Path, 'lstat', trusted)

  def wait(seconds):
    b.now += seconds
    if b.tick:
      b.clock.write_text(str(b.now))
    if seconds == 0.4:
      b.on_wait()

  monkeypatch.setattr(session, 'time', SimpleNamespace(monotonic=lambda: b.now, sleep=wait))
  return b


def arm():
  session.arm(b'app', 'holder', 'order')


@pytest.mark.parametrize(
  'fault',
  [
    'bound',
    'attached',
    'stale',
    'no_tick',
    'oversized',
    'invalid',
    'road',
    'no_road',
    'adb',
    'image',
    'missing',
    'symlink',
    'wrong_version',
    'wrong_watcher',
    'enabled',
    'conflict',
    'drop',
    'unit',
    'ordering',
    'shadow',
    'watcher_drop',
  ],
)
def test_stop_before_activation(bench, fault):
  b = bench
  if fault == 'bound':
    b.bind.write_text('a600000.dwc3')
  elif fault == 'attached':
    b.state.write_text('configured')
  elif fault == 'no_tick':
    b.tick = False
  elif fault in ('stale', 'oversized', 'invalid'):
    b.clock.write_text({'stale': '50', 'oversized': '0' * 500, 'invalid': 'nan'}[fault])
  elif fault == 'road':
    (b.params / 'IsOnroad').write_text('1')
  elif fault == 'no_road':
    (b.params / 'IsOffroad').write_text('0')
  elif fault == 'adb':
    owner.ADB.write_text('1')
  elif fault == 'image':
    owner.MARKER.touch()
  elif fault == 'missing':
    b.clock.unlink()
  elif fault == 'symlink':
    b.clock.rename(b.params / 'real')
    b.clock.symlink_to(b.params / 'real')
  elif fault == 'wrong_version':
    b.profile['version'] = '20.8'
  elif fault == 'wrong_watcher':
    b.watcher.write_text('changed')
  elif fault == 'enabled':
    session.hook._ENABLED.touch()
  elif fault == 'conflict':
    b.stage.mkdir()
  elif fault == 'drop':
    b.drop.parent.mkdir()
    b.drop.write_text('preexisting')
  elif fault == 'unit':
    b.unit.write_text('preexisting')
  elif fault == 'ordering':
    b.bad_order = True
  elif fault in ('shadow', 'watcher_drop'):
    b.override = fault
  with pytest.raises((RuntimeError, OSError, ValueError)):
    arm()
  assert not b.calls and not b.link.exists()
  assert b.unit.exists() == (fault == 'unit') and b.drop.exists() == (fault == 'drop')
  assert b.stage.exists() == (fault == 'conflict')
  assert b.bind.read_text() == ('a600000.dwc3' if fault == 'bound' else '')


@pytest.mark.parametrize('fault', ['ok', 'cancel', 'expired', 'road', 'restart', 'no_stock_start', 'attached', 'fail_after_prepare'])
def test_only_stock_enable_can_consume_ticket(bench, monkeypatch, fault):
  b = bench
  guard = session.validate

  def validate(ticket):
    if fault == 'fail_after_prepare' and b.link.exists():
      raise RuntimeError('withdrawn')
    guard(ticket)

  monkeypatch.setattr(session, 'validate', validate)

  def enable():
    assert b.drop.read_text() == 'order' and b.unit.read_text() == 'holder'
    assert not b.bind.read_text() and owner.ADB.read_text() == '0'
    if fault == 'cancel':
      raise KeyboardInterrupt
    if fault == 'expired':
      b.now += 121
      return
    if fault == 'road':
      (b.params / 'IsOnroad').write_text('1')
      return
    if fault == 'restart':
      p = b.params / 'new'
      p.write_text('1')
      p.replace(b.params / 'IsOffroad')
    if fault == 'attached':
      b.state.write_text('configured')
    owner.ADB.write_text('1')
    b.activated = fault != 'no_stock_start'
    b.ep = session.handoff()
    with pytest.raises((OSError, RuntimeError)):
      session.claim()
    assert b.link.is_symlink() and not b.bind.read_text()
    b.bind.write_text('a600000.dwc3')
    b.bound = True

  b.on_wait = enable
  if fault == 'ok':
    arm()
    assert b.bound and b.link.is_symlink() and (b.stage / 'claimed').is_file()
    with pytest.raises(RuntimeError):
      b.ep.release_after_unbind()
    b.bind.write_text('')
    b.ep.release_after_unbind()
    assert not b.link.exists()
  else:
    with pytest.raises(KeyboardInterrupt if fault == 'cancel' else RuntimeError):
      arm()
    assert not b.link.exists() and not b.bind.read_text()
  assert b.commands.count(('daemon-reload',)) == 2
  assert not b.drop.exists() and not (b.stage / 'ticket').exists()
  assert (b.config / 'ncm.0').is_symlink() and (b.config / 'ffs.adb').is_symlink()


@pytest.mark.parametrize('after', ['usb0', 'usb1', 'usb%d', 'enodev', 'denied'])
def test_agnos_ifname_only_after_stock_bind(bench, monkeypatch, after):
  # AGNOS 18.4 u_ether_configfs.h returns ENODEV until f_ncm registers its netdev.
  b = bench
  read = Path.read_text
  names = []

  def attribute(path, *args, **kwargs):
    if path.name == 'ifname':
      names.append(b.bind.read_text())
      if not names[-1] or after == 'enodev':
        raise OSError(errno.ENODEV, 'No such device')
      if after == 'denied':
        raise PermissionError(errno.EACCES, 'Denied')
      return after
    return read(path, *args, **kwargs)

  monkeypatch.setattr(Path, 'read_text', attribute)

  def enable():
    owner.ADB.write_text('1')
    b.activated = True
    b.ep = session.handoff()
    assert b.link.is_symlink() and not names
    b.bind.write_text('a600000.dwc3')
    b.bound = True

  b.on_wait = enable
  if after == 'usb0':
    arm()
  else:
    with pytest.raises((RuntimeError, OSError)):
      arm()
  assert names and set(names) == {'a600000.dwc3'}
  assert b.bound and b.ep.ep0 is not None and b.link.is_symlink()
  assert not b.drop.exists() and not (b.stage / 'ticket').exists()
  b.bind.write_text('')
  b.ep.release_after_unbind()


@pytest.mark.parametrize('fault', ['missing', 'symlink'])
def test_idle_requires_real_ncm_attribute(bench, fault):
  path = bench.g1 / 'functions/ncm.0/ifname'
  path.unlink()
  if fault == 'symlink':
    path.symlink_to(bench.params / 'IsOnroad')
  with pytest.raises((OSError, RuntimeError)):
    arm()
  assert not bench.calls and not bench.stage.exists() and not bench.drop.exists()


@pytest.mark.parametrize('fault', [
  'ok', 'not_empty', 'wrong_status', 'wrong_code', 'missing_id', 'invalid_id', 'running', 'pending', 'path', 'daemon',
  'unknown', 'not_disable', 'reversed', 'missing', 'other_error', 'unreadable', 'replaced', 'same_activation',
])
def test_double_disable_requires_matching_failed_invocation(bench, monkeypatch, fault):
  b = bench
  previous, new = '4d' * 16, '73' * 16
  sw = 'adb-param-watcher.service'
  path = 'adb-param-watcher.path'
  original = session.systemctl
  queries = []
  disabled = dict(ActiveState='failed', SubState='failed', Result='exit-code', Job='', MainPID='0', ExecMainCode='1',
                  ExecMainStatus='1', InvocationID=previous, TriggeredBy=path)
  if fault == 'not_empty':
    b.bind.write_text('a600000.dwc3')
  changes = dict(wrong_status=dict(ExecMainStatus='2'), wrong_code=dict(ExecMainCode='2'), missing_id=dict(InvocationID=''),
                 invalid_id=dict(InvocationID='not-an-invocation'), running=dict(MainPID='55'), pending=dict(Job='99'),
                 unknown=dict(Result='timeout'))
  disabled.update(changes.get(fault, {}))

  def systemctl(*args):
    name = args[-1]
    if args[:2] == ('show', '--all'):
      if name == sw:
        fields = disabled
      elif name == path:
        fields = dict(ActiveState='active', SubState='waiting', Result='success', Job='', Triggers=sw)
        if fault == 'path':
          fields['Job'] = '200'
      else:
        assert name == 'adbd.service'
        fields = dict(ActiveState='inactive', SubState='dead', Result='success', Job='', MainPID='64' if fault == 'daemon' else '0')
      return '\n'.join(f'{k}={v}' for k, v in fields.items() if k in args[2].split('=')[1].split(','))
    if name == sw:
      if args[2] == '--property=InvocationID':
        return new if b.activated and fault != 'same_activation' else previous
      if args[2] == '--property=ActiveState' and not b.activated:
        return 'failed'
    return original(*args)

  def journal(args, **kw):
    assert args[0] == '/usr/bin/journalctl' and '-b' in args and '--no-pager' in args
    assert {'_UID=0', '_TRANSPORT=stdout', '_SYSTEMD_UNIT='+sw, '_SYSTEMD_INVOCATION_ID='+disabled['InvocationID']} <= set(args)
    assert 0 < kw['timeout'] <= 6 and kw['stdin'] == subprocess.DEVNULL
    queries.append(args)
    if fault == 'unreadable':
      raise subprocess.CalledProcessError(1, args)
    lines = ['Disabling ADB', 'tee: UDC: No such device']
    if fault == 'not_disable':
      lines[0] = 'Enabling ADB'
    if fault == 'reversed':
      lines.reverse()
    if fault == 'missing':
      lines.pop()
    if fault == 'other_error':
      lines.append('permission denied')
    if fault == 'replaced':
      disabled['InvocationID'] = new
    return '\n'.join(session.json.dumps({'MESSAGE': v}) for v in lines)

  def enable():
    assert fault in ('ok', 'same_activation')
    owner.ADB.write_text('1')
    b.activated = True
    b.ep = session.handoff()
    b.bind.write_text('a600000.dwc3')
    b.bound = True

  b.on_wait = enable
  monkeypatch.setattr(session, 'systemctl', systemctl)
  monkeypatch.setattr(subprocess, 'check_output', journal)
  if fault == 'ok':
    arm()
    assert queries and b.bound and b.link.is_symlink()
    b.bind.write_text('')
    b.ep.release_after_unbind()
  else:
    with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
      arm()
    assert not b.bound and not b.link.exists() and not b.calls
    if fault != 'same_activation':
      assert not b.stage.exists()
  assert not b.drop.exists() and not (b.stage / 'ticket').exists()
  assert all(args[0] in ('show', 'daemon-reload') for args in b.commands)


@pytest.mark.parametrize('fault', ['ok', 'ncm', 'port', 'ep0', 'reader', 'cycled', 'partial'])
@pytest.mark.parametrize('signal', [False, True])
def test_monitor_vetoes_loss_between_equal_endpoints(monkeypatch, fault, signal):
  done = threading.Event()
  samples = []

  def snapshot():
    samples.append(1)
    fail = len(samples) == 3
    if fail:
      done.set()
      if fault == 'reader':
        raise OSError('unavailable')
    listeners = [200, 201]
    if fail and fault in ('port', 'partial'):
      listeners = [] if fault == 'port' else [200, 202]
    return dict(usb0_ifindex=13 if fault == 'ncm' and fail else 11, carrier=True, port7000_listeners=listeners,
                carrier_changes=6 if fault == 'cycled' and fail else 4)

  monkeypatch.setattr(level5, 'home_ncm_snapshot', snapshot)
  monkeypatch.setattr(level5, 'agnos_owner_proof', lambda _: {'id': 2 if fault == 'ep0' and len(samples) == 3 else 1})
  evidence = {}

  def observe():
    with level5.home_bulk_monitor({'id': 1}, lambda: None, evidence) as guard:
      if signal:
        guard.request_sample()
      assert done.wait(2)

  if fault == 'ok':
    observe()
  else:
    with pytest.raises(RuntimeError):
      observe()
  assert evidence['passed'] is (fault == 'ok')


def test_only_accept_explicit_absent_holder(monkeypatch):
  error = subprocess.CalledProcessError(4, 'systemctl', output='not-found\n')

  def fail(*args):
    raise error

  monkeypatch.setattr(session, 'systemctl', fail)
  assert session.field(session.SERVICE, 'LoadState') == 'not-found'
  with pytest.raises(subprocess.CalledProcessError):
    session.field('adbd.service', 'LoadState')
  error.output = ''
  with pytest.raises(subprocess.CalledProcessError):
    session.field(session.SERVICE, 'LoadState')
