"""One detached AGNOS 18.4 bench session. Only the stock watcher starts ADB and binds g1.

The generator embeds this module, a fixed unit and the existing ep0 owner in a
verified, isolated zipapp. No imports from a writable checkout as root.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

from openpilot.tools.nexo_usb import agnos_owner as owner
from openpilot.tools.nexo_usb import bulk_prebind as hook

STAGE = Path('/run/nexo-fe-session')
SYSTEM = Path('/run/systemd/system')
SERVICE = 'nexo-fe-bulk.service'
DROP = 'adbd.service.d/90-nexo-fe-bench.conf'
PARAMS = Path('/data/params/d')
WATCH = Path('/var/tmp/power_watchdog')
WATCHER = Path('/usr/lib/systemd/system/adb-param-watcher.path')
WATCHER_SHA = '0f23e34376d4c14c38dc9f234757471bf5fe604d6a0cda7f923f861f5df9a6bb'
LIMIT = 120
require = hook._require


def small(path):
  # The stock parameters directory can be a symlink. Do not follow a substituted leaf or block on a FIFO.
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  try:
    info = os.fstat(fd)
    require(stat.S_ISREG(info.st_mode), 'Not a regular status file')
    data = os.read(fd, 129)
    require(len(data) <= 128, 'Oversized status file')
    return data.decode('ascii').strip(), [info.st_dev, info.st_ino, info.st_mtime_ns]
  finally:
    os.close(fd)


def offroad():
  ids = []
  for name, expected in (('IsOffroad', '1'), ('IsOnroad', '0')):
    value, identity = small(PARAMS / name)
    require(value == expected, 'Offroad required')
    ids.append(identity)
  require(not os.path.lexists(hook._ENABLED), 'Jetlink enabled')
  return ids


def heartbeat():
  # manager.py writes this monotonic deviceState watchdog after write_onroad_params.
  value = float(small(WATCH)[0])
  require(math.isfinite(value) and 0 < value <= time.monotonic() <= value+5., 'Missing current manager heartbeat')
  return value


def current_manager():
  ids, first = offroad(), heartbeat()
  until = time.monotonic()+6
  while time.monotonic() < until:
    time.sleep(.2)
    require(offroad() == ids, 'Road state changed during admission')
    tick = heartbeat()
    require(tick >= first, 'Manager heartbeat reversed')
    if tick > first:
      return ids, tick
  raise RuntimeError('Manager heartbeat did not advance')


def stock(*, armed=False):
  require(owner.agnos_profile() == owner.PROFILE and hashlib.sha256(WATCHER.read_bytes()).hexdigest() == WATCHER_SHA,
          'AGNOS 18.4 stock watcher required')
  require(not os.path.lexists(owner.MARKER), 'Offline image already installed')
  for name in ('adbd.service', 'adb-param-watcher.service', 'adb-param-watcher.path'):
    expected = str(SYSTEM / DROP) if armed and name == 'adbd.service' else ''
    require(field(name, 'FragmentPath') == str(WATCHER.with_name(name)) and field(name, 'DropInPaths') == expected,
            'Unexpected unit or override for '+name)


def systemctl(*args):
  return subprocess.check_output(['/usr/bin/systemctl', *args], stdin=subprocess.DEVNULL, timeout=6, text=True,
                                 env={'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'}).strip()


def field(unit, key):
  try:
    return systemctl('show', '--value', '--property='+key, unit)
  except subprocess.CalledProcessError as exc:
    if unit == SERVICE and key == 'LoadState' and exc.returncode == 4 and (exc.stdout or '').strip() == 'not-found':
      return 'not-found'
    raise


def verify_properties(unit, expected, *, with_id=False):
  keys = list(expected) + (['InvocationID'] if with_id else [])
  output = systemctl('show', '--all', '--property='+','.join(keys), unit)
  values = dict(row.split('=', 1) for row in output.splitlines())
  require(set(values) == set(keys) and all(values[k] == v for k, v in expected.items()),
          'Unexpected state, result or queued job for '+unit)
  return values.get('InvocationID')


def valid_invocation(value):
  return len(value) == 32 and value != '0'*32 and all(c in '0123456789abcdef' for c in value)


def verify_double_disable():
  # Stock set_adb.sh stops adbd, then clears UDC. Closing ADB ep0 can
  # already have released g1. Never reset failed units or accept exit 1 alone.
  service, path = 'adb-param-watcher.service', 'adb-param-watcher.path'
  verify_properties('adbd.service', dict(ActiveState='inactive', SubState='dead', Result='success', Job='', MainPID='0'))
  verify_properties(path, dict(ActiveState='active', SubState='waiting', Result='success', Job='', Triggers=service))
  invocation = verify_properties(service, dict(ActiveState='failed', SubState='failed', Result='exit-code', Job='', MainPID='0',
                                                ExecMainCode='1', ExecMainStatus='1', TriggeredBy=path), with_id=True)
  require(valid_invocation(invocation), 'Missing ADB disable invocation')
  records = subprocess.check_output(
    ['/usr/bin/journalctl', '-q', '-b', '--no-pager', '-n', '8', '-o', 'json', '--output-fields=MESSAGE',
     '_SYSTEMD_UNIT='+service, '_SYSTEMD_INVOCATION_ID='+invocation, '_UID=0', '_TRANSPORT=stdout'],
    stdin=subprocess.DEVNULL, timeout=5, text=True, env={'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'})
  messages = [json.loads(row)['MESSAGE'] for row in records.splitlines()]
  require([m for m in messages if m != ''] == ['Disabling ADB', 'tee: UDC: No such device'],
          'Unexpected or missing ADB disable evidence. No retry or reset attempted')
  require(field(service, 'InvocationID') == invocation and small(owner.ADB)[0] == '0', 'ADB request changed')
  hook._guard()
  return invocation


def idle():
  require(small(owner.ADB)[0] == '0', 'Use only after stock ADB is off on the unplugged bench')
  g1 = hook._guard()
  hook._agnos_base(g1, published=False, bound=False)
  require(not os.path.lexists(hook._MOUNT) and not (g1 / 'functions' / hook._FUNCTION).exists(), 'Unexpected AI owner')
  require(small(hook._CONTROLLERS / 'a600000.dwc3/state')[0] == 'not attached', 'Unplug the bench USB cable first')
  daemon = field('adbd.service', 'ActiveState')
  watcher = field('adb-param-watcher.service', 'ActiveState')
  listener = field('adb-param-watcher.path', 'SubState')
  require(daemon == 'inactive' and watcher in ('inactive', 'failed') and listener == 'waiting',
          f'Stock manager is not idle (adbd={daemon}, watcher={watcher}, path={listener})')
  return verify_double_disable() if watcher == 'failed' else None


def trusted_dir(path):
  s = path.lstat()
  require(stat.S_ISDIR(s.st_mode) and s.st_uid == 0 and not s.st_mode & 0o022, 'Untrusted runtime directory')


@contextmanager
def temporary_dependency(app, unit, order, ticket):
  """Remove the request on every exit. Never stop the holder of a bound ep0."""
  trusted_dir(STAGE.parent)
  trusted_dir(SYSTEM)
  require(not os.path.lexists(owner.RUN) and field(SERVICE, 'LoadState') == 'not-found'
          and not field('adbd.service', 'DropInPaths'), 'Existing boot owner or ADB override')
  directory = (SYSTEM / DROP).parent
  created = {}
  def write(path, payload, mode):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as stream:
      created[path] = hook._identity(path)
      stream.write(payload)
  def remove(path):
    if path in created:
      try:
        require(hook._identity(path) == created[path], 'Refusing to remove a replacement')
        path.unlink()
      except FileNotFoundError:
        pass  # The one-shot service can atomically consume its ticket here.
  STAGE.mkdir(mode=0o700)
  made_dir = False
  try:
    if not os.path.lexists(directory):
      directory.mkdir(mode=0o755)
      made_dir = True
    trusted_dir(directory)
    write(STAGE / 'owner.pyz', app, 0o600)
    write(STAGE / 'ticket', json.dumps(ticket).encode(), 0o600)
    write(SYSTEM / SERVICE, unit.encode(), 0o644)
    write(SYSTEM / DROP, order.encode(), 0o644)
    systemctl('daemon-reload')
    require(field(SERVICE, 'FragmentPath') == str(SYSTEM / SERVICE) and not field(SERVICE, 'DropInPaths')
            and field('adbd.service', 'DropInPaths') == str(SYSTEM / DROP)
            and all(SERVICE in field('adbd.service', key).split() for key in ('Wants', 'After')), 'Runtime order not verified')
    yield
  finally:
    # Revoke first. A service which already consumed the ticket retains its
    # isolated code and unit until reboot, without a remaining activation path.
    remove(STAGE / 'ticket')
    remove(SYSTEM / DROP)
    if made_dir:
      try:
        directory.rmdir()
      except OSError:
        pass
    if not os.path.lexists(STAGE / 'claimed'):
      remove(SYSTEM / SERVICE)
      remove(STAGE / 'owner.pyz')
      STAGE.rmdir()
    if (SYSTEM / DROP) in created or (SYSTEM / SERVICE) in created:
      systemctl('daemon-reload')


def validate(ticket):
  require(0 <= time.monotonic()-ticket['issued'] < LIMIT, 'Expired bench request')
  require(offroad() == ticket['state'] and heartbeat() >= ticket['tick'], 'Bench state changed')


def claim():
  """Only systemd's activation of the optional pre-bind owner can consume the ticket."""
  stock(armed=True)
  trusted_dir(STAGE)
  pending = STAGE / 'ticket'
  require(not os.path.lexists(STAGE / 'claimed'), 'Already claimed')
  pending.rename(STAGE / 'claimed')
  ticket = json.loads((STAGE / 'claimed').read_bytes())
  validate(ticket)
  require(small(owner.ADB)[0] == '1' and field('adb-param-watcher.service', 'ActiveState') == 'activating',
          'Not the stock ADB request')
  if ticket.get('prior_disable'):
    current = field('adb-param-watcher.service', 'InvocationID')
    require(valid_invocation(current) and current != ticket['prior_disable'], 'Expected a fresh stock ADB enable request')
  require(small(hook._CONTROLLERS / 'a600000.dwc3/state')[0] == 'not attached', 'USB attached too soon')
  return ticket


def handoff():
  # Called after the stock setup has re-created the NCM/ADB links.
  ticket = claim()
  hook._guard()
  prepared = hook.prepare_agnos_before_bind(disconnected_bench=True, exclusive_owner=True)
  try:
    validate(ticket)
    require(small(owner.ADB)[0] == '1', 'ADB request withdrawn')
  except BaseException:
    prepared.release_after_unbind()
    raise
  return prepared


def arm(app, unit, order):
  stock()
  prior = idle()
  if prior:
    print('직전 ADB 종료 시 이미 해제된 UDC를 다시 해제한 기록을 확인했습니다.', flush=True)
  print('USB 분리 상태와 NCM 구성을 확인했습니다. Offroad 상태 갱신을 기다립니다.', flush=True)
  ids, tick = current_manager()
  require(idle() == prior, 'Stock watcher changed during admission')
  ticket = dict(state=ids, tick=tick, issued=time.monotonic(), prior_disable=prior)
  with temporary_dependency(app, unit, order, ticket):
    validate(ticket)
    require(idle() == prior, 'Stock watcher changed during staging')
    print('준비 완료. USB는 분리한 채 120초 이내에 콤마 화면에서 ADB를 켜 주세요.', flush=True)
    while True:
      validate(ticket)
      if (STAGE / 'claimed').exists() and field(SERVICE, 'ActiveState') == 'active':
        g1 = hook._ROOT / 'g1'
        if small(g1 / 'UDC')[0] == 'a600000.dwc3':
          hook._agnos_base(g1, published=True, bound=True)
          require(field('adbd.service', 'ActiveState') == 'active', 'Stock ADB startup failed')
          print('AGNOS 연결 후 NCM 이름 usb0을 확인했습니다.', flush=True)
          return
      if field(SERVICE, 'ActiveState') == 'failed':
        raise RuntimeError('Bench owner refused startup')
      time.sleep(.4)


def main(unit, order):
  require(os.geteuid() == 0 and sys.flags.isolated and sys.flags.no_site, 'Isolated system Python required')
  if sys.argv[1:] == ['--stock-owner']:
    owner.main(session_hook=handoff)
  else:
    require(sys.argv[1:] == ['--arm-disconnected-bench'], 'Explicit disconnected bench required')
    def cancel(*_):
      for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
      raise KeyboardInterrupt
    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
      signal.signal(signum, cancel)
    arm(Path(sys.argv[0]).read_bytes(), unit, order)
    print('기존 AGNOS 관리자가 USB 구성을 연결했습니다. 이제 Jetson USB 케이블을 연결해 주세요.', flush=True)
