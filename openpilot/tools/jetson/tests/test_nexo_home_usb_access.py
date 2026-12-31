"""Temporary local Git refs, userspace descriptor passing and simulated AGNOS devices only."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shlex
import socket
import stat
import struct
import subprocess
import sys
import weakref
from types import SimpleNamespace

import pytest

from openpilot.tools.nexo_usb import level5 as bench


TARGET = (1, 4, 1, 3, 0x86, 7)
IDS = (0x04d8, 0x1234)


@pytest.fixture(scope='module')
def worker_source():
  with pytest.MonkeyPatch.context() as monkeypatch:
    for name in ('JETSON_AI_FD', 'HOME_HUD', 'JETLINK_RENDERER'):
      monkeypatch.setattr(bench, name, True)
    monkeypatch.setattr(bench, 'SOAK_FRAMES', 9000)
    monkeypatch.setattr(bench, 'HOME_BULK', IDS)
    raw = bench.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True,
                                  fused=True, soak=True, panel=True)
    source = bench.bundle_source(raw + '\nhost_main("native_usb")\n')
    assert len(shlex.quote(source).encode()) < 130000
    return raw


@pytest.fixture
def worker(worker_source):
  raw = worker_source
  scope = {}
  exec(raw, scope)
  assert scope['JETSON_AI_FD'] and scope['HOME_BULK'] == IDS
  compile(scope['AI_FD_SOURCE'], '<isolated>', 'exec')
  return scope


@pytest.mark.parametrize('fault', ['ok', 'interface', 'wrong_node', 'ioctl', 'replug', 'wrong_ncm', 'not_root'])
def test_only_ai_can_be_claimed(worker, monkeypatch, fault):
  target = (1, 4, 1, 2, 0x86, 7) if fault == 'interface' else TARGET
  iface = '../usb' if fault == 'wrong_ncm' else 'enx123'
  events = []
  def check(net, ids):
    assert str(net) == '/sys/class/net/enx123/device' and ids == IDS
    events.append('identity')
    return () if events.count('identity') > 1 and fault == 'replug' else target

  def opened(path, flags):
    assert path == '/dev/bus/usb/001/004' and flags == os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
    events.append('open')
    return 99

  def drop(fd, cmd, mask):
    assert (fd, cmd, mask) == (99, 0x4004551e, struct.pack('=I', 8))
    events.append('drop')
    if fault == 'ioctl':
      raise PermissionError('denied')

  def send(channel, msg, fds):
    assert (msg, fds) == ([b'AI3'], [99])
    events.append('send')
    return 3

  scope = {}
  exec(worker['AI_FD_SOURCE'].rsplit('\ntry:', 1)[0], scope)
  scope['bulk_target'] = check
  a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
  with a, b, monkeypatch.context() as patch:
    patch.setattr(sys, 'argv', ['-c', iface, *map(str, target)])
    patch.setattr(sys, 'flags', SimpleNamespace(isolated=1, no_site=1))
    patch.setattr(os, 'geteuid', lambda: int(fault == 'not_root'))
    patch.setattr(os, 'open', opened)
    patch.setattr(os, 'fstat', lambda _: SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(189, 4 if fault == 'wrong_node' else 3)))
    patch.setattr(os, 'close', lambda fd: events.append(('closed', fd)))
    patch.setattr(fcntl, 'ioctl', drop)
    patch.setattr(socket, 'socket', lambda fileno: b if fileno == 1 else None)
    patch.setattr(socket, 'send_fds', send)
    if fault == 'ok':
      scope['send_ai_fd']()
      assert events == ['identity', 'open', 'drop', 'identity', 'send', ('closed', 99)]
    else:
      with pytest.raises((ValueError, PermissionError)):
        scope['send_ai_fd']()
      assert 'send' not in events
      assert ('closed', 99) in events if 'open' in events else not events


@pytest.mark.parametrize('fault', ['ok', 'busy', 'wrong_device', 'no_sudo', 'timeout', 'empty', 'wrong_tag', 'extra', 'no_wrap', 'interrupted',
                                   'release_error', 'close_error', 'rename_open', 'rename_end', 'index_open', 'index_end',
                                   'rename_claim', 'index_claim', 'config_claim', 'endpoint_claim'])
def test_shipped_fd_lifetime_and_fail_closed(worker, monkeypatch, fault):
  events, passed = [], []
  def helper(cmd, **kw):
    assert cmd == ['/usr/bin/sudo', '-n', '/usr/bin/python3', '-I', '-S', '-B', '-c', worker['AI_FD_SOURCE'], 'enx123', *map(str, TARGET)]
    assert kw['stdin'] == kw['stderr'] == subprocess.DEVNULL and kw['timeout'] == 3
    events.append('helper')
    if fault == 'timeout':
      raise subprocess.TimeoutExpired('private', 3)
    if fault != 'empty':
      with open(os.devnull, 'rb') as f:
        socket.send_fds(kw['stdout'], [b'bad' if fault == 'wrong_tag' else b'AI3'], [f.fileno()] * (2 if fault == 'extra' else 1))
    return SimpleNamespace(returncode=int(fault == 'no_sudo'))

  def receive(*args):
    result = recv(*args)
    passed.extend(result[1])
    return result

  class Device:
    def getBusNumber(self): return 1
    def getDeviceAddress(self): return 4
    def getVendorID(self): return IDS[0]
    def getProductID(self): return IDS[1]
    def getDeviceSpeed(self): return 4
    def open(self): pytest.fail('unrestricted open')
    def getConfiguration(self): return 2 if switched('config') else 1
    def getDevice(self): return self
    def claimInterface(self, interface):
      events.append(('claim', interface))
      if fault == 'busy':
        raise OSError(16, 'busy')
    def releaseInterface(self, interface):
      events.append(('release', interface))
      if fault == 'release_error':
        raise OSError('release')

  def close_handle(device):
    device.close()
    os.fstat(passed[0])
    events.append('close')
    if fault == 'close_error':
      raise OSError('close')

  def close_device():
    # Model python-libusb1 3.3.1: the owning device waits for every child callback to return.
    for callback in list(children):
      callback()
      assert callback not in children

  children = []
  def retire(device):
    try:
      close_handle(device)
    finally:
      children.clear()

  def wrap(fd):
    assert passed == [fd] and not os.get_inheritable(fd)
    events.append('wrap')
    device = Device()
    if fault == 'wrong_device':
      device.getVendorID = lambda: 0
    wrapped = SimpleNamespace(getDevice=lambda: device, getConfiguration=device.getConfiguration,
                              claimInterface=device.claimInterface, releaseInterface=device.releaseInterface)
    device.close = weakref.finalize(device, close_device)
    wrapped.close = weakref.finalize(device, retire, device)
    children.append(wrapped.close)
    return wrapped

  @contextmanager
  def context():
    yield SimpleNamespace(getDeviceIterator=lambda **kw: [Device()], wrapSysDevice=None if fault == 'no_wrap' else wrap)

  recv = socket.recv_fds
  monkeypatch.setattr(socket, 'recv_fds', receive)
  monkeypatch.setattr(subprocess, 'run', helper)
  monkeypatch.setitem(sys.modules, 'usb1', SimpleNamespace(USBContext=context, SPEED_SUPER=4))
  def switched(kind):
    return ((fault == f'{kind}_open' and 'wrap' in events) or (fault == f'{kind}_end' and 'close' in events)
            or (fault == f'{kind}_claim' and ('claim', 3) in events))

  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 8 if switched('index') else 7)
  def target(net, ids, *, claimed=False):
    return (*TARGET[:-1], 8) if switched('endpoint') else TARGET
  worker.update(usb_interface=lambda: 'enx456' if switched('rename') else 'enx123', bulk_target=target)
  progress = {}
  def run():
    with worker['bulk_ready'](progress) as stream:
      assert stream.interface == 3
      events.append('ready')
      if fault == 'interrupted':
        raise InterruptedError('cancel')
  if fault in ('ok', 'interrupted', 'release_error', 'close_error', 'rename_end', 'index_end'):
    if fault == 'ok':
      run()
    elif fault == 'interrupted':
      with pytest.raises(InterruptedError):
        run()
    elif fault in ('rename_end', 'index_end'):
      with pytest.raises(ValueError, match='NCM'):
        run()
      assert progress['phase'] == 'bulk_host_release'
    else:
      with pytest.raises(OSError, match=fault.split('_')[0]):
        run()
      assert progress['phase'] == 'bulk_host_release'
    assert not children
    assert events == ['helper', 'wrap', ('claim', 3), 'ready', ('release', 3), 'close']
  else:
    with pytest.raises(RuntimeError, match='Jetson USB open/claim') as failure:
      run()
    assert 'private' not in str(failure.value)
    assert progress == {'phase': 'bulk_host_open'} and 'ready' not in events
    if fault in ('rename_claim', 'index_claim', 'config_claim', 'endpoint_claim'):
      assert not children and events == ['helper', 'wrap', ('claim', 3), ('release', 3), 'close']
    else:
      assert (('claim', 3) in events) == (fault == 'busy')
      assert ('close' in events) == (fault in ('busy', 'wrong_device', 'rename_open', 'index_open'))
  for fd in passed:
    with pytest.raises(OSError):
      os.fstat(fd)


@pytest.mark.parametrize('mode', ['missing', 'prefer', 'wrong_id', 'absent', 'ok'])
def test_ai_fd_opt_in_requires_verified_owner(monkeypatch, mode):
  args = ['bench', '--test-jetlink-home-hud', '--parked-no-research', '--disconnected-bench', '--jetson-ai-fd']
  if mode != 'missing':
    args.append('--prefer-home-bulk' if mode == 'prefer' else '--require-home-bulk')
  monkeypatch.setattr(sys, 'argv', args)
  monkeypatch.setattr(bench, 'agnos_profile', lambda: dict(version='18.4', setup='18.4', bind_sequence='set_adb_after_adbd'))
  monkeypatch.setattr(bench, 'bulk_gadget', lambda: {'wrong_id': (0x1209, 1), 'absent': None}.get(mode, IDS))
  called = []
  monkeypatch.setattr(bench, 'agnos_owner_proof', called.append)
  monkeypatch.setattr(bench, 'run_cli', lambda *_: called.append(bench.JETSON_AI_FD))
  if mode == 'ok':
    bench.main()
    assert called == [3, True]
  else:
    with pytest.raises(SystemExit):
      bench.main()
    assert not called
  assert not bench.JETSON_AI_FD


def test_launcher_during_background_fetch(tmp_path):
  """A simulated updater changes FETCH_HEAD between the ADB and replay launchers."""
  env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
  env.update(PATH=str(tmp_path)+os.pathsep+env['PATH'], GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
  def git(*args):
    return subprocess.check_output(['git', '-c', 'user.name=Offline', '-c', 'user.email=test@example.invalid', *args],
                                   cwd=tmp_path, env=env, text=True).strip()

  git('init', '-q')
  source = tmp_path / 'openpilot/tools/nexo_usb/level5.py'
  source.parent.mkdir(parents=True)
  source.write_text('raise AssertionError("wrong revision")\n')
  git('add', '.')
  git('commit', '-qm', 'base')
  base = git('rev-parse', 'HEAD')
  source.write_text('import sys\nprint("SIMULATED", *sys.argv[1:])\n')
  git('commit', '-qam', 'bench')
  rev = git('rev-parse', 'HEAD')
  ref = 'refs/remotes/origin/research/nexo-overnight-validation'
  git('update-ref', ref, rev)
  (tmp_path / '.git/FETCH_HEAD').write_text(base+'\t\tbranch NEXO\n')
  assert git('rev-parse', 'FETCH_HEAD') == base
  (tmp_path / 'pgrep').write_text('#!/bin/sh\nexit 1\n')
  (tmp_path / 'pgrep').chmod(0o700)
  script = Path(bench.__file__).with_name('home_bench.sh').read_text().replace('/data/openpilot', str(tmp_path))
  script = script.replace('mktemp /tmp/', f'mktemp {tmp_path}/').replace('mktemp "/tmp/', f'mktemp "{tmp_path}/')
  def launch(*args):
    return subprocess.run(['bash', '-c', script, 'home_bench', rev, *args], cwd=tmp_path, env=env, text=True,
                          capture_output=True, timeout=10)
  argv = ('--require-home-bulk', '--jetson-ai-fd')
  result = launch(*argv)
  assert result.returncode == 0, result.stderr
  assert 'SIMULATED --parked-no-research --disconnected-bench --test-jetlink-home-hud --require-home-bulk --jetson-ai-fd' in result.stdout
  assert launch('--prefer-home-bulk', '--jetson-ai-fd').returncode == 64
  assert launch('--require-home-bulk', '--unknown').returncode == 64
  assert launch('--require-home-bulk', '').returncode == 64
  assert launch('--require-home-bulk').returncode == 0
  git('update-ref', ref, base)
  (tmp_path / '.git/FETCH_HEAD').write_text(rev+'\t\tother\n')
  result = launch(*argv)
  assert result.returncode == 65 and 'SIMULATED' not in result.stdout and ref in result.stderr

  # The FE trial has its own explicitly fetched history. Neither a stale
  # overnight ref nor a racing FETCH_HEAD should authorize another commit.
  fe = 'refs/remotes/origin/research/nexo-fe-hud-ai-parity'
  git('update-ref', fe, rev)
  (tmp_path / '.git/FETCH_HEAD').write_text(base+'\t\tbranch NEXO\n')
  result = launch(*argv)
  assert result.returncode == 0 and 'SIMULATED' in result.stdout, result.stderr
  git('update-ref', fe, base)
  git('update-ref', ref, rev)
  result = launch(*argv)
  assert result.returncode == 65 and 'SIMULATED' not in result.stdout and fe in result.stderr


def test_fe_owner_verifies_archive_against_current_branch(tmp_path):
  env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
  env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)

  def git(*args):
    return subprocess.check_output(['git', '-c', 'user.name=Offline', '-c', 'user.email=test@example.invalid', *args],
                                   cwd=tmp_path, env=env, text=True).strip()

  git('init', '-q')
  git('commit', '--allow-empty', '-qm', 'older branch')
  base = git('rev-parse', 'HEAD')
  tools = Path(bench.__file__).parents[1]
  paths = [f'nexo_usb/{k}.py' for k in ('level5', 'agnos_owner', 'agnos_image', 'agnos_session', 'bulk_prebind')]
  paths += [f'jetson/transport/{k}.py' for k in ('base', 'ffs', 'priority', 'protocol', 'watchdog')]
  for name in paths + ['jetson/LICENSE.jetlink', 'jetson/lte_share.py', 'nexo_usb/home_bench.sh']:
    path = tmp_path / 'openpilot/tools' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((tools/name).read_bytes())
  git('add', '.')
  git('commit', '-qm', 'FE bundle')
  rev = git('rev-parse', 'HEAD')
  fe = 'refs/remotes/origin/research/nexo-fe-hud-ai-parity'
  old = 'refs/remotes/origin/research/nexo-overnight-validation'
  git('update-ref', fe, rev)
  git('update-ref', old, base)
  script = (tools/'nexo_usb/home_session.sh').read_text().replace('/data/openpilot', str(tmp_path))
  script = script.replace('mktemp -d /tmp/', f'mktemp -d {tmp_path}/')

  def verify():
    return subprocess.run(['bash', '-c', script, 'home_session', rev, '--verify-only'], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=15)

  result = verify()
  assert result.returncode == 0 and f'verified_commit={rev}' in result.stdout, result.stderr
  git('update-ref', fe, base)
  git('update-ref', old, rev)
  result = verify()
  assert result.returncode == 65 and fe in result.stderr and 'verified_commit' not in result.stdout
  git('update-ref', '-d', fe)
  git('update-ref', '-d', old)
  (tmp_path / '.git/FETCH_HEAD').write_text(rev+'\t\tunrelated\n')
  result = verify()
  assert result.returncode == 65 and 'verified_commit' not in result.stdout
