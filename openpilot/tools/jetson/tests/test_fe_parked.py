"""Simulated NEXO FE and Jetson. No vehicle, USB, SSH or GPU access."""
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import fe_study as study, nexo_n16_candidate_supervisor as supervisor, snapshot
from openpilot.tools.jetson.tests import test_fe_study
from openpilot.tools.nexo_usb import fe_bench as cli

runtime = test_fe_study.runtime


class Feed(dict):
  def __init__(self):
    super().__init__(
      carState=SimpleNamespace(canValid=True, canTimeout=False, standstill=True, vEgo=0., vEgoRaw=0., gasPressed=False,
                               gearShifter='park', parkingBrake=True),
      selfdriveState=SimpleNamespace(enabled=False, active=False),
      controlsState=SimpleNamespace(deprecated=SimpleNamespace(enabled=False)),
      carControl=SimpleNamespace(enabled=False, latActive=False, longActive=False),
      deviceState=SimpleNamespace(started=True),
      pandaStates=[SimpleNamespace(controlsAllowed=False, ignitionLine=True, ignitionCan=False, pandaType='cuatro', harnessStatus='normal')])
    self.simulation = False
    self.seen, self.valid, self.alive = (dict.fromkeys(self, True) for _ in range(3))
    self.update(50)

  def update(self, timeout):
    now = time.monotonic()
    self.logMonoTime = dict.fromkeys(self, int(now * 1e9))
    self.recv_time = dict.fromkeys(self, now)
    self.updated = dict.fromkeys(self, True)


@pytest.fixture
def guard(monkeypatch):
  monkeypatch.setattr(snapshot, 'current_nexo', lambda cp: cp == b'fe')
  for name in ('SIMULATION', 'REPLAY'):
    monkeypatch.delenv(name, raising=False)
  probe = SimpleNamespace(UDC=Path('usb'), read=lambda p: 'configured' if p.name == 'state' else 'super-speed')
  net = ('11', '1', '4')
  check = SimpleNamespace(ai_flags=lambda: ('0', '1', '없음'), usb=lambda: net, link_identity=lambda: (net, {'100'}, 123, 'session'))
  return cli.ParkedGuard(probe, check, SimpleNamespace(get=lambda k: b'fe', get_bool=lambda k: False), Feed())


@pytest.mark.parametrize('service,key,value', [
  ('carState', 'gearShifter', 'drive'), ('carState', 'parkingBrake', False), ('carState', 'parkingBrake', None),
  ('carState', 'canValid', False), ('carState', 'canTimeout', True), ('carState', 'gasPressed', True),
  ('carState', 'vEgo', float('nan')), ('carState', 'vEgoRaw', .01), ('carState', 'standstill', False),
  ('selfdriveState', 'active', True), ('selfdriveState', 'enabled', True), ('controlsState', 'enabled', True),
  ('carControl', 'enabled', True), ('carControl', 'latActive', True), ('carControl', 'longActive', True),
  ('deviceState', 'started', False), ('pandaStates', 'controlsAllowed', True), ('pandaStates', 'ignitionLine', False),
  ('pandaStates', 'pandaType', 'unknown'), ('pandaStates', 'harnessStatus', 'notConnected'),
])
def test_withdraw_park(guard, service, key, value):
  guard()
  target = guard.sm[service]
  if service == 'pandaStates':
    target = target[0]
  if service == 'controlsState':
    target = target.deprecated
  setattr(target, key, value)
  with pytest.raises(cli.Stop):
    guard()


@pytest.mark.parametrize('service', cli.PARK_SERVICES)
@pytest.mark.parametrize('attr', ['valid', 'seen', 'alive', 'logMonoTime', 'recv_time'])
def test_required_signals(service, attr):
  sm = Feed()
  getattr(sm, attr)[service] = 0
  with pytest.raises(cli.Stop, match=service):
    cli.parked_sample(sm, time.monotonic())


@pytest.mark.parametrize('change', ['hud', 'listener', 'usb', 'car', 'mode', 'flag', 'udc', 'simulation', 'gap', 'repeat'])
def test_session_changes(guard, change):
  guard()
  if change == 'hud':
    guard.check.link_identity = lambda: None
  elif change == 'listener':
    previous = guard.identity
    guard.check.link_identity = lambda: (previous[0], {'new'}, *previous[2:])
  elif change == 'usb':
    guard.check.usb = lambda: ('11', '1', '5')
  elif change == 'car':
    guard.params.get = lambda _: b'wrong'
  elif change == 'mode':
    guard.check.ai_flags = lambda: ('1', '0', '없음')
  elif change == 'flag':
    guard.check.ai_flags = lambda: ('0', '1', '있음')
  elif change == 'udc':
    guard.probe.read = lambda _: 'disconnected'
  elif change == 'simulation':
    guard.sm.simulation = True
  elif change == 'gap':
    guard.last -= 1.
  else:
    guard.sm.update = lambda timeout: None
  with pytest.raises(cli.Stop):
    guard(True)


def test_brake_release_during_stalled_exchange(guard):
  guard.start()
  calls = []
  def sample():
    if calls:
      guard.sm['carState'].parkingBrake = False
    calls.append(None)
    guard()
  with subprocess.Popen([sys.executable, '-ISB', '-c', 'import time; time.sleep(5)'],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as peer:
    try:
      with pytest.raises(cli.Stop, match='주차 브레이크'):
        cli.exchange(peer, b'x'*100000, sample, 2, parked=True)
    finally:
      peer.kill()


@pytest.mark.parametrize('flag', ['--inspect-fe', '--run-fe-synthetic', '--wait-memory', '--wait-offroad',
                                  '--disconnected-bench', '--paced-9001'])
def test_parked_mode_is_exclusive(monkeypatch, flag):
  monkeypatch.setattr(sys, 'argv', ['bench', 'a'*40, '--inspect-parked', flag])
  with pytest.raises(SystemExit) as caught:
    cli.main()
  assert caught.value.code == 2


@pytest.fixture
def observed(runtime, monkeypatch):
  def forbidden(*args, **kwargs):
    pytest.fail('parked observation reached a protected action')
  for name in ('reverse', 'worker', 'study', 'supervise', 'inspect_memory'):
    monkeypatch.setattr(study, name, forbidden)
  monkeypatch.setattr(study.fe_gelu, 'release_unused', forbidden)
  monkeypatch.setattr(study.fcntl, 'flock', forbidden)
  monkeypatch.setattr(study, 'host_boot', lambda: 'missing')
  memory = {'MemAvailable_bytes': supervisor.START_MIN, 'MemTotal_bytes': 8 << 30}
  real_wait = supervisor.wait_for_headroom
  monkeypatch.setattr(supervisor, 'wait_for_headroom', lambda *a, **kw: real_wait(*a, read=lambda: memory, **kw))
  answer = dict(ok=True, offroad_allowed=False, comma_state=dict(IsOffroad='0', IsOnroad='1', JetlinkEnabled=False))
  monkeypatch.setattr(study, '_reverse_probe', lambda *, state_only: answer if state_only else forbidden())
  return answer, memory


def test_parked_result_is_not_offroad(runtime, observed, capsys):
  study.parked_main()
  reply = json.loads(capsys.readouterr().out)
  assert reply['memory_samples'] == reply['stable_samples'] == 3
  assert reply['phase'] == 'parked_observed'
  assert not list((runtime/'cache').iterdir())
  cli.summarize_parked(reply)
  with pytest.raises(cli.Stop):
    cli.summarize(reply, False)
  for key in ('synthetic_passed', 'build_started', 'driving_approved', 'reverse_offroad', 'production_cache_published'):
    with pytest.raises(cli.Stop):
      cli.summarize_parked({**reply, key: True})


@pytest.mark.parametrize('fault,reason', [('offroad', 'REVERSE_STATE_CHANGED'), ('jetlink', 'REVERSE_STATE_CHANGED'),
                                         ('reverse', 'REVERSE_SSH_FAILED'), ('disconnect', 'INSTALL_OR_LINK'),
                                         ('ram', 'blocked_memory_start_reserve'), ('disk', 'blocked_disk_reserve'),
                                         ('module', 'MISSING_PACKAGES'), ('update', 'INSTALL_OR_LINK')])
def test_parked_stop_conditions(runtime, observed, fault, reason, monkeypatch, capsys):
  answer, memory = observed
  if fault == 'offroad':
    answer['offroad_allowed'] = True
  elif fault == 'jetlink':
    answer['comma_state']['JetlinkEnabled'] = True
  elif fault == 'reverse':
    def missing(**kwargs):
      raise study.Blocked('REVERSE_IDENTITY_MISSING')
    monkeypatch.setattr(study, '_reverse_probe', missing)
  elif fault == 'disconnect':
    monkeypatch.setattr(study.select, 'select', lambda *_: ([0], [], []))
  elif fault == 'ram':
    memory['MemAvailable_bytes'] = 6546 << 20
    monkeypatch.setattr(supervisor, 'available', lambda: 6546 << 20)
    monkeypatch.setattr(supervisor, 'MAX_WAIT_S', .002)
  elif fault == 'disk':
    monkeypatch.setattr(study.shutil, 'disk_usage', lambda _: SimpleNamespace(free=supervisor.DISK_MIN-1))
  elif fault == 'module':
    monkeypatch.setattr(study.importlib.util, 'find_spec', lambda _: None)
  else:
    (runtime/'updates/nexo-install-transaction.json').touch()
  study.parked_main()
  reply = json.loads(capsys.readouterr().out)
  with pytest.raises(cli.Stop, match=reason):
    cli.summarize_parked(reply)
  output = capsys.readouterr().out
  if fault == 'ram':
    assert '부족 110 MiB' in output
  if fault == 'reverse':
    assert 'REVERSE_IDENTITY_MISSING' in output and '가용 RAM' in output
  assert not list((runtime/'cache').iterdir())


def test_state_only_reverse_cannot_approve_offroad(tmp_path, monkeypatch):
  key = tmp_path/'cache/nexo-ai-ssh/id_ed25519'
  key.parent.mkdir(parents=True)
  key.touch()
  monkeypatch.setattr(study, 'ROOT', tmp_path)
  monkeypatch.setattr(study.ssh_preflight, 'inventory', lambda *args: {'port': 8022})
  def probe(target, identity, *, live_port):
    assert target == 'comma@192.168.100.127' and identity == str(key) and live_port == 8022
    return dict(ok=True, offroad_allowed=False)
  monkeypatch.setattr(study.ssh_preflight, 'probe', probe)
  assert not study._reverse_probe(state_only=True)['offroad_allowed']
  with pytest.raises(study.Blocked, match='OFFROAD_DENIED'):
    study.reverse(8022)


@pytest.mark.parametrize('change', [False, True])
def test_pinned_parked_inspection_dispatch(guard, monkeypatch, change):
  from contextlib import contextmanager
  from openpilot.selfdrive.carrot.server.services import hud_update_safety
  from openpilot.selfdrive.modeld.jetlink import spec
  monkeypatch.setitem(sys.modules, 'openpilot.cereal', SimpleNamespace(messaging=SimpleNamespace(SubMaster=lambda *a, **kw: guard.sm)))
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', SimpleNamespace(Params=lambda: guard.params))
  monkeypatch.setattr(hud_update_safety, 'STABLE_PARK_S', 0.)
  def digest(path):
    if change:
      guard.sm['carState'].parkingBrake = False
    return cli.MODEL, 1
  monkeypatch.setattr(spec, 'sha256_file', digest)
  guard.probe.ssh_command = lambda _: ['ssh']
  guard.probe.require_usb_route = lambda iface: iface == 'usb0'
  responses = []
  @contextmanager
  def child(cmd):
    assert not change and 'False, False, parked=True)' in cmd[-1]
    yield 'peer'
  guard.probe.child = child
  def exchange(peer, data, monitor, timeout, *, parked):
    assert parked and peer == 'peer' and timeout == 180 and data == b'payload'
    monitor()
    return 'observed'
  monkeypatch.setattr(cli, 'exchange', exchange)
  monkeypatch.setattr(cli, 'summarize_parked', responses.append)
  if change:
    with pytest.raises(cli.Stop, match='주차 브레이크'):
      cli.inspect_parked(guard.probe, guard.check, b'payload')
    assert not responses
  else:
    cli.inspect_parked(guard.probe, guard.check, b'payload')
    assert responses == ['observed']
