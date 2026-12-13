"""Model systemd transitions, not real HUD panel, power-cycle or GPU tests."""
import fcntl
import json
import shlex
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import nexo_n16_display_bench as b
from openpilot.tools.jetson import nexo_n16_trt_trial as trial
from openpilot.tools.jetson import nexo_n16_upstream_audit as audit
from openpilot.tools.jetson import nexo_n16_whole_replay as replay

ORIGINAL_TRIAL = trial.trial
MIB = 1024**2
TARGET = 6991 * MIB


@pytest.fixture
def rig(tmp_path, monkeypatch):
  rows = {name: dict.fromkeys(b.FIELDS, '') for name in b.SERVICES}
  for i, (name, row) in enumerate(rows.items()):
    row.update(Id=name, LoadState='loaded', ActiveState='active', SubState='running', MainPID=str(100 + i),
               NRestarts='0', UnitFileState='enabled', MemoryCurrent='999999999')
  rows[b.XORG]['RequiredBy'] = b.HUD
  rows[b.HUD].update(Requires=b.XORG, After=b.XORG)
  for folder in ('cache', 'updates', 'current'):
    (tmp_path / folder).mkdir()
  (tmp_path / 'updates/nexo-ncm.json').write_bytes(b'{}')
  state = SimpleNamespace(root=tmp_path, rows=rows, actions=[], armed=False, allowed=True, boot='first',
                          gain=104, error=False, drop=False)
  def run(*cmd, **kwargs):
    state.actions.append(cmd)
    if cmd[0] == '/usr/bin/touch':
      state.armed = True
    elif cmd[0] == '/usr/bin/unlink':
      state.armed = False
    else:
      assert cmd[0] == b.CONTROL and set(cmd[2:]) <= set(b.WITH_SERVER if getattr(state, 'server_test', False) else b.DISPLAY)
      assert state.armed
      for unit in cmd[2:]:
        if cmd[1] == 'stop':
          rows[unit].update(ActiveState='inactive', SubState='dead', MainPID='0')
          if state.error:
            raise subprocess.TimeoutExpired('systemctl', 5)
          if state.drop:
            state.allowed = False
        else:
          rows[unit].update(ActiveState='active', SubState='running', MainPID='999')
  monkeypatch.setattr(b, 'units', lambda: rows)
  monkeypatch.setattr(b, 'privileged', run)
  monkeypatch.setattr(b, 'ROOT', tmp_path)
  monkeypatch.setattr(b, 'identity', lambda: dict(commit='a'*40, boot=state.boot))
  monkeypatch.setattr(b, 'heartbeat', lambda: b.time.monotonic_ns())
  monkeypatch.setattr(b.time, 'sleep', lambda seconds: None)
  monkeypatch.setattr(b, 'CommaGuard', lambda *args: SimpleNamespace(live_state=lambda: state.allowed))
  monkeypatch.setattr(trial, 'mem_available', lambda: MIB * (6905 + (
    state.gain if rows[b.XORG]['MainPID'] == '0' else 40 if rows[b.BOOT]['MainPID'] == '0' else 0)))
  monkeypatch.setattr(trial, 'readiness', lambda guard: (tmp_path / 'current', b'{}', 2**34, 6905*MIB))
  monkeypatch.setattr(audit, 'check_tactic_trace', lambda *a, **kw: {'target_bytes': TARGET})
  monkeypatch.setattr(trial, 'trial', lambda *a, **kw: pytest.fail('measurement attempted a build'))
  return state


def test_measure_and_recheck_under_lock(rig):
  bench = b.Bench(False)
  assert bench.run()
  assert b.matches(rig.rows, ()) and not rig.armed
  assert bench.report['boot_delta_bytes'] == 40*MIB
  assert bench.report['hud_xorg_delta_bytes'] == 64*MIB
  assert b.eligible(json.loads(bench.path.read_text()), TARGET)
  assert not b.eligible(bench.report, TARGET + 1)
  assert not bench.report['physical_display_verified']
  rig.gain = 60
  with pytest.raises(RuntimeError, match='insufficient'):
    with b.Bench(True).window(TARGET, rig.root / 'current', b'{}'):
      pytest.fail('must not build')
  assert b.matches(rig.rows, ())
  rig.boot = 'reboot'
  assert not b.eligible(bench.report, TARGET)
  rig.actions.clear()
  with pytest.raises(RuntimeError, match='same-boot'):
    with b.Bench(True).window(TARGET, rig.root / 'current', b'{}'):
      pytest.fail('must not build')
  assert not rig.actions


@pytest.mark.parametrize('condition', ['onroad', 'missing', 'other_dependency', 'not_enabled', 'job', 'reserve'])
def test_fail_before_touch(rig, condition, monkeypatch):
  if condition == 'onroad':
    rig.allowed = False
  elif condition == 'missing':
    rig.rows[b.HUD]['Requires'] = ''
  elif condition == 'other_dependency':
    rig.rows[b.XORG]['BoundBy'] = b.SERVER
  elif condition == 'not_enabled':
    rig.rows[b.BOOT]['UnitFileState'] = 'disabled'
  elif condition == 'job':
    rig.rows[b.XORG]['Job'] = '7'
  else:
    monkeypatch.setattr(trial, 'mem_available', lambda: 2**31 - 1)
  with pytest.raises(RuntimeError):
    b.Bench(False).run()
  assert not rig.actions


def test_engine_lock_blocks_measurement(rig):
  with (rig.root / 'cache/nexo-engine-preparation.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    with pytest.raises(BlockingIOError):
      b.Bench(False).run()
  assert not rig.actions


@pytest.mark.parametrize('condition', ['disconnect', 'partial_stop', 'interrupted', 'changed_pid', 'release', 'failed_start'])
def test_recovery(rig, condition, monkeypatch):
  bench = b.Bench(False)
  rig.drop = condition == 'disconnect'
  rig.error = condition == 'partial_stop'
  with pytest.raises((RuntimeError, KeyboardInterrupt, subprocess.TimeoutExpired)):
    with bench.window(TARGET, rig.root / 'current', b'{}'):
      if condition == 'interrupted':
        raise KeyboardInterrupt
      if condition == 'failed_start':
        monkeypatch.setattr(b, 'privileged', lambda *args, **kwargs: None)
      if condition == 'changed_pid':
        rig.rows[b.NCM]['MainPID'] = '444'
      if condition == 'release':
        (rig.root / 'updates/nexo-ncm.json').write_bytes(b'changed')
      bench.check()
  assert not b.eligible(json.loads(bench.path.read_text()), TARGET)
  if condition == 'failed_start':
    assert rig.armed and bench.report['state'] == 'restore_pending'
  else:
    assert b.matches(rig.rows, ())
    assert (b.CONTROL, 'start', *b.DISPLAY) in rig.actions


def test_fallback_runs_only_when_armed(tmp_path):
  marker = tmp_path / 'armed'
  cmd = shlex.split(b.RECOVERY.replace(b.ARM, str(marker)).replace(b.CONTROL, '/bin/echo'))
  assert not subprocess.check_output(cmd)
  marker.touch()
  assert subprocess.check_output(cmd, text=True).split() == ['start', *b.DISPLAY]
  for build in (False, True):
    command = b.transient(build)
    assert '--property=ExecStopPost=' + b.RECOVERY in command
    assert '--property=KillMode=control-group' in command
    assert command.index('/usr/bin/flock') < command.index('/usr/sbin/runuser') < command.index('-m')
    assert '/run/carrot-jetlink-update.lock' in command
    assert command[-1] == ('--build' if build else '--measure')


def test_operator_eof_and_stale_buffer_fail_closed(monkeypatch):
  monkeypatch.setattr(b.os, 'read', lambda *args: b'')
  with pytest.raises(RuntimeError, match='closed'):
    b.heartbeat()
  monkeypatch.setattr(b.os, 'read', lambda *args: b'100\n200\n')
  assert b.heartbeat() == 200
  monkeypatch.setattr(b.time, 'monotonic_ns', lambda: 7_000_000_201)
  with pytest.raises(RuntimeError, match='expired'):
    b.Bench.operator(SimpleNamespace(last_beat=0))


class Engine:
  def __init__(self, offset=0):
    self.offset = offset
    self.arrays = {name: np.zeros((1, 4), np.float16) for name in ('new_img', 'state_data')}
    self.inputs = self.arrays
    self.outputs = {k: np.zeros((1, 4), np.float16) for k in ('outputs', 'next_state_data')}

  def host_input(self, name):
    return self.arrays[name]

  def run(self):
    self.outputs['outputs'][:] = self.arrays['state_data'] + self.arrays['new_img']
    self.outputs['next_state_data'][:] = self.arrays['state_data'] + 1 + self.offset
    return self.outputs


@pytest.mark.parametrize('offset', [0, 1])
def test_full_140_strict_recurrence(tmp_path, offset):
  engine = Engine(offset)
  spec = dict(input_shapes={n: [1, 4] for n in engine.inputs}, output_shapes={n: [1, 4] for n in engine.outputs},
              output_slices={'lanes': [0, 2]}, sha256=trial.MODEL_SHA)
  receipt = dict(whole_plan_built=True, identical_refit={'completed': True}, gpu_inference_verified=True, samples=3)
  replay.capture(engine, tmp_path, spec, receipt)
  assert receipt['state'] == 'running' and receipt['gpu_record']['frames'] == 140
  reference = replay.WholeSession(Engine())
  result = replay.compare(reference, tmp_path, spec, lambda _: None)
  assert result['frames_completed'] == 140
  assert result['stateful_140_frames_verified'] is (offset == 0)
  assert result['policy']['atol'] == 0.005 and result['policy']['rtol'] == 0
  if offset:
    assert result['failure_counts_by_output']['next_state_data'] == 140
    assert result['failure_counts_by_output']['outputs:lanes'] == 139
  with (tmp_path / replay.JOURNAL).open('r+b') as journal:
    journal.truncate(100)
  with pytest.raises((EOFError, ValueError)):
    replay.compare(reference, tmp_path, spec, lambda _: None)


@pytest.mark.parametrize('pause', [False, True])
def test_real_trial_admission_rechecks_memory_and_restores(request, monkeypatch, pause):
  rig = request.getfixturevalue('server_rig' if pause else 'rig')
  from openpilot.tools.jetson import nexo_n16_memory_admission as admission
  from openpilot.tools.jetson import nexo_n16_build_environment as env
  from openpilot.tools.jetson import nexo_n16_driver_trace as driver
  assert b.Bench(False, pause_server=pause).run()
  monkeypatch.setattr(trial, 'trial', ORIGINAL_TRIAL)
  monkeypatch.setattr(trial, 'ROOT', rig.root)
  monkeypatch.setattr(trial, 'readiness', lambda guard, **kw: (rig.root/'current', b'{}', 2**34, 6905*MIB))
  monkeypatch.setattr(audit, 'check_tactic_trace', lambda *args: {'target_bytes': TARGET, 'minimum_available_bytes': 2000*MIB})
  monkeypatch.setattr(driver, 'reclaim_supervisor', lambda *args: {})
  monkeypatch.setattr(env, 'bench_snapshot', dict)
  def blocked(guard, seconds, *, target, **kw):
    assert b.matches(rig.rows, b.WITH_SERVER if pause else b.DISPLAY) and guard() is True
    assert target == TARGET and trial.MEMORY_FLOOR == 2**31
    return {'status': 'blocked_memory_start_reserve'}
  monkeypatch.setattr(admission, 'wait_for_reserve', blocked)
  bench = b.Bench(True, pause_server=pause)
  assert not bench.run()
  assert bench.report['trial_state'] == 'blocked_preflight'
  assert b.matches(rig.rows, ()) and not rig.armed
  assert not list((rig.root/'cache').glob('nexo-n16-trial-*'))


def test_first_measurement_cannot_be_skipped(rig):
  with pytest.raises(RuntimeError, match='same-boot'):
    with b.Bench(True).window(TARGET, rig.root / 'current', b'{}'):
      pytest.fail('missing proof')
  assert not rig.actions


def test_unknown_service_response_rejected(monkeypatch):
  monkeypatch.setattr(b.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='LoadState=loaded\nId=bad.service'))
  with pytest.raises(RuntimeError, match='Incomplete'):
    b.units()


def test_no_capture_without_refit(tmp_path):
  with pytest.raises(RuntimeError, match='smoke'):
    replay.capture(None, tmp_path, {}, {'whole_plan_built': False})
  assert not list(tmp_path.iterdir())


def test_lean_relay_exec_heartbeat_and_child_status():
  # Exercise the real exec and pipe without sudo, systemd, SSH or a model.
  import sys
  script = """
from openpilot.tools.jetson import nexo_n16_display_bench as bench
import sys
bench.transient = lambda build: [sys.executable, '-B', '-c', sys.argv[1]]
bench.launch(False)
"""
  observer = """
import sys, time
a, b, c = (int(sys.stdin.buffer.readline()) for _ in range(3))
assert a < b < c <= time.monotonic_ns()
sys.exit(13)
"""
  # Keep operator stdin open throughout the heartbeat check.
  with subprocess.Popen([sys.executable, '-B', '-c', script, observer], stdin=subprocess.PIPE) as proc:
    try:
      assert proc.wait(timeout=12) == 13
    finally:
      if proc.poll() is None:
        proc.kill()


def test_shim_ssh_hangup_closes_heartbeat(monkeypatch):
  import os
  from openpilot.tools.jetson import nexo_n16_heartbeat as relay
  read, write = os.pipe()
  poll = SimpleNamespace(register=lambda *args: None, poll=lambda timeout: [(0, 16)])
  monkeypatch.setattr(relay.select, 'poll', lambda: poll)
  monkeypatch.setattr(relay.os, 'waitpid', lambda pid, flags: (pid, 0))
  try:
    assert relay.relay(os.getppid(), 300, write) == 1
    os.set_blocking(read, False)
    assert os.read(read, 64) == b''
  finally:
    os.close(read)


def test_whole_import_excludes_split_diagnostics():
  import sys
  script = """
import sys
from openpilot.tools.jetson import nexo_n16_trt_trial
assert not any('openpilot.tools.jetson.nexo_n16_' + k in sys.modules
               for k in ('precision_origin', 'integrated_precision', 'conv_isolated', 'split_gpu'))
assert 'tensorrt' not in sys.modules and 'onnxruntime' not in sys.modules
"""
  subprocess.run([sys.executable, '-B', '-c', script], check=True, timeout=12)


def test_device_shortfall_cannot_be_credited_with_pss_or_service_charges():
  result = b.evaluate(dict(target_bytes=7330672640, before={'available_bytes': [7255478272, 7254712320, 7252881408]},
                           boot_paused={'available_bytes': [7295340544, 7294685184, 7292260352]},
                           display_paused={'available_bytes': [7326195712, 7324278784, 7324884992]}))
  assert result['shortfall_bytes'] == 6393856
  assert result['gain_lower_bound_bytes'] == 68800512
  assert not result['target_observed']


def test_lean_accounting_separates_retained_services_and_preserves_history(rig, monkeypatch):
  prior = rig.root / 'cache/nexo-n16-display-measure.json'
  prior.write_bytes(b'original')
  monkeypatch.setattr(b, 'pss_snapshot', lambda pid: {'Rss_bytes': 2*MIB, 'Pss_bytes': pid * 1024})
  bench = b.Bench(False, 987)
  assert bench.run() and prior.read_bytes() == b'original'
  receipt = json.loads(bench.path.read_text())
  for key in ('before', 'boot_paused', 'display_paused', 'after'):
    stage = receipt[key]
    assert stage['process_bytes']['launcher']['Pss'] == 987 * 1024
    assert stage['process_bytes']['supervisor']['Rss'] == 2*MIB
  assert set(receipt['display_paused']['retained_services']) == {b.SERVER, b.NCM, b.WIFI}
  assert b.summary(receipt)['display_paused']['pss_mib']['launcher'] == 0.96
  assert receipt['ready_for_build_check']
  assert not b.eligible(dict(receipt, profile='old'), TARGET)


@pytest.mark.parametrize('window,ok', [
  ([0, 20, 50, 70, 91, 92, 91], True),
  ([95, 97, 98, 98, 98, 98, 84], False),
  ([95, 97, 98, 98, 98, 89, 98], False),
])
def test_only_fixed_settled_tail_qualifies(rig, monkeypatch, window, ok):
  readings = iter(window)
  def sleep(_):
    if rig.rows[b.XORG]['MainPID'] == '0':
      rig.gain = next(readings)
  rig.gain = next(readings)
  monkeypatch.setattr(b.time, 'sleep', sleep)
  monkeypatch.setattr(b, 'pss_snapshot', lambda _: {'available': False})
  bench = b.Bench(False)
  assert bench.run() and b.matches(rig.rows, ())
  report = bench.report
  assert report['ready_for_build_check'] is ok
  assert [v['available_bytes'] // MIB - 6905 for v in report['display_paused']['timeline']] == window
  assert b.summary(report)['display_paused']['pss_mib']['supervisor'] is None
  report['display_paused']['timeline'].pop()
  assert not b.eligible(report, TARGET)


@pytest.fixture
def server_rig(rig, monkeypatch):
  rig.server_test = True
  rig.rows[b.SERVER].update(After=b.NCM)
  rig.extra = 19
  rig.network = (1, 0, 0, 0, ())
  previous = trial.mem_available
  monkeypatch.setattr(trial, 'mem_available', lambda: previous() + (rig.extra * MIB if rig.rows[b.SERVER]['MainPID'] == '0' else 0))
  monkeypatch.setattr(b, 'network_identity', lambda *_: rig.network)
  monkeypatch.setattr(b, 'listener_matches', lambda pid: pid == int(rig.rows[b.SERVER]['MainPID']))
  monkeypatch.setattr(b, 'verify_server_config', lambda: None)
  rig.gain = 80
  return rig


def test_server_separate_measurement_and_live_recheck(server_rig):
  rig = server_rig
  old = b.Bench(False).proof
  old.write_bytes(b'original display receipt')
  bench = b.Bench(False, pause_server=True)
  assert bench.run() and old.read_bytes() == b'original display receipt'
  data = json.loads(bench.proof.read_text())
  assert data['server_delta_bytes'] == data['server_gain_lower_bound_bytes'] == 19 * MIB
  assert data['ready_for_build_check'] and data['network_unchanged'] and data['listener_restored']
  assert b.summary(data)['server_paused']['min_mib'] == 7004
  assert b.eligible(data, TARGET, True) and not b.eligible(data, TARGET)
  for key in ('listener_stopped', 'listener_restored', 'network_unchanged'):
    assert not b.eligible(dict(data, **{key: False}), TARGET, True)
  assert [action[2:] for action in rig.actions if action[0] == b.CONTROL] == [(b.BOOT,), (b.HUD, b.XORG), (b.SERVER,), b.WITH_SERVER]
  rig.extra = 5
  with pytest.raises(RuntimeError, match='insufficient'):
    with b.Bench(True, pause_server=True).window(TARGET, rig.root / 'current', b'{}'):
      pytest.fail('lost headroom')
  assert not rig.armed and b.matches(rig.rows, ())


@pytest.mark.parametrize('cause', ['no_gain', 'shortfall', 'wrong_boot', 'tampered_tail'])
def test_server_no_admission(server_rig, cause):
  rig = server_rig
  if cause == 'no_gain':
    rig.gain, rig.extra = 110, 0
  if cause == 'shortfall':
    rig.extra = 5
  bench = b.Bench(False, pause_server=True)
  assert bench.run()
  data = bench.report
  if cause == 'wrong_boot':
    rig.boot = 'next'
  if cause == 'tampered_tail':
    data['server_paused']['timeline'][-1]['available_bytes'] = 1
  assert not b.eligible(data, TARGET, True)


@pytest.mark.parametrize('cause', ['disconnect', 'killed', 'wifi_pid', 'ncm_restart', 'carrier', 'ram', 'listener_loss', 'ssh_eof'])
def test_server_recovery_does_not_depend_on_operator(server_rig, cause, monkeypatch):
  rig = server_rig
  bench = b.Bench(False, pause_server=True)
  with pytest.raises((RuntimeError, KeyboardInterrupt)):
    with bench.window(TARGET, rig.root / 'current', b'{}'):
      assert b.matches(rig.rows, b.WITH_SERVER)
      if cause == 'disconnect':
        rig.allowed = False
      if cause == 'killed':
        raise KeyboardInterrupt
      if cause == 'wifi_pid':
        rig.rows[b.WIFI]['MainPID'] = '321'
      if cause == 'ncm_restart':
        rig.rows[b.NCM]['NRestarts'] = '1'
      if cause == 'carrier':
        rig.network = (1, 1, 0, 1, ())
      if cause == 'ram':
        monkeypatch.setattr(trial, 'mem_available', lambda: 2**31 - 1)
      if cause == 'listener_loss':
        clock = iter([0, 31])
        monkeypatch.setattr(b, 'time', SimpleNamespace(monotonic=lambda: next(clock)))
        monkeypatch.setattr(b, 'listener_matches', lambda _: False)
        raise RuntimeError('abort during build')
      if cause == 'ssh_eof':
        monkeypatch.setattr(b, 'heartbeat', lambda: (_ for _ in ()).throw(RuntimeError('EOF')))
      bench.check()
  assert b.matches(rig.rows, ()) and (b.CONTROL, 'start', *b.WITH_SERVER) in rig.actions
  assert rig.armed == (cause == 'listener_loss')
  assert not b.eligible(json.loads(bench.proof.read_text()), TARGET, True)


@pytest.mark.parametrize('cause', [*b.PROPAGATES, 'After', 'UnitFileState', 'listener'])
def test_server_preconditions_prevent_any_stop(server_rig, monkeypatch, cause):
  if cause == 'listener':
    monkeypatch.setattr(b, 'listener_matches', lambda _: False)
  else:
    server_rig.rows[b.SERVER][cause] = b.WIFI
  with pytest.raises(RuntimeError):
    b.Bench(False, pause_server=True).run()
  assert not server_rig.actions


def test_server_fallback_is_armed_and_fixed(tmp_path):
  command = b.transient(True, True)
  assert '--pause-jetlink' in command
  hook = next(arg.split('=', 2)[-1] for arg in command if arg.startswith('--property=ExecStopPost='))
  marker = tmp_path / 'armed'
  cmd = shlex.split(hook.replace(b.ARM, str(marker)).replace(b.CONTROL, '/bin/echo'))
  assert not subprocess.check_output(cmd)
  marker.touch()
  assert subprocess.check_output(cmd, text=True).split() == ['start', *b.WITH_SERVER]


def test_listener_requires_server_pid_and_local_ncm(monkeypatch):
  reply = 'LISTEN 0 5 192.168.100.250%enx1:5599 0.0.0.0:* users:(("python",pid=123,fd=3))'
  monkeypatch.setattr(b.subprocess, 'check_output', lambda *args, **kw: reply)
  assert b.listener_matches(123) and not b.listener_matches(12) and not b.listener_matches(0)
  reply = reply.replace('192.168.100.250', '0.0.0.0')
  assert not b.listener_matches(123)
  reply = ''
  assert b.listener_matches(0) and not b.listener_matches(123)


def test_server_ncm_evidence(rig, monkeypatch):
  from openpilot.tools.jetson import protected_ncm as ncm
  monkeypatch.setattr(ncm, 'RUN', rig.root)
  evidence = rig.root / 'nexo-ncm-status.json'
  status = dict(state='ready', carrier='1', worker_pid=int(rig.rows[b.NCM]['MainPID']), updated=b.time.monotonic(),
                ready_recoveries=0, interface_changes=0, interface_index=9, carrier_loss_observations=0, configuration=ncm.signature({}))
  evidence.write_text(json.dumps(status))
  assert b.network_identity(rig.rows, b'{}')[:4] == (9, 0, 0, 0)
  for key, value in [('carrier', '0'), ('worker_pid', 5), ('updated', 0), ('configuration', 'wrong')]:
    evidence.write_text(json.dumps(dict(status, **{key: value})))
    with pytest.raises(RuntimeError):
      b.network_identity(rig.rows, b'{}')


def test_server_must_restart_in_display_only(monkeypatch):
  raw = 'NEXO_JETLINK_DISPLAY_ONLY=1 NEXO_JETLINK_TRANSPORT=ncm-tcp'
  monkeypatch.setattr(b.subprocess, 'check_output', lambda *args, **kw: raw)
  b.verify_server_config()
  raw += ' NEXO_JETLINK_DISPLAY_ONLY=0'
  with pytest.raises(RuntimeError):
    b.verify_server_config()


@pytest.mark.parametrize('scenario', ['settles', 'drifting', 'disconnect', 'floor', 'timeout'])
def test_jetlink_extended_window(server_rig, scenario, monkeypatch):
  rig = server_rig
  # First seven values are from 2c0caae on the detached Jetson. Extensions are synthetic.
  first = [7014.86, 7015.52, 7014.86, 7016.14, 7016.11, 7011.03, 7008.95]
  readings = first + ([7008 - i/4 for i in range(8)] if scenario == 'drifting' else [7008.5, 7008.8, 7008.9])
  original = trial.mem_available
  tick = 0

  def sample():
    if rig.rows[b.SERVER]['MainPID'] != '0':
      return original()
    if tick >= 7 and scenario == 'floor':
      return 2**31 - 1
    return round(readings[tick] * MIB)

  def sleep(_):
    nonlocal tick
    if rig.rows[b.SERVER]['MainPID'] == '0':
      tick += 1
      if tick == 7 and scenario == 'disconnect':
        rig.allowed = False

  monkeypatch.setattr(trial, 'mem_available', sample)
  monkeypatch.setattr(b.time, 'sleep', sleep)
  monkeypatch.setattr(b.time, 'monotonic', lambda: tick + (21 if tick >= 7 and scenario == 'timeout' else 0))
  monkeypatch.setattr(b, 'meminfo_bytes', lambda **kw: {'Cached_bytes': tick * MIB})
  bench = b.Bench(False, pause_server=True)
  if scenario in ('disconnect', 'floor'):
    with pytest.raises(RuntimeError, match='reserve lost'):
      bench.run()
    assert not b.eligible(bench.report, TARGET, True)
  else:
    assert bench.run()
    report = bench.report
    trace = report['server_paused']['stability']
    assert trace['host_delta_bytes']['Cached_bytes'] == tick * MIB
    assert trace['cause_confirmed'] is False
    assert report['ready_for_build_check'] is (scenario == 'settles')
    if scenario == 'settles':
      assert trace['extra_samples'] == 2
      tick = 0  # Build admission starts a separate live observation.
      with b.Bench(True, pause_server=True).window(TARGET, rig.root / 'current', b'{}'):
        assert b.matches(rig.rows, b.WITH_SERVER)
    else:
      reason = 'continuous_decline' if scenario == 'drifting' else 'settle_timeout'
      assert trace['extra_samples'] == (8 if scenario == 'drifting' else 1)
      rig.actions.clear()
      with pytest.raises(RuntimeError, match=reason):
        with b.Bench(True, pause_server=True).window(TARGET, rig.root / 'current', b'{}'):
          pytest.fail('unsafe entry')
      assert not rig.actions
  assert b.matches(rig.rows, ()) and not rig.armed


def test_settle_exact_boundaries():
  assert b.stability_issue([0, 4*MIB, 1, 2]) is None
  assert b.stability_issue([0, 4*MIB + 1, 1, 2]) == 'spread_over_4MiB'
  assert b.stability_issue([4, 3, 2, 1]) == 'continuous_decline'
