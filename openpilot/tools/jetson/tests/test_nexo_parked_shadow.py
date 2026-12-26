"""Read-only FE observation and isolated replay. No vehicle, device or attached Camera required."""
import ast
import base64
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
import shlex
import struct
import sys
import threading
import time
from types import SimpleNamespace as NS
import zlib

import numpy as np
import pytest

from openpilot.tools.nexo_usb import parked_shadow as p


class SM(dict):
  def __init__(self):
    super().__init__(carState=NS(gearShifter='park', standstill=True, canValid=True, gasPressed=False, vEgo=0.),
                     controlsState=NS(deprecated=NS(enabled=False)), selfdriveState=NS(enabled=False, active=False),
                     carControl=NS(enabled=False, latActive=False, longActive=False),
                     managerState=NS(processes=[NS(name='modeld', running=True, shouldBeRunning=True)]),
                     deviceState=NS(started=True),
                     pandaStates=[NS(pandaType='redPanda', controlsAllowed=False, ignitionLine=True, ignitionCan=False)],
                     liveCalibration=NS(calStatus='calibrated', calPerc=100, validBlocks=5, rpyCalib=[0., 0., 0.]),
                     modelV2=NS(frameId=400), roadCameraState=NS(frameId=401), cameraOdometry=NS(frameId=400))
    self.recv_time = dict.fromkeys(p.SERVICES, 2.)
    self.logMonoTime = dict.fromkeys(p.SERVICES, 2_000_000_000)
    self.seen = dict.fromkeys(p.SERVICES, True)
    self.valid = self.seen.copy()
    self.updated = self.seen.copy()

  def update(self, ms):
    pass


def test_fresh():
  p.fresh(SM(), 2.1)


@pytest.mark.parametrize('service', p.SERVICES)
@pytest.mark.parametrize('field', ['seen', 'valid', 'recv_time', 'logMonoTime'])
def test_stale_rejected(field, service):
  sm = SM()
  getattr(sm, field)[service] = 0
  with pytest.raises(ValueError, match=service):
    p.fresh(sm, 2.1)


@pytest.mark.parametrize('name,attr,value', [
  ('carState', 'gearShifter', 'drive'), ('carState', 'gearShifter', 'reverse'), ('carState', 'standstill', False),
  ('carState', 'gasPressed', True), ('carState', 'canValid', False), ('carState', 'vEgo', float('nan')),
  ('carState', 'vEgo', -.1), ('selfdriveState', 'active', True), ('selfdriveState', 'enabled', True),
  ('controlsState', 'deprecated', NS(enabled=True)), ('carControl', 'latActive', True), ('carControl', 'longActive', True),
  ('managerState', 'processes', []), ('deviceState', 'started', False),
  ('carControl', 'enabled', True), ('liveCalibration', 'calStatus', 'uncalibrated'),
  ('liveCalibration', 'rpyCalib', []), ('liveCalibration', 'rpyCalib', [0., float('inf'), 0.])])
def test_control_loss(name, attr, value):
  sm = SM()
  setattr(sm[name], attr, value)
  with pytest.raises(ValueError):
    p.fresh(sm, 2.1)


@pytest.mark.parametrize('on,off,legacy', [(False, True, False), (True, True, False), (False, False, False), (True, False, True)])
def test_park_requires_onroad(on, off, legacy, monkeypatch):
  monkeypatch.setattr(p, 'no_external', lambda: None)
  params = NS(get_bool=dict(IsOnroad=on, IsOffroad=off, NexoJetsonUsb=legacy).__getitem__)
  with pytest.raises(ValueError, match='onroad'):
    p.parked(params, SM())


def test_no_external_rejects_broken_link(tmp_path, monkeypatch):
  path = tmp_path/'marker'
  path.symlink_to('missing')
  monkeypatch.setattr(p, 'MARKER', path)
  with pytest.raises(ValueError, match='External AI'):
    p.no_external()


def test_wait_does_not_switch_after_drive(monkeypatch):
  monkeypatch.setattr(p, 'no_external', lambda: None)
  sm = SM()
  sm['carState'].gearShifter = 'drive'
  with pytest.raises(ValueError, match='Park lost'):
    p.wait_offroad(NS(get_bool=lambda _: False), sm, {}, 7)


class Camera:
  width, height, stride, uv_offset, buffer_len = 4, 2, 4, 8, 12

  def __init__(self, state='', offset=0):
    self.state, self.offset, self.i = state, offset, 0
    self.data = bytearray(12)

  def recv(self, ms):
    self.i += 1
    self.frame_id = self.i + (1 if self.state == 'skip' and self.i >= 10 else 0)
    self.timestamp_sof = self.i*50_000_000 + self.offset
    self.timestamp_eof = self.timestamp_sof + 1_000_000
    if self.state != 'frozen':
      self.data[1] = self.i
    buf = NS(frame_id=self.frame_id, width=self.width, height=2, stride=4, uv_offset=8, data=self.data)
    if self.state == 'replaced':
      buf.frame_id += 1
    if self.state == 'layout':
      buf.stride = 7
    return None if self.state == 'timeout' else buf


@pytest.mark.parametrize('fault', ['ok', 'single', 'skew', 'skip', 'stale', 'timeout', 'layout', 'frozen', 'replaced', 'control'])
def test_capture_boundaries(fault, monkeypatch):
  a = Camera(fault)
  b = a if fault == 'single' else Camera(offset=16_000_000 if fault == 'skew' else 0)
  streams = [(a, False), (b, True)]
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: a.timestamp_eof + (160_000_000 if fault == 'stale' else 0))
  n = 1 if a is b else 2
  raw = bytearray(p.COUNT*n*12)
  def check():
    if fault == 'control' and a.i == 8:
      raise ValueError('control')
  if fault not in ('ok', 'single'):
    with pytest.raises(ValueError):
      p.collect(streams, (4, 2, 12, n), check, raw)
    return
  record = p.collect(streams, (4, 2, 12, n), check, raw)
  assert record['frames'] == a.i == 24 and record['wide'] == (n == 2)
  assert list(raw[1::n*12]) == list(range(1, 25))


@pytest.fixture(scope='module')
def source():
  wrapper = p.replay_source('ab'*32)
  assert len(shlex.quote(wrapper)) < 120500
  literal, = [n.value for n in ast.walk(ast.parse(wrapper)) if isinstance(n, ast.Constant) and isinstance(n.value, bytes)]
  source = zlib.decompress(base64.b64decode(literal, validate=True)).decode()
  scope = {}
  exec(source.removesuffix('host_main(NATIVE_USB)\n'), scope)
  return scope


def test_jetson_worker_isolated(source):
  assert source['PARKED_REPLAY'].digest == 'ab'*32
  assert source['JETLINK_FUSED'] and source['JETLINK_POLICY'] and not source['JETLINK_PANEL']
  assert not source['JETLINK_SOAK'] and 'start_panel' not in source
  assert {'host', 'watch', 'reverse_offroad', 'monitor_resident', 'usb_interface', 'take_research_lock'} <= source.keys()
  assert p.level5.PARKED_REPLAY is None
  assert 'PARKED_REPLAY.receive' in inspect.getsource(p.level5.host)
  for s in ('PubMaster(', 'pub_sock(', 'put_bool(', 'systemctl', 'setup_gadget', 'cv2.imwrite', 'np.save('):
    assert s not in inspect.getsource(p)


def sample(fault='ok', cls=p.ParkedReplay, payload=None):
  if payload is None:
    payload = bytearray(p.BATCH)
  frames = np.frombuffer(payload, np.uint8, p.COUNT*p.PIXELS).reshape(p.COUNT, -1)
  frames[:, 0] = np.arange(1, 25)
  local = np.frombuffer(payload, '<f4', p.COUNT*p.OUTPUTS, offset=p.COUNT*p.PIXELS).reshape(p.COUNT, p.OUTPUTS)
  local[:, -1] = np.cumsum(np.arange(1, 25))
  if fault == 'comma':
    local[6, 0] = .001
  replay = cls(hashlib.sha256(payload).hexdigest())
  replay.data = payload
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state':slice(-512, None)})
  reset = []
  def run(img, packed):
    y = np.zeros(2576, np.float16)
    y[-1] = img.flat[0]+packed[-1]
    return y
  _, expected = replay.reference(spec, run, lambda: reset.append(1), p.level5.usb_controls)
  assert len(reset) == (2 if fault == 'comma' else 1) and expected[-1][-1] == 300
  def hybrid(img, packed):
    out = run(img, packed)
    if img.flat[0] == 13 and fault in ('hybrid', 'nan', 'sign'):
      out[0] = {'hybrid': .125, 'nan': np.nan, 'sign': -0.}[fault]
    return out
  times = [1]*24
  gpu = NS(times=times, middle=NS(frames=24 if fault != 'lost' else 23), bundle=NS(times=times), policy=NS(times=times))
  if fault == 'changed':
    payload[0] += 1
  result = replay.measure(spec, hybrid, gpu, dict(selected='arm_chain', fixed_exact=24, photo_exact=24))
  return result, replay.digest


@pytest.mark.parametrize('fault', ['ok', 'comma', 'hybrid', 'sign', 'nan', 'changed', 'lost'])
def test_independent_recurrent_and_output_checks(fault, source):
  if fault in ('nan', 'changed', 'lost'):
    with pytest.raises(ValueError):
      sample(fault, source['ParkedReplay'])
    return
  report, digest = sample(fault, source['ParkedReplay'])
  assert p.validate_result(report, digest) == (fault == 'ok')
  row = report['comparisons']
  if fault == 'comma':
    assert row['comma_vs_cpu']['first_difference'] == 6 and row['comma_vs_cpu']['over_limit'] == 0
  if fault in ('hybrid', 'sign'):
    assert row['hybrid_vs_cpu']['first_difference'] == 12
  assert len(json.dumps(report)) < 3000


@pytest.mark.parametrize('field', ['frames', 'screen_exact', 'fixed_exact', 'gpu_frames', 'batch_sha256', 'comparisons', 'outputs_sha256'])
def test_forged_receipt(field):
  report, digest = sample()
  report[field] = {} if field == 'comparisons' else 0
  with pytest.raises(ValueError):
    p.validate_result(report, digest)


@pytest.mark.parametrize('fault', ['comma', 'cpu', 'hybrid', 'all', 'repeat', 'missing', 'fake_mismatch'])
def test_independent_output_receipts(fault):
  batch = bytearray(p.BATCH)
  row, digest = sample(payload=batch)
  outputs = row['outputs_sha256']
  parallel = dict(different_values=0, output_sha256=outputs['comma'])
  assert p.validate_result(row, digest) and p.verify_outputs(batch, row, parallel)
  if fault in outputs:
    outputs[fault] = '0'*64
  if fault == 'all':
    row['outputs_sha256'] = dict.fromkeys(outputs, '0'*64)
  if fault in ('repeat', 'missing'):
    parallel['output_sha256'] = 'a'*64 if fault == 'repeat' else None
  if fault == 'fake_mismatch':
    parallel['different_values'] = 1
  with pytest.raises(ValueError):
    p.validate_result(row, digest)
    p.verify_outputs(batch, row, parallel)


def test_partial_upload_and_loss(monkeypatch):
  left, right = os.pipe()
  data = bytes(range(251))*700
  received = bytearray()
  def reader():
    with os.fdopen(left, 'rb', buffering=0) as channel:
      while block := channel.read(768):
        received.extend(block)
  thread = threading.Thread(target=reader)
  thread.start()
  try:
    p.upload(right, data, lambda: None)
    with pytest.raises(RuntimeError, match='stopped'):
      p.upload(right, data, lambda: (_ for _ in ()).throw(RuntimeError('stopped')))
  finally:
    os.close(right)
    thread.join(5)
  assert received == data


@pytest.mark.parametrize('fault', ['deadline', 'restart'])
def test_upload_rechecks_after_writable_wait(monkeypatch, fault):
  elapsed = [0.]
  def select(*args):
    assert 0 < args[-1] <= .012
    elapsed[0] = 18 if fault == 'deadline' else .05
    return [], [5], []
  def guard():
    if fault == 'restart' and elapsed[0]:
      raise ValueError('Ignition returned')
  monkeypatch.setattr(p, 'time', NS(monotonic=lambda: elapsed[0]))
  monkeypatch.setattr(p.select, 'select', select)
  monkeypatch.setattr(p.os, 'set_blocking', lambda *a: None)
  monkeypatch.setattr(p.os, 'write', lambda *a: pytest.fail('write after stop'))
  with pytest.raises(ValueError, match='deadline' if fault == 'deadline' else 'Ignition returned'):
    p.upload(5, b'x', guard)


@pytest.mark.parametrize('fault', ['short', 'digest', 'ok'])
def test_remote_upload(fault, monkeypatch):
  data = b'123456' if fault != 'short' else b'123'
  source = NS(data=data)
  replay = p.ParkedReplay(hashlib.sha256(b'123456' if fault != 'digest' else b'654321').hexdigest())
  def read(fd, n):
    chunk, source.data = source.data[:2], source.data[2:]
    return chunk
  monkeypatch.setattr(p, 'BATCH', 6)
  monkeypatch.setattr(p.resource, 'setrlimit', lambda *args: None)
  monkeypatch.setattr(p.os, 'read', read)
  monkeypatch.setattr(p.os, 'write', lambda fd, data: len(data))
  monkeypatch.setattr(p.select, 'select', lambda *args: ([0], [], []))
  if fault == 'ok':
    replay.receive()
    assert replay.data == data
  else:
    with pytest.raises(ValueError):
      replay.receive()


@pytest.mark.parametrize('flags', [[], ['--parked-fe-no-research'], ['--check-offroad-link-only'],
                                   ['--parked-fe-no-research', '--check-offroad-link-only', '--allow-offroad-camera-replay-to-jetson']])
def test_flags_are_required(monkeypatch, flags):
  monkeypatch.setattr(sys, 'argv', ['parked_shadow.py', *flags])
  with pytest.raises(SystemExit):
    p.main()


@pytest.fixture
def usb(monkeypatch):
  values = dict(state='configured', current_speed='super-speed', carrier='1', ifindex='7', carrier_changes='4')
  monkeypatch.setattr(p.probe, 'read', lambda path: values[path.name])
  return values


@pytest.mark.parametrize('case', ['ok', 'no_tty', 'empty', 'wrong', 'expired', 'silent'])
def test_guidance_before_any_camera_or_link(monkeypatch, case):
  lines = {'empty': '', 'wrong': 'OFF\n'}
  monkeypatch.setattr(sys, 'stdin', NS(isatty=lambda: case != 'no_tty', readline=lambda n: lines.get(case, 'READY\n')))
  monkeypatch.setattr(p.select, 'select', lambda *a: ([] if case == 'silent' else [sys.stdin], [], []))
  monkeypatch.setattr(p, 'time', NS(monotonic=iter([10, 70 if case == 'expired' else 11]).__next__))
  if case == 'ok':
    p.confirm_shutdown_ready()
  else:
    with pytest.raises(ValueError):
      p.confirm_shutdown_ready()


@pytest.mark.parametrize('phase', ['camera', 'passive'])
def test_cancel_guided_run(monkeypatch, tmp_path, capsys, phase):
  mode = '--check-offroad-link-only' if phase == 'passive' else '--allow-offroad-camera-replay-to-jetson'
  monkeypatch.setattr(sys, 'argv', ['parked_shadow.py', '--parked-fe-no-research', '--guide-shutdown', mode])
  monkeypatch.setattr(sys, 'stdin', NS(isatty=lambda: False))
  monkeypatch.setattr(p.resource, 'setrlimit', lambda *a: None)
  monkeypatch.setattr(p.os, 'nice', lambda *a: None)
  monkeypatch.setattr(p, 'SHADOW_LOCK', tmp_path/'lock')
  for action in ('ram_buffer', 'observe', 'check_link_only', 'park_observer'):
    monkeypatch.setattr(p, action, lambda *a: pytest.fail('unexpected access'))
  assert p.main() == 1
  row = json.loads(capsys.readouterr().out)
  assert row['phase'] == 'operator_ready' and row['status'] == 'aborted' and not row['offroad_link_observed']


def recovery_fixture(batch, fast=True):
  third = np.frombuffer(batch, '<f4', p.OUTPUTS, offset=p.COUNT*p.PIXELS+8*p.OUTPUTS)
  return dict(before_237ms=fast, next_frame_sha256=hashlib.sha256(third.astype('<f2').tobytes()*7).hexdigest(),
              elapsed_ms=dict.fromkeys(('late', 'closed', 'stale', 'short', 'nan', 'auth', 'late237'), 100))


@pytest.mark.parametrize('fault', ['ok', 'old', 'manager', 'device', 'duplicate', 'restart', 'should_run', 'ignition', 'controls', 'unknown'])
def test_shutdown_needs_fresh_manager_and_device(monkeypatch, fault, usb):
  sm = SM()
  seen = []
  def update(ms):
    seen.append(ms)
    n = len(seen)
    if n > 3:
      raise TimeoutError
    sm['deviceState'].started = fault == 'device'
    m = NS(name='modeld', running=fault == 'manager', shouldBeRunning=fault == 'should_run')
    sm['managerState'].processes = [m, m] if fault == 'duplicate' else [m]
    sm['pandaStates'][0].ignitionLine = False
    sm['pandaStates'][0].ignitionCan = fault == 'ignition'
    sm['pandaStates'][0].controlsAllowed = fault == 'controls'
    if fault == 'unknown':
      sm['pandaStates'][0].pandaType = 'unknown'
    sm.logMonoTime.update(managerState=10+n, pandaStates=10+n, deviceState=10 if fault == 'old' else 10+n)
  sm.update = update
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: 10+len(seen))
  monkeypatch.setattr(p, 'no_external', lambda: None)
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  params = NS(get_bool=lambda k: k == 'IsOffroad' and (fault != 'restart' or len(seen) == 1))
  trace = {}
  if fault == 'ok':
    p.wait_offroad(params, sm, trace, 7)
    assert len(seen) == 2 and not trace['pending_messages'] and trace['modeld_running'] is False
  else:
    with pytest.raises((ValueError, TimeoutError)):
      p.wait_offroad(params, sm, trace, 7)
    if fault == 'old':
      assert trace['pending_messages'] == ['deviceState.before_offroad']
    if fault == 'ignition':
      assert trace['ignition_can'] and not trace['ignition_line']


@pytest.mark.parametrize('fault', ['onroad', 'line', 'late', 'invalid', 'stale', 'future', 'missing_panda'])
def test_shutdown_deadline_and_reason(monkeypatch, fault, usb):
  sm, trace, tick = SM(), {}, [0]
  monkeypatch.setattr(p, 'no_external', lambda: None)
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: tick[0])
  def update(ms):
    tick[0] += 45_000_000_000
    sm.logMonoTime = dict.fromkeys(sm, tick[0])
    sm['deviceState'].started = False
    sm['managerState'].processes = [NS(name='modeld', running=False, shouldBeRunning=False)]
    sm['pandaStates'] = [] if fault == 'missing_panda' else [NS(pandaType='redPanda', ignitionLine=fault == 'line',
                                                               controlsAllowed=False, ignitionCan=False)]
    sm.valid['deviceState'] = fault != 'invalid'
    sm.logMonoTime['managerState'] += {'stale': -1_000_000_001, 'future': 1}.get(fault, 0)
  sm.update = update
  params = NS(get_bool=lambda k: k == ('IsOnroad' if fault == 'onroad' else 'IsOffroad'))
  with pytest.raises(TimeoutError):
    p.wait_offroad(params, sm, trace, 7)
  assert trace['timed_out'] and trace['elapsed_ms'] == 90000
  assert trace['is_onroad'] == (fault == 'onroad') and ('offroad_at_ms' in trace) == (fault != 'onroad')
  assert trace['pandas_known'] == (fault != 'missing_panda') and trace['ignition_line'] == (fault == 'line')
  assert trace['pending_messages'] == {'invalid': ['deviceState.invalid'], 'stale': ['managerState.stale'],
                                       'future': ['managerState.clock']}.get(fault, [])
  json.dumps(trace, allow_nan=False)


@pytest.mark.parametrize('fault,stage', [
  ('acc', 'ignition_line'), ('can', 'ignition_can'), ('invalid', 'panda_evidence'), ('frozen', 'panda_evidence'),
  ('acc_no_peer', 'ignition_line'), ('acc_quiet', 'ignition_line'), ('acc_listener', 'ignition_line'),
  ('unplugged', 'harness_changed'), ('flipped', 'harness_changed'), ('panda_reset', 'panda_restart'),
  ('panda_swap', 'panda_changed'),
  ('started', 'device_started'), ('params', 'offroad_params'), ('manager', 'modeld_exit'),
  ('missing', 'shutdown_messages'), ('allowed', 'controls_allowed'), ('bounce', 'ignition_returned'),
  ('no_reply', 'shutdown_verified'), ('reboot', 'shutdown_verified'), ('ok', 'shutdown_verified'),
])
def test_combined_parked_shutdown_and_replay(monkeypatch, usb, fault, stage, capsys, tmp_path):
  """Line high and CAN low for 15s, then an independent device/manager shutdown."""
  sm, tick, calls = SM(), [0], []
  raw, batch = bytearray(b'private'), bytearray(p.BATCH)
  board = sm['pandaStates'][0]
  board.pandaType, board.harnessStatus = 'cuatro', 'normal'
  board.sbu1Voltage, board.sbu2Voltage = .741, 1.8
  held = fault.startswith('acc')
  def started():
    return tick[0] < 16 or held or fault in ('can', 'started', 'params', 'bounce')
  params = NS(get_bool=lambda k: k == ('IsOnroad' if started() else 'IsOffroad'))
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', NS(Params=lambda: params))
  monkeypatch.setattr(sys, 'argv', ['parked_shadow.py', '--parked-fe-no-research', '--allow-offroad-camera-replay-to-jetson'])
  monkeypatch.setattr(p.resource, 'setrlimit', lambda *a: None)
  monkeypatch.setattr(p.os, 'nice', lambda *a: None)
  monkeypatch.setattr(p, 'SHADOW_LOCK', tmp_path/'lock')
  monkeypatch.setattr(p, 'park_observer', lambda: sm)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p.probe, 'require_usb_route', lambda iface: None)
  def snapshot():
    listener = 10 if fault == 'acc_listener' and tick[0] > 15 else 8
    return dict(carrier=True, usb0_ifindex=7, port7000_listeners=[listener])
  monkeypatch.setattr(p.level5, 'home_ncm_snapshot', snapshot)
  monkeypatch.setattr(p, 'ram_buffer', lambda ctx, size: batch)
  monkeypatch.setattr(p, 'capture_once_or_resubscribe', lambda *a: ((dict(frames=24), raw, (), ()), sm))
  monkeypatch.setattr(p, 'time', NS(monotonic=lambda: tick[0], monotonic_ns=lambda: round(tick[0]*1e9),
                                    sleep=lambda dt: tick.__setitem__(0, tick[0]+dt)))
  def update(ms):
    if ms:
      tick[0] = round(tick[0]+.1, 2)
    t = tick[0]
    sm.logMonoTime = dict.fromkeys(sm, round(t*1e9))
    board.voltage = 14100 if t <= 15 else 12500
    board.uptime = int(t)+100
    for i in range(3):
      setattr(board, f'canState{i}', NS(totalRxCnt=round(min(t, 15 if fault == 'acc_quiet' else t)*100)+i))
    if t > 15:
      if fault == 'unplugged':
        board.harnessStatus = 'notConnected'
      if fault == 'flipped':
        board.harnessStatus = 'flipped'
      if fault == 'panda_reset':
        board.uptime = 1
      if fault == 'panda_swap':
        board.pandaType = 'redPanda'
      if fault == 'acc_quiet':
        sm['carState'].canValid = False
      board.ignitionLine = held or (fault == 'bounce' and t >= 15.2)
      board.ignitionCan = fault == 'can'
      board.controlsAllowed = fault == 'allowed'
      sm.valid['pandaStates'] = fault != 'invalid'
      if fault == 'frozen':
        sm.logMonoTime['pandaStates'] = 14_000_000_000
      sm['deviceState'].started = t < 15.5 or held or fault == 'started'
      sm['managerState'].processes = [NS(name='modeld', running=t < 17 or held or fault == 'manager', shouldBeRunning=t < 16 or held)]
      sm.valid['managerState'] = fault != 'missing'
  sm.update = update
  def reply(since):
    if since == 0 and tick[0] > 0:
      return None if fault == 'acc_no_peer' else {}
    calls.append('before' if since == 0 else 'after')
    if since and fault == 'no_reply':
      return None
    return dict(jetson_boot_id='private2' if since and fault == 'reboot' else 'private', jetson_state_mono=tick[0]+100)
  monkeypatch.setattr(p, 'display_reply', reply)
  def qcom(*args):
    assert tick[0] >= 22 and any(raw)
    calls.append('qcom')
  def remote(data, digest, ctx, check_link):
    assert not any(raw)
    check_link(force=True)
    calls.append('jetson')
    row, actual = sample(payload=data)
    assert actual == digest
    return (dict(row, recovery=recovery_fixture(data)),
            dict(different_values=0, output_sha256=row['outputs_sha256']['comma'], local_completions_during_replies=15))
  if fault == 'ok':
    sample(payload=batch)
  monkeypatch.setattr(p, 'local_checked', qcom)
  monkeypatch.setattr(p, 'remote', remote)
  monkeypatch.setattr(p.level5, 'verify_recovery', lambda row, reference, parked: parked and len(reference) == 4)
  assert p.main() == int(fault != 'ok')
  out = capsys.readouterr()
  assert 'ACC' in out.err and 'private' not in out.out
  row = json.loads(out.out)
  trace = row['shutdown_trace']
  assert trace['stage'] == stage and not any(raw)
  assert trace['first_ignition'] == dict(at_ms=100, line=True, can=False, panda='cuatro', harness='normal')
  assert not row['driving_approved'] and not row['vehicle_fallback_verified']
  if fault == 'ok':
    assert calls == ['before', 'after', 'after', 'qcom', 'jetson']
    assert row['verified_recovery_cases'] == 7 and row['values_per_comparison'] == 61824
    assert out.err.count('[지금 차량 전원 OFF]') == 1 and '두 시동 신호' in out.err and '2/2회' in out.err
    assert trace['offroad_replies_ms'] == [2500, 5000] and trace['carrier_changes']['unchanged']
    assert trace['both_clear_at_ms'] == 15100 and trace['offroad_at_ms'] == 16000 and trace['verified_at_ms'] == 17000
    assert row['exact'] and row['offroad_link_observed'] and row['isolated_recovery_verified'] and row['parallel_replay_observed']
  elif fault in ('no_reply', 'reboot'):
    assert calls == ['before', 'after'] and row['status'] == 'aborted' and row['phase'] == 'offroad_link'
    assert not row['exact'] and not row['offroad_link_observed'] and not row['isolated_recovery_verified']
    assert not trace['fresh_display_reply' if fault == 'no_reply' else 'same_jetson_boot']
  else:
    assert calls == ['before'] and row['status'] == 'aborted' and row['phase'] == 'wait_offroad'
    assert not row['exact'] and not row['offroad_link_observed'] and not row['isolated_recovery_verified']
    if fault not in ('bounce', 'unplugged', 'flipped', 'panda_reset', 'panda_swap'):
      assert row['error'] == 'Offroad timeout: '+stage and tick[0] == 90
    if held or fault in ('can', 'invalid', 'frozen', 'unplugged', 'flipped', 'panda_reset', 'panda_swap'):
      assert 'both_clear_at_ms' not in trace
    if held:
      assert trace['is_onroad'] and trace['started'] and trace['modeld_running'] and trace['modeld_expected']
      assert trace['display_wait']['checks'] >= 18 and trace['usb_checks'] > 400
      assert trace['display_wait']['fresh'] == (0 if fault == 'acc_no_peer' else trace['display_wait']['checks'])
      assert trace['timeout_ncm'] == dict(same_usb0=True, same_listener=fault != 'acc_listener')
      assert trace['power']['first']['supply_mv'] == 14100 and trace['power']['last']['supply_mv'] == 12500
      assert trace['power']['first']['cached_sbu_v'] == .741 and trace['power']['samples'] == 900
      assert trace['power']['last_rx_change_ms'] == trace['last_valid_car_ms'] == (15000 if fault == 'acc_quiet' else 90000)
      assert 'ACC' in out.err and '반복 검사' in out.err


def test_cuatro_unplugged_is_not_offroad_and_adc_is_only_metadata(monkeypatch):
  sm, trace = SM(), {}
  board = sm['pandaStates'][0]
  board.pandaType, board.harnessStatus = 'cuatro', 'flipped'
  board.sbu1Voltage, board.sbu2Voltage = 2., float('nan')
  p.observe_ignition(sm, trace, 1_900_000_000, 2_000_000_000)
  assert trace['power']['first']['ignition_sbu'] == 2 and trace['power']['first']['cached_sbu_v'] is None
  p.observe_ignition(sm, trace, 1_900_000_000, 2_000_000_000)
  assert trace['power']['samples'] == 1
  json.dumps(trace, allow_nan=False)
  sm['deviceState'].started = board.ignitionLine = False
  sm['managerState'].processes = [NS(name='modeld', running=False, shouldBeRunning=False)]
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: 2_100_000_000)
  p.check_stopped(sm)
  board.harnessStatus = 'notConnected'
  with pytest.raises(ValueError, match='shutdown evidence'):
    p.check_stopped(sm)


@pytest.mark.parametrize('changed', [('state', 'not attached'), ('carrier', '0'), ('ifindex', '8'), ('current_speed', None),
                                     ('carrier_changes', '6'), ('carrier_changes', None), ('carrier_changes', 'bad')])
def test_shutdown_link_loss_before_offroad_erases_camera(monkeypatch, usb, changed):
  raw = bytearray(b'private')
  sm, report = SM(), {'exact': False}
  monkeypatch.setattr(p, 'ncm_baseline', lambda: dict(usb0_ifindex=7))
  monkeypatch.setattr(p, 'capture_once_or_resubscribe', lambda *a: (({}, raw, (), ()), sm))
  monkeypatch.setattr(p, 'no_external', lambda: None)
  monkeypatch.setattr(p, 'local_checked', lambda *a: pytest.fail('no replay on link loss'))
  monkeypatch.setattr(p, 'display_reply', lambda _: {})
  sm.update = lambda _: usb.update([changed])
  with pytest.raises(ValueError, match='USB carrier' if changed[0] == 'carrier_changes' else 'USB NCM lost'):
    p.observe(report, None, None, NS(get_bool=lambda key: key == 'IsOnroad'), sm)
  assert not any(raw) and report['phase'] == 'wait_offroad'
  stage = 'carrier_changed' if changed[0] == 'carrier_changes' else 'usb_changed'
  assert report['shutdown_trace']['ignition_line'] and report['shutdown_trace']['stage'] == stage
  assert 'usb' in report['shutdown_trace']


@pytest.mark.parametrize('fault', ['ok', 'early_loss', 'offroad_loss', 'restart', 'old_peer', 'future', 'old_record',
                                   'flap', 'flipped', 'reset', 'early_flip', 'last_only', 'first_only', 'late_reboot', 'late_freeze',
                                   'inference', 'changed_listener', 'missing', 'park', 'no_peer', 'reboot', 'frozen', 'legacy'])
def test_offroad_link_cli_no_capture(monkeypatch, tmp_path, capsys, usb, fault):
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator
  sm, tick = SM(), [10.]
  board = sm['pandaStates'][0]
  board.pandaType, board.harnessStatus, board.uptime = 'cuatro', 'normal', 60
  if fault == 'legacy':
    usb['carrier_changes'] = None
  params = NS(get_bool=lambda k: k == ('IsOnroad' if tick[0] < 10.4 else 'IsOffroad'))
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', NS(Params=lambda: params))
  monkeypatch.setattr(sys, 'argv', ['parked_shadow.py', '--parked-fe-no-research', '--check-offroad-link-only'])
  monkeypatch.setattr(p.resource, 'setrlimit', lambda *a: None)
  monkeypatch.setattr(p.os, 'nice', lambda *a: None)
  monkeypatch.setattr(p, 'SHADOW_LOCK', tmp_path/'lock')
  monkeypatch.setattr(p, 'MARKER', tmp_path/'marker')
  monkeypatch.setattr(p, 'park_observer', lambda: sm)
  monkeypatch.setattr(p, 'vehicle', lambda params: None)
  monkeypatch.setattr(p.park, 'live_park_proof', lambda: (fault != 'park', 'not parked'))
  monkeypatch.setattr(p, 'await_model', lambda *a: None)
  monkeypatch.setattr(p.probe, 'require_usb_route', lambda iface: None)
  monkeypatch.setattr(p.probe, 'guard', lambda: None)
  for func in ('connect_cameras', 'ram_buffer', 'capture', 'local_checked', 'remote'):
    monkeypatch.setattr(p, func, lambda *a: pytest.fail('camera or inference in passive test'))
  monkeypatch.setattr(p, 'time', NS(monotonic=lambda: tick[0], monotonic_ns=lambda: round(tick[0]*1e9),
                                    sleep=lambda duration: tick.__setitem__(0, tick[0]+duration)))
  def update(ms):
    if ms:
      tick[0] += .25
      if tick[0] == 10.25:
        indicator.DISPLAY_STATUS.unlink()
    if fault == 'early_flip' or (fault == 'flipped' and tick[0] > 14):
      board.harnessStatus = 'flipped'
    if fault == 'reset' and tick[0] > 14:
      board.uptime = 1
    if fault == 'flap' and tick[0] > 14:
      usb['carrier_changes'] = '6'
    if not ms and tick[0] >= 12:
      late = tick[0] > 13.25
      if fault not in ('missing', 'first_only' if late else 'last_only'):
        reboot = fault == 'reboot' or (fault == 'late_reboot' and late)
        stamp = 20 if fault == 'frozen' else 22 if not late or fault == 'late_freeze' else 25
        peer = {} if fault == 'legacy' else dict(jetson_boot_id='other' if reboot else 'private_boot', jetson_state_mono=stamp)
        indicator.DISPLAY_STATUS.write_text(json.dumps(dict(state='connected', hello_complete=True, inference_enabled=fault == 'inference',
                                                           updated=10 if fault == 'old_record' else tick[0], peer=peer,
                                                           last_peer_rx_mono={'old_peer': 10, 'future': 25}.get(fault, tick[0]))))
    sm.logMonoTime = dict.fromkeys(sm, round(tick[0]*1e9))
    if tick[0] > 10.4:
      sm['pandaStates'][0].ignitionLine = fault == 'restart' and tick[0] > 12
      sm['managerState'].processes = [NS(name='modeld', running=False, shouldBeRunning=False)]
      sm['deviceState'].started = False
    if fault == 'early_loss' or (fault == 'offroad_loss' and tick[0] > 12):
      usb['carrier'] = '0'
  sm.update = update
  def snapshot():
    return dict(carrier=True, usb0_ifindex=7, port7000_listeners=[99 if fault == 'changed_listener' and tick[0] > 12 else 8])
  monkeypatch.setattr(p.level5, 'home_ncm_snapshot', snapshot)
  monkeypatch.setattr(indicator, 'DISPLAY_STATUS', tmp_path/'display')
  if fault != 'no_peer':
    indicator.DISPLAY_STATUS.write_text(json.dumps(dict(state='connected', hello_complete=True, inference_enabled=False,
                                                       updated=10, last_peer_rx_mono=9, peer=dict(jetson_boot_id='private_boot',
                                                                                                  jetson_state_mono=20))))
  success = fault in ('ok', 'legacy')
  assert p.main() == (0 if success else 1)
  out = capsys.readouterr()
  row = json.loads(out.out)
  assert row['link_only'] and row['camera_frames'] == 0 and row['transport'] == 'passive_ncm'
  assert not row['exact'] and not row['isolated_recovery_verified'] and not row['driving_approved']
  assert '메모리에 확보' not in out.err
  assert 'private_boot' not in out.out + out.err
  if success:
    assert row['status'] == 'offroad_link_observed' and row['shutdown_trace']['fresh_display_reply']
    assert row['shutdown_trace']['offroad_replies_ms'] == [2500, 5000]
    assert row['shutdown_trace']['carrier_changes']['unchanged'] is (None if fault == 'legacy' else True)
    assert row['shutdown_trace']['same_jetson_boot'] is (None if fault == 'legacy' else True)
    assert row['shutdown_trace']['peer_clock_advanced'] is (None if fault == 'legacy' else True)
    assert row['shutdown_trace']['same_usb0'] and row['shutdown_trace']['same_listener'] and tick[0] >= 15.75
  else:
    assert row['status'] == 'aborted'
    assert row['phase'] == {'early_loss': 'wait_offroad', 'early_flip': 'wait_offroad',
                            'park': 'park_proof', 'no_peer': 'park_proof'}.get(fault, 'offroad_link')
    assert row['error'] == {'early_loss': 'USB NCM lost or changed during shutdown',
                            'flap': 'USB carrier transition or lost counter', 'reset': 'Panda uptime decreased during shutdown',
                            'early_flip': 'Comma 4 harness lost or changed during shutdown',
                            'flipped': 'Comma 4 harness lost or changed during shutdown',
                            'late_reboot': 'Jetson boot changed during shutdown', 'late_freeze': 'Jetson display state did not advance',
                            'offroad_loss': 'USB NCM lost or changed during shutdown',
                            'no_peer': 'No fresh Jetson Display Only reply before shutdown',
                            'reboot': 'Jetson boot changed during shutdown', 'frozen': 'Jetson display state did not advance',
                            'restart': 'Ignition, modeld or shutdown evidence changed',
                            'park': 'not parked', 'changed_listener': 'NCM or 7000 listener changed'}.get(
                              fault, 'No fresh Jetson Display Only reply after Offroad')


@pytest.mark.parametrize('fault', ['ok', 'nan', 'shape', 'restart'])
def test_local_warp_and_independent_feedback(fault, monkeypatch):
  history = []
  def guard():
    if fault == 'restart' and len(history) == 5:
      raise ValueError('restart')
  monkeypatch.setattr(p, 'guard_offroad', guard)
  raw = np.arange(p.COUNT*2, dtype=np.uint8)
  batch = bytearray(p.BATCH)
  inputs = {k: np.zeros(s, np.float32) for k, s in [('prev_feat', 512), ('tfm', (3, 3)), ('big_tfm', (3, 3)), ('traffic_convention', 2)]}
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(-512, None)})
  def tensor(x, device):
    assert device == 'QCOM'
    return NS(realize=lambda: x)
  def warp(frame, big_frame):
    assert frame[0] == 2*len(history) and big_frame[0] == frame[0]+1
    return NS(numpy=lambda: np.full(spec.warped_shape, frame[0], np.uint8))
  def run(warped):
    assert warped.numpy().flat[0] == len(history)*2
    assert list(inputs['traffic_convention']) == [1, 0]
    history.append(float(inputs['prev_feat'][-1]))
    vals = np.zeros((1, p.OUTPUTS-int(fault == 'shape')), np.float32)
    vals[0, -1] = history[-1]+1 if fault != 'nan' else np.nan
    return (NS(numpy=lambda: vals),)
  args = (raw, (4, 2, 1, 2), [np.eye(3), np.eye(3)*2], batch, spec, {(4, 2): warp, 'run_policy': run}, {}, {}, inputs, tensor)
  if fault != 'ok':
    with pytest.raises(ValueError):
      p.replay_local_frames(*args)
    if fault == 'restart':
      assert len(history) == 5
  else:
    p.replay_local_frames(*args)
    assert history == list(range(24)) and inputs['big_tfm'][0, 0] == 2
    assert np.frombuffer(batch, '<f4', offset=p.PIXELS*24)[-1] == 24


@pytest.mark.parametrize('fault', ['ok', 'offroad', 'qcom', 'listener', 'iface', 'remote', 'mismatch', 'repeat', 'serial', 'slow', 'pre_upload'])
def test_phase_order_and_erasure(monkeypatch, fault, usb):
  raw, order = bytearray(b'private'), []
  payload = bytearray(p.BATCH)
  result, _ = sample('comma' if fault == 'mismatch' else 'ok', payload=payload)
  before = dict(carrier=True, usb0_ifindex=7, port7000_listeners=[8])
  after = dict(before, usb0_ifindex=5 if fault == 'iface' else 7, port7000_listeners=[0] if fault == 'listener' else [8])
  check = dict(before, port7000_listeners=[]) if fault == 'pre_upload' else before
  monkeypatch.setattr(p.level5, 'home_ncm_snapshot', iter([before, check, after]).__next__)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p, 'check_stopped', lambda _: None)
  monkeypatch.setattr(p.probe, 'require_usb_route', lambda iface: None)
  monkeypatch.setattr(p, 'capture', lambda *a: ({}, raw, (), ()))
  monkeypatch.setattr(p, 'sha256_file', lambda _: (p.level5.MODEL, 0))
  def step(phase):
    order.append(phase)
    if phase == fault:
      raise ValueError(phase)
  def remote(batch, digest, ctx, check_link):
    assert not any(raw)
    step('remote')
    repeat_hash = '0'*64 if fault == 'repeat' else result['outputs_sha256']['comma']
    return (dict(result, batch_sha256=digest, recovery=recovery_fixture(batch, fault != 'slow')),
            dict(different_values=int(fault == 'repeat'), output_sha256=repeat_hash, local_completions_during_replies=int(fault != 'serial')))
  monkeypatch.setattr(p.level5, 'verify_recovery', lambda row, reference, parked: parked and len(reference) == 4)
  monkeypatch.setattr(p, 'verify_shutdown_link', lambda *a, link_only: step('wrong' if link_only else 'offroad'))
  monkeypatch.setattr(p, 'local_checked', lambda *a: step('qcom'))
  monkeypatch.setattr(p, 'remote', remote)
  report = {'exact': False, 'shutdown_trace': {}}
  if fault in ('ok', 'mismatch', 'repeat'):
    p.observe(report, payload, None, None, SM())
    assert report['exact'] == (fault == 'ok')
    assert order == ['offroad', 'qcom', 'remote']
  else:
    with pytest.raises(ValueError):
      p.observe(report, payload, None, None, SM())
    assert not report['exact']
    if fault in ('offroad', 'qcom', 'pre_upload'):
      assert 'remote' not in order
  assert not any(raw)


@pytest.mark.parametrize('fault', ['ok', 'transient', 'listener', 'changed', 'early', 'restart'])
def test_monitored_replay(monkeypatch, usb, fault):
  sm = SM()
  board = sm['pandaStates'][0]
  board.pandaType, board.harnessStatus, board.uptime = 'cuatro', 'normal', 300
  report = dict(shutdown_trace=dict(parked_cuatro=dict(harness='normal', uptime_s=300)))
  clock = [10.]
  before = dict(usb0_ifindex=7, carrier=True, port7000_listeners=[123])
  after = before.copy()
  monkeypatch.setattr(p, 'check_stopped', lambda sm: None)
  monkeypatch.setattr(p, 'time', NS(monotonic=lambda: clock[0]))
  monkeypatch.setattr(p.level5, 'home_ncm_snapshot', lambda: after)
  check = p.replay_guard(report, sm, before)
  check()
  clock[0] += .05
  check()
  assert report['replay_monitor'] == dict(usb_checks=1, listener_checks=1)
  if fault == 'ok':
    clock[0] += .2
    check()
    assert report['replay_monitor'] == dict(usb_checks=2, listener_checks=1)
    check(force=True)
    assert report['replay_monitor'] == dict(usb_checks=3, listener_checks=2)
    return
  if fault == 'restart':
    board.uptime = 1
  elif fault == 'changed':
    board.harnessStatus = 'flipped'
  elif fault == 'listener':
    after['port7000_listeners'] = [321]
    clock[0] += 1
  else:
    usb['carrier_changes'] = '6'
    clock[0] += .2 if fault == 'transient' else 0
  with pytest.raises(ValueError, match='Panda|harness|7000|carrier'):
    check(force=fault == 'early')


def test_qcom_warmup_discards_state(monkeypatch):
  calls, histories = [], []
  def queues(shapes, skip, device):
    assert skip == 4 and device == 'QCOM'
    state = dict(prev_feat=np.zeros(512, np.float32), traffic_convention=np.zeros(2, np.float32))
    histories.append(state)
    return dict(history=state['prev_feat'], unused=None), state
  def run(warped, history):
    assert not warped.any() and not history.any()
    return NS(numpy=lambda: np.ones((1, p.OUTPUTS), np.float32)),
  monkeypatch.setattr(p, 'guard_offroad', lambda: calls.append(True))
  spec = NS(input_shapes={}, warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(-512, None)})
  args, inputs, ns = p.warm_qcom(spec, {'run_policy': run}, lambda a, device: NS(realize=lambda: a), queues, ('history',))
  assert ns > 0 and len(calls) == len(histories) == 2 and histories[0]['prev_feat'].all()
  assert inputs is histories[1] and args['history'] is inputs['prev_feat'] and not args['history'].any()


def test_worker_killed_when_state_changes(monkeypatch):
  events = []
  child = NS(start=lambda: events.append('started'), is_alive=lambda: True, kill=lambda: events.append('killed'),
             join=lambda: events.append('joined'), close=lambda: events.append('closed'))
  def check():
    if events:
      raise ValueError('Onroad')
  monkeypatch.setattr(p, 'memory_floor', lambda _: None)
  with pytest.raises(ValueError, match='Onroad'):
    p.local_checked(NS(Process=lambda **kw: child), None, None, None, None, check)
  assert events == ['started', 'killed', 'joined', 'closed']


def test_local_history_diagnostic_never_replaces_independent_baseline():
  data = bytearray(p.BATCH)
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(-512, None)})
  replay = p.ParkedReplay(hashlib.sha256(data).hexdigest())
  replay.data = data
  def run(image, packed):
    y = np.zeros(p.OUTPUTS, np.float16)
    y[-1] = np.float16(2**-16)
    y[0] = -0.
    if packed[-1]:
      y[1] = .03125
    return y
  replay.reference(spec, run, lambda: None, p.level5.usb_controls)
  times = [1]*24
  gpu = NS(times=times, middle=NS(frames=24), bundle=NS(times=times), policy=NS(times=times))
  report = replay.measure(spec, run, gpu, dict(selected='arm_chain', fixed_exact=24, photo_exact=24))
  assert not p.validate_result(report, replay.digest)
  assert report['comparisons']['comma_vs_cpu']['over_limit'] == 23
  assert report['comparisons']['hybrid_vs_cpu']['different_values'] == 0
  diagnostic = report['diagnostic_cpu_with_comma_history']
  assert diagnostic['over_limit'] == 0 and diagnostic['different_values'] == 48
  assert diagnostic['tiny_to_zero'] == diagnostic['sign_only'] == diagnostic['hidden_differences'] == 24
  report['diagnostic_cpu_with_comma_history'] = None
  with pytest.raises(ValueError):
    p.validate_result(report, replay.digest)


@pytest.mark.parametrize('fault', ['ok', 'ignition', 'missing', 'stale', 'running', 'controls'])
def test_offroad_observer_guard(monkeypatch, fault):
  sm = SM()
  sm['deviceState'].started = False
  sm['managerState'].processes = [NS(name='modeld', running=fault == 'running', shouldBeRunning=False)]
  sm['pandaStates'][0].ignitionLine = fault == 'ignition'
  sm['pandaStates'][0].controlsAllowed = fault == 'controls'
  if fault == 'missing':
    sm['pandaStates'] = []
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: 6_000_000_000 if fault == 'stale' else 2_100_000_000)
  if fault == 'ok':
    p.check_stopped(sm)
  else:
    with pytest.raises(ValueError):
      p.check_stopped(sm)


@pytest.mark.parametrize('fault', ['invalid', 'missing', 'receive_stale', 'publish_stale', 'clock', 'never', 'drive', 'frozen', 'cached'])
def test_model_admission(monkeypatch, fault):
  sm = SM()
  params = NS(get_bool=lambda k: k == 'IsOnroad')
  trace = {'stage': 'startup'}
  ticks = 0
  def update(wait):
    nonlocal ticks
    ticks += 1
    assert wait == 30 and ticks <= 401
    now = 2 + ticks/100
    for k in p.SERVICES:
      sm.recv_time[k] = now
      sm.logMonoTime[k] = int(now*1e9)
    sm['modelV2'].frameId += int(fault != 'frozen')
    sm['roadCameraState'].frameId += 1
    sm.seen['modelV2'] = not (fault == 'missing' and ticks == 1)
    sm.valid['modelV2'] = fault != 'never' and not (fault in ('invalid', 'drive') and ticks == 1)
    sm.updated['modelV2'] = fault != 'cached'
    if ticks == 1:
      if fault == 'receive_stale':
        sm.recv_time['modelV2'] -= .25
      if fault in ('publish_stale', 'clock'):
        sm.logMonoTime['modelV2'] += -250_000_000 if fault != 'clock' else 100_000_000
      if fault == 'drive':
        sm['carState'].gearShifter = 'drive'
  monkeypatch.setattr(sm, 'update', update)
  monkeypatch.setattr(p.time, 'monotonic', lambda: 2 + ticks/100)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  if fault in ('never', 'cached', 'clock', 'drive', 'frozen'):
    with pytest.raises(ValueError, match={'never':'timeout', 'cached':'timeout', 'clock':'clock', 'drive':'P단', 'frozen':'advance'}[fault]):
      p.await_model(params, sm, trace)
    assert ticks == (400 if fault in ('never', 'cached') else 2 if fault == 'frozen' else 1)
    return
  p.await_model(params, sm, trace)
  assert ticks == 3 and trace['startup']['blocked_polls'] == 1
  assert trace['last_issue']['reason'] == fault and trace['last_issue']['limit_ms'] == 200
  sm.valid['modelV2'] = False
  with pytest.raises(ValueError, match='modelV2'):
    p.fresh(sm, 2.03, trace)
  assert trace['last_issue']['reason'] == 'invalid'


@pytest.mark.parametrize('stage', ['startup', 'after_setup'])
@pytest.mark.parametrize('fault', ['recover', 'pre_barrier', 'never', 'frozen', 'future', 'gear', 'can', 'panda', 'controls'])
def test_camera_barrier(monkeypatch, stage, fault):
  sm = SM()
  trace = dict(stage=stage)
  clock = 2.
  ticks = 0
  def update(wait):
    nonlocal clock, ticks
    ticks += 1
    assert ticks <= 400 and wait == 30
    clock = 2 + ticks/100
    for k in p.SERVICES:
      sm.updated[k] = k not in p.FRAME_SERVICES or ticks == 1 or (k == 'modelV2') == (ticks%2 == 0)
      if sm.updated[k]:
        sm.recv_time[k], sm.logMonoTime[k] = clock-.000322, round(clock*1e9)
        if k in p.FRAME_SERVICES and not (fault == 'frozen' and k == 'roadCameraState'):
          sm[k].frameId += 1
    if ticks == 1 or fault == 'never':
      sm.logMonoTime['roadCameraState'] += 1 if fault == 'future' else -790_674_000
      if fault == 'pre_barrier':
        sm.logMonoTime['roadCameraState'] = 1_999_999_999
      if fault == 'gear':
        sm['carState'].gearShifter = 'reverse'
      if fault == 'can':
        sm['carState'].canValid = False
      if fault == 'panda':
        sm['pandaStates'][0].controlsAllowed = True
      if fault == 'controls':
        sm.valid['carControl'] = False
  monkeypatch.setattr(sm, 'update', update)
  monkeypatch.setattr(p.time, 'monotonic', lambda: clock)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  params = NS(get_bool=lambda k: k == 'IsOnroad')
  if fault in ('recover', 'pre_barrier'):
    p.await_model(params, sm, trace)
    assert trace[stage]['new_frames'] == trace[stage]['camera_frames'] == 2
    if fault == 'recover':
      assert ticks == 6 and trace[stage]['blocked_polls'] == 2
      first = trace[stage]['first_rejected']['roadCameraState']
      assert first['reason'] == 'publish_stale' and first['limit_ms'] == 200
      assert first['updated'] and first['recv_age_ms'] == .322 and first['publish_age_ms'] == 790.674
    else:
      assert ticks == 5
    sm.logMonoTime['roadCameraState'] = round(clock*1e9)-200_000_001
    with pytest.raises(ValueError, match='roadCameraState: publish_stale'):
      p.fresh(sm, clock, trace)
  else:
    with pytest.raises(ValueError, match={'never':'timeout', 'frozen':'advance', 'future':'clock', 'gear':'P단',
                                         'can':'CAN', 'panda':'Panda', 'controls':'carControl'}[fault]):
      p.await_model(params, sm, trace)
    assert ticks == {'never': 400, 'frozen': 5}.get(fault, 1)


@pytest.mark.parametrize('stage', ['startup', 'after_setup'])
@pytest.mark.parametrize('fault', ['recover', 'never', 'uncalibrated', 'recalibrating', 'invalid_status', 'gear', 'panda',
                                   'can', 'stale', 'clock', 'stale_rx', 'one', 'duplicate', 'angles', 'interrupted'])
def test_calibration_barrier(monkeypatch, stage, fault):
  sm = SM()
  trace = dict(stage=stage)
  ticks = 0
  clock = 10.
  key = 'liveCalibration'
  params = NS(get_bool=lambda k: k == 'IsOnroad')
  def update(wait):
    nonlocal ticks, clock
    ticks += 1
    assert ticks <= 400 and wait == 30
    clock = 10 + ticks/100
    for k in (*p.SERVICES, 'cameraOdometry'):
      if k != key:
        sm.recv_time[k], sm.logMonoTime[k] = clock, round(clock*1e9)
    sm.seen['cameraOdometry'] = True
    sm.valid['cameraOdometry'] = ticks > 1
    sm.updated['cameraOdometry'] = True
    sm['modelV2'].frameId += 1
    sm['roadCameraState'].frameId += 1
    sm.updated[key] = ticks % 25 == 0
    if ticks == 1:
      # c4cf263f log. The device did not report the calibration payload status.
      sm.recv_time[key] = clock-.006232
      sm.logMonoTime[key] = round(clock*1e9)-179_996_000
      sm.valid[key] = False
      if fault in ('uncalibrated', 'recalibrating', 'invalid_status'):
        sm[key].calStatus = 'invalid' if fault == 'invalid_status' else fault
      if fault in ('stale', 'clock'):
        sm.logMonoTime[key] = round(clock*1e9) + (1 if fault == 'clock' else -1_000_000_001)
      if fault == 'stale_rx':
        sm.recv_time[key] = clock-1.01
      if fault == 'gear':
        sm['carState'].gearShifter = 'drive'
      if fault == 'panda':
        sm['pandaStates'][0].controlsAllowed = True
      if fault == 'can':
        sm['carState'].canValid = False
    if sm.updated[key]:
      if fault == 'one' and ticks > 25:
        sm.updated[key] = False
        return
      sm.valid[key] = fault != 'never' and not (fault == 'interrupted' and ticks == 50)
      sm.recv_time[key] = clock
      if fault != 'duplicate' or ticks == 25:
        sm.logMonoTime[key] = round(clock*1e9)
      if fault == 'angles':
        sm[key].rpyCalib[0] = float('nan')
  monkeypatch.setattr(sm, 'update', update)
  monkeypatch.setattr(p.time, 'monotonic', lambda: clock)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  if fault in ('recover', 'interrupted'):
    p.await_model(params, sm, trace)
    assert ticks == (50 if fault == 'recover' else 100)
    first = trace[stage]['first_rejected'][key]
    assert not first['valid'] and not first['updated'] and first['reason'] == 'invalid'
    assert first['recv_age_ms'] == 6.232 and first['publish_age_ms'] == 179.996
    assert first['calibration']['observer_inputs']['cameraOdometry']['valid'] is False
    assert not trace['last_rejected_calibration']['valid'] and trace[stage]['accepted_calibration']['valid']
    assert trace[stage]['accepted_calibration']['status'] == 'calibrated'
    assert trace[stage]['calibration_updates'] == 2
    json.dumps(trace, allow_nan=False)
  else:
    match = {'never':'timeout', 'one':'receive_stale', 'duplicate':'advance', 'angles':'angles', 'gear':'P단',
             'can':'CAN', 'panda':'Panda', 'uncalibrated':'Calibration', 'recalibrating':'Calibration', 'invalid_status':'Calibration'}
    with pytest.raises(ValueError, match=match.get(fault, 'liveCalibration')):
      p.await_model(params, sm, trace)
    assert ticks == {'never':400, 'one':126, 'duplicate':50, 'angles':25}.get(fault, 1)


@pytest.mark.parametrize('fault', ['recover', 'silent', 'drive', 'partial', 'after_setup', 'uncalibrated', 'stale', 'second_gear',
                                  'frozen_road', 'old_road'])
def test_missing_model_outputs(monkeypatch, fault):
  observed, trace, ticks = [], {}, 0
  params = NS(get_bool=lambda k: k == 'IsOnroad')
  def subscriber():
    sm = SM()
    sm.seen.update(dict.fromkeys(p.OBSERVED, False))
    sm['wideRoadCameraState'] = NS(frameId=12)
    sm.seen['wideRoadCameraState'] = True
    sm.seen['drivingModelData'] = fault == 'partial'
    sm['liveCalibration'].validBlocks = 50
    sm.seen['modelV2'] = sm.valid['liveCalibration'] = bool(observed) and fault != 'silent'
    if fault == 'uncalibrated':
      sm['liveCalibration'].calStatus = 'uncalibrated'
    def update(wait):
      nonlocal ticks
      ticks += 1
      assert wait == 30 and ticks < 804
      now = 2+ticks/100
      sm['managerState'].processes[0].pid = 15 if ticks < 123 else 17
      for k in sm.seen:
        sm.recv_time[k], sm.logMonoTime[k] = now, round(now*1e9)
        sm.valid.setdefault(k, True)
        sm.updated[k] = sm.seen[k]
      if not sm.valid['liveCalibration']:
        sm.logMonoTime['liveCalibration'] -= 1_000_000_001 if fault == 'stale' else 165_336_000
      for k in (*p.FRAME_SERVICES, 'wideRoadCameraState'):
        sm[k].frameId += int(k != 'roadCameraState' or fault != 'frozen_road')
      if fault == 'old_road':
        sm.logMonoTime['roadCameraState'] -= 207_830_000
      if (fault == 'drive' and ticks == 401) or (fault == 'second_gear' and ticks == 402):
        sm['carState'].gearShifter = 'drive'
    sm.update = update
    return sm
  def capture(params, sm, ctx, trace):
    observed.append(sm)
    trace['stage'] = 'after_setup' if fault == 'after_setup' else 'startup'
    p.await_model(params, sm, trace)
    return 'accepted'
  monkeypatch.setattr(p, 'park_observer', subscriber)
  monkeypatch.setattr(p, 'capture', capture)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  monkeypatch.setattr(p.time, 'monotonic', lambda: 2+ticks/100)
  if fault == 'recover':
    result, final = p.capture_once_or_resubscribe(params, subscriber(), None, trace)
    assert result == 'accepted' and final is observed[1] and trace['startup']['calibration_updates'] == 2
  else:
    expected = {'silent':'No modelV2', 'drive':'P단', 'second_gear':'P단', 'uncalibrated':'Calibration', 'stale':'liveCalibration'}
    with pytest.raises((p.MissingModelOutputs, ValueError), match=expected.get(fault, 'admission timeout')):
      p.capture_once_or_resubscribe(params, subscriber(), None, trace)
  json.dumps(trace, allow_nan=False)
  assert len(observed) == (2 if fault in ('silent', 'second_gear', 'recover') else 1)
  if fault == 'frozen_road':
    assert not trace['startup']['road_advanced'] and trace['startup']['publishers']['roadCameraState']['non_advancing'] == 399
  if fault == 'old_road':
    assert trace['startup']['first_rejected']['roadCameraState']['publish_age_ms'] == 207.83
  if len(observed) == 2:
    assert observed[0] is not observed[1] and trace['resubscribed']
    first = trace['first_startup']
    assert first['road_advanced'] and first['new_frames'] == first['camera_frames'] == 0
    assert first['publishers']['wideRoadCameraState']['updates'] == 400
    assert first['processes']['modeld'] == dict(first_pid=15, pid=17, changes=1, running=True, expected=True)
    assert first['publishers']['liveCalibration']['valid_updates'] == 0
    assert first['first_rejected']['modelV2']['reason'] == 'missing'
    assert first['first_rejected']['liveCalibration']['calibration']['valid_blocks'] == 50


@pytest.mark.parametrize('fault', ['ok', 'eof', 'extra', 'invalid', 'controls', 'stale_camera', 'setup_backlog',
                                  'calibration_recovered', 'stable_invalid', 'capture_invalid', 'capture_angle'])
def test_capture_matches_published_main_extra_and_eof(monkeypatch, fault):
  sm = SM()
  camera = Camera()
  raw = bytearray(p.COUNT*12)
  trace = {}
  now = 3.
  def update(wait):
    nonlocal now
    now += .01
    for k in p.SERVICES:
      sm.recv_time[k], sm.logMonoTime[k] = now, int(now*1e9)
    fid = camera.i if camera.i else 0
    if trace['stage'] in ('startup', 'after_setup', 'stable_park'):
      fid = sm['modelV2'].frameId+1
    sm['roadCameraState'].frameId = fid
    sm.valid['liveCalibration'] = not (
      (fault == 'calibration_recovered' and trace['stage'] == 'startup' and 'first_rejected' not in trace['startup'])
      or (fault == 'stable_invalid' and trace['stage'] == 'stable_park') or (fault == 'capture_invalid' and fid == 10))
    if fault == 'capture_angle' and fid == 10:
      sm['liveCalibration'].rpyCalib = [0., float('nan'), 0.]
    if fault == 'setup_backlog' and trace['stage'] == 'after_setup' and 'first_rejected' not in trace['after_setup']:
      sm.recv_time['roadCameraState'] -= .000322
      sm.logMonoTime['roadCameraState'] -= 790_674_000
    if fault == 'stale_camera' and fid == 10:
      sm.logMonoTime['roadCameraState'] -= 790_674_000
    sm['modelV2'] = NS(frameId=fid, frameIdExtra=fid+int(fid == 10 and fault == 'extra'),
                       timestampEof=fid*50_000_000+1_000_000+int(fid == 10 and fault == 'eof'))
    sm.valid['modelV2'] = not (fault == 'invalid' and fid == 10)
    sm['carControl'].enabled = fault == 'controls' and fid == 10
  sm.update = update
  monkeypatch.setattr(p.time, 'monotonic', lambda: now)
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: camera.timestamp_eof)
  monkeypatch.setattr(p, 'vehicle', lambda _: None)
  monkeypatch.setattr(p.park, 'live_park_proof', lambda: (True, None))
  monkeypatch.setattr(p, 'connect_cameras', lambda _: [(camera, False)]*2)
  monkeypatch.setattr(p, 'camera_layout', lambda _: (4, 2, 12, 1))
  monkeypatch.setattr(p, 'geometry', lambda *a: [])
  monkeypatch.setattr(p, 'ram_buffer', lambda *a: raw)
  monkeypatch.setattr(p, 'no_external', lambda: None)
  params = NS(get_bool=lambda k: k == 'IsOnroad')
  if fault in ('ok', 'setup_backlog', 'calibration_recovered'):
    record, *_ = p.capture(params, sm, None, trace)
    if fault == 'calibration_recovered':
      assert trace['startup']['blocked_polls'] == 1 and trace['startup']['calibration_updates'] == 2
    if fault == 'setup_backlog':
      assert trace['after_setup']['blocked_polls'] == 1 and trace['last_issue']['publish_age_ms'] == 790.674
    assert set(trace['setup_ms']) == {'geometry', 'vision_ipc', 'ram', 'layout'}
    assert record['local_model_advance'] == 25 and trace['matched_camera_frames'] == 24 and any(raw)
    return
  errors = {'controls':'braking', 'invalid':'invalid', 'stale_camera':'publish_stale',
            'capture_angle':'angles',
            'stable_invalid':'liveCalibration: invalid', 'capture_invalid':'liveCalibration: invalid'}
  with pytest.raises(ValueError, match=errors.get(fault, 'alignment')):
    p.capture(params, sm, None, trace)
  assert not any(raw)
  if fault in ('extra', 'eof'):
    assert trace['missing_indices'] == [8]
  if fault == 'invalid':
    assert trace['stage'] == 'collect' and trace['last_issue']['frame'] == 10


@pytest.mark.parametrize('fault', ['ok', 'nan', 'signed_zero', 'stop'])
def test_repeat_policy_independent_history(monkeypatch, fault):
  batch = bytearray(p.BATCH)
  data = np.frombuffer(batch, np.uint8, p.COUNT*p.PIXELS).reshape(p.COUNT, -1)
  data[:, 0] = 1
  expected = np.frombuffer(batch, '<f4', p.COUNT*p.OUTPUTS, offset=p.COUNT*p.PIXELS).reshape(p.COUNT, -1)
  expected[:, -1] = np.arange(1, p.COUNT+1)
  expected[9, -1] += 1
  original = bytes(batch)
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(-512, None)})
  inputs = dict(prev_feat=np.zeros(512, np.float32), traffic_convention=np.zeros(2, np.float32))
  def guard():
    if fault == 'stop' and inputs['prev_feat'][-1] == 5:
      raise ValueError('Offroad lost')
  monkeypatch.setattr(p, 'guard_offroad', guard)
  def policy(warped):
    values = np.zeros((1, p.OUTPUTS), np.float32)
    values[0, -1] = inputs['prev_feat'][-1]+warped.flat[0]
    values[0, 0] = {'nan': np.nan, 'signed_zero': -0.}.get(fault, 0.)
    return NS(numpy=lambda: values),
  args = (batch, spec, {'run_policy': policy}, {}, inputs, lambda image, device: NS(realize=lambda: image))
  if fault in ('nan', 'stop'):
    with pytest.raises(ValueError):
      p.repeat_policy(*args)
  else:
    row = p.repeat_policy(*args)
    assert len(row['completed']) == 24 and row['different_values'] == (25 if fault == 'signed_zero' else 1)
  assert batch == original


@pytest.mark.parametrize('fault', ['ok', 'lost', 'duplicate', 'early_abort', 'exit', 'bad_stamp', 'stopped', 'serial', 'buffered',
                                   'no_clock', 'cold', 'no_digest', 'expired'])
def test_ssh_parallel_evidence(monkeypatch, fault):
  ticks = iter([100, 120, 160, 200, 250])
  monkeypatch.setattr(p.time, 'monotonic_ns', lambda: next(ticks))
  elapsed = {'no_clock': None, 'buffered': 10}.get(fault, 30)
  data = [bytes(range(1, 10)), bytes(range(10, 25)), json.dumps(dict(status='parked_replayed', receive_to_end_ns=elapsed)).encode(), b'']
  if fault == 'early_abort':
    data = [b'{"status":"aborted","phase":"startup","error":"denied"}', b'']
  if fault == 'lost':
    data[1] = data[1][:-1]
  if fault == 'duplicate':
    data[1] = b'\x09'
  monkeypatch.setattr(p.os, 'read', lambda *a: data.pop(0))
  monkeypatch.setattr(p.select, 'select', lambda *a: ([1], [], []))
  peer = NS(stdout=NS(fileno=lambda: 1), wait=lambda timeout: int(fault == 'exit'))
  sent = []
  stamps = list(range(121, 145)) if fault == 'serial' else list(range(101, 125))
  if fault == 'bad_stamp':
    stamps[-1] = stamps[0]
  if fault == 'expired':
    stamps[-1] = 60_000_000_100
    ticks = iter([100, 120, 160, 60_000_000_200])
  receipt = dict(completed=stamps, different_values=0, warm_ns=0 if fault == 'cold' else 10,
                 output_sha256=None if fault == 'no_digest' else 'c'*64)
  sync = NS(send_bytes=sent.append, poll=lambda wait: True,
            recv_bytes=lambda n: json.dumps(receipt).encode())
  def check():
    if fault == 'stopped':
      raise ValueError('Offroad lost')
  if fault not in ('ok', 'serial', 'buffered'):
    with pytest.raises((ValueError, RuntimeError)):
      p.parallel_report(peer, sync, check, 90)
    return
  _, row = p.parallel_report(peer, sync, check, 90)
  assert row['local_completions_during_replies'] == (19 if fault == 'ok' else 0)
  assert sent == [b'start']


def test_shipped_worker_real_socket_recovery(source):
  replay = source['ParkedReplay']('ab'*32)
  replay.received_ns = p.time.monotonic_ns()
  replay.data = bytearray(p.BATCH)
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state':slice(-512, None)})
  local = np.frombuffer(replay.data, '<f4', p.COUNT*p.OUTPUTS, offset=p.COUNT*p.PIXELS).reshape(p.COUNT, -1)
  local[:, -1] = np.arange(1, 25)
  replay.digest = hashlib.sha256(replay.data).hexdigest()
  calls = []
  def run(img, packed):
    calls.append(int(packed[-1]))
    out = np.zeros(p.OUTPUTS, np.float16)
    out[-1] = 1+packed[-1]
    return out
  resets = []
  replay.reference(spec, run, lambda: resets.append(1), source['usb_controls'], inject=source['panel_recovery'])
  assert calls == list(range(24)) + [0, 1, 2]*7 + list(range(24)) and len(resets) == 8
  reference = [row.astype('<f2').tobytes() for row in local[:4]]
  times = [1]*24
  gpu = NS(times=times, middle=NS(frames=24), bundle=NS(times=times), policy=NS(times=times))
  left, right = os.pipe()
  with os.fdopen(left, 'rb') as reader, os.fdopen(right, 'wb') as writer:
    row = replay.measure(spec, run, gpu, dict(selected='arm_chain', fixed_exact=24, photo_exact=24), progress_fd=writer.fileno())
    assert reader.read(24) == bytes(range(1, 25))
  assert len(json.dumps(row)) < 4092 and p.validate_result(row, replay.digest)
  assert 0 < row['receive_to_end_ns'] < p.time.monotonic_ns()-replay.received_ns
  assert p.verify_parked_recovery(row['recovery'], reference) == 7
  assert row['recovery']['before_237ms'] and len(row['recovery']['elapsed_ms']) == 7
  for field in ('attempt_ms', 'same_frame_sha256', 'rejoin_sha256', 'quarantine_ms', 'next_frame_sha256'):
    with pytest.raises(ValueError):
      p.verify_parked_recovery(dict(row['recovery'], **{field: None}), reference)


def _spawn_shadow(parent, raw, layout, transforms, batch, sync):
  import time
  assert parent == os.getppid() and raw is layout is transforms is None
  with sync:
    sync.send_bytes(b'ready')
    assert sync.poll(10) and sync.recv_bytes() == b'start'
    times = []
    for _ in range(p.COUNT):
      times.append(time.monotonic_ns())
      time.sleep(.001)
    sync.send_bytes(json.dumps(dict(completed=times, different_values=0, output_sha256='a'*64, warm_ns=1234)).encode())


@pytest.mark.parametrize('interrupt', [False, True, 'ready_loss', 'startup_loss', 'late_ready'])
def test_parallel_worker_over_private_pipes(monkeypatch, interrupt):
  ctx = p.multiprocessing.get_context('spawn')
  original = {c.pid for c in p.multiprocessing.active_children()}
  batch = ctx.RawArray('B', 512)
  # The remote command here is a local Python subprocess, with no network access.
  peer = """import json, sys, time
print('ready', flush=True)
assert sys.stdin.buffer.read(512) == bytes(512)
start = time.monotonic_ns()
for i in range(24):
  sys.stdout.buffer.write(bytes([i+1]))
  sys.stdout.buffer.flush()
  time.sleep(.012)
print(json.dumps(dict(status='parked_replayed', receive_to_end_ns=time.monotonic_ns()-start)))
"""
  if interrupt == 'startup_loss':
    peer = "import time; time.sleep(4)"
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p.probe, 'guard', lambda: None)
  monkeypatch.setattr(p.probe, 'require_usb_route', lambda iface: None)
  monkeypatch.setattr(p.probe, 'ssh_command', lambda _: [sys.executable, '-I', '-B', '-c', peer])
  monkeypatch.setattr(p, 'replay_source', lambda d: 'unused')
  monkeypatch.setattr(p, 'local_replay', _spawn_shadow)
  monkeypatch.setattr(p, 'memory_floor', lambda _: None)
  checks = []
  def check(*, force=False):
    checks.append(True)
    if interrupt is True and len(checks) == 2:
      raise ValueError('Ignition changed')
    if interrupt == 'ready_loss' and force:
      raise ValueError('USB changed at ready')
    if interrupt == 'startup_loss' and peer_started:
      raise ValueError('Listener lost during startup')
  peer_started = []
  if interrupt == 'late_ready':
    offset = [0]
    monkeypatch.setattr(p, 'time', NS(monotonic=lambda: time.monotonic()+offset[0]))
    read_peer = p.probe.read_peer
    def delayed(*args, **kwargs):
      read_peer(*args, **kwargs)
      offset[0] = 25
    monkeypatch.setattr(p.probe, 'read_peer', delayed)
    monkeypatch.setattr(p, 'upload', lambda *a: pytest.fail('no upload after readiness deadline'))
    with pytest.raises(ValueError, match='readiness deadline'):
      p.remote(batch, '', ctx, check)
  elif interrupt == 'startup_loss':
    child = p.probe.child
    @contextmanager
    def waiting(cmd):
      with child(cmd) as proc:
        peer_started.append(True)
        yield proc
    monkeypatch.setattr(p.probe, 'child', waiting)
    monkeypatch.setattr(p, 'upload', lambda *a: pytest.fail('no upload before ready'))
    with pytest.raises(ValueError, match='Listener lost during startup'):
      p.remote(batch, '', ctx, check)
  elif interrupt == 'ready_loss':
    monkeypatch.setattr(p, 'upload', lambda *a: pytest.fail('No camera writes on loss'))
    with pytest.raises(ValueError, match='USB changed at ready'):
      p.remote(batch, '', ctx, check)
  elif interrupt:
    with pytest.raises(ValueError, match='Ignition changed'):
      p.remote(batch, '', ctx, check)
  else:
    row, parallel = p.remote(batch, '', ctx, check)
    assert row['status'] == 'parked_replayed' and parallel['local_completions_during_replies'] > 0
  assert not ({c.pid for c in p.multiprocessing.active_children()} - original)


@pytest.mark.parametrize('fault', ['ok', 'late', 'stale', 'short', 'overlap', 'lost', 'nan', 'signed_zero', 'duplicate', 'disconnect'])
def test_bulk_shadow_receipt(monkeypatch, fault):
  slot = bytearray(p.level5.RAW_SIZE+4*p.OUTPUTS)
  stamps = iter([10, 40, 60 if fault == 'late' else 50])
  monkeypatch.setattr(p, 'time', NS(perf_counter_ns=lambda: next(stamps)))
  monkeypatch.setattr(p.level5, 'bulk_remaining', lambda _: .01)
  stats = {}
  receipt = struct.pack('<IQQ', int(fault == 'stale'), 35 if fault == 'overlap' else 12, 36)
  pipe = NS(poll=lambda _: fault != 'lost', recv_bytes=lambda _: receipt[:5] if fault == 'short' else receipt,
            send_bytes=lambda data: None)
  observer = p.BulkShadow(slot, pipe, stats)
  observer.prepare(np.zeros((6,128,256), np.uint8))
  _, packet = observer.submit(0, np.zeros(512, np.float32), 60)
  assert packet.readonly and packet.obj is slot
  if fault == 'duplicate':
    with pytest.raises(ValueError, match='dispatch'):
      observer.submit(0, np.ones(512, np.float32), 60)
    assert not any(packet[p.PIXELS+80:])
    return
  if fault == 'disconnect':
    def disconnect(size):
      raise EOFError
    pipe.recv_bytes = disconnect
    with pytest.raises(ValueError, match='disconnected'):
      observer.compare(np.zeros(p.OUTPUTS, np.float32), (11, 13, 33))
    return
  values = np.zeros(p.OUTPUTS, np.float32)
  if fault in ('nan', 'signed_zero'):
    values[0] = np.nan if fault == 'nan' else -0.
  if fault in ('ok', 'overlap'):
    observer.compare(values, (11, 13, 33))
    assert stats['frames'] == 1 and stats['overlaps'] == int(fault == 'ok')
  else:
    with pytest.raises(ValueError, match={'lost':'timeout', 'nan':'output', 'signed_zero':'differ'}.get(fault, 'receipt')):
      observer.compare(values, (11, 13, 33))
    assert stats['different_values'] == int(fault == 'signed_zero')


def test_shared_slot_no_write_on_expired_dispatch():
  slot = bytearray(p.level5.RAW_SIZE+4*p.OUTPUTS)
  observer = p.BulkShadow(slot, None, {})
  planes = np.ones((6,128,256), np.uint8)
  observer.prepare(planes)
  with pytest.raises(ValueError, match='already bound'):
    observer.prepare(planes)
  with pytest.raises(ValueError, match='deadline'):
    observer.submit(0, np.ones(512, np.float32), time.perf_counter_ns()-1)
  assert observer.pending is None and not any(slot)


@pytest.mark.parametrize('fault', ['ok', 'feedback', 'offroad'])
def test_parallel_synthetic_slots(monkeypatch, fault):
  # Stress the real shared slot and pipe, not a simulated clock or hardware speed claim.
  from concurrent.futures import ThreadPoolExecutor
  ctx = p.multiprocessing.get_context('spawn')
  slot = ctx.RawArray('B', p.level5.RAW_SIZE+4*p.OUTPUTS)
  sender, worker = ctx.Pipe()
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  inputs = dict(prev_feat=np.zeros((1, 512), np.float32), desire=np.zeros(8, np.float32),
                traffic_convention=np.zeros((1, 2), np.float32), action_t=np.zeros((1, 2), np.float32))
  planes = np.broadcast_to(np.arange(256, dtype=np.uint8), (6, 128, 256))
  stats = {}
  observer = p.BulkShadow(slot, sender, stats)
  observer.prepare(planes)
  calls = 0
  def guard():
    if fault == 'offroad' and calls == 2:
      raise ValueError('Offroad lost')
  monkeypatch.setattr(p, 'guard_offroad', guard)
  monkeypatch.setattr(p, 'memory_floor', lambda _: None)
  def policy(warped):
    nonlocal calls
    assert warped[0, 0, 0, 0] == (-calls)%256
    assert inputs['desire'][calls%8] == 1 and inputs['traffic_convention'][0, 0] == 1
    assert inputs['action_t'][0, 1] == -.125 and inputs['prev_feat'][0, 0] == calls
    calls += 1
    return NS(numpy=lambda: np.full((1, p.OUTPUTS), calls, np.float32)),
  def tensor(data, device):
    assert device == 'QCOM'
    return NS(realize=lambda: data)
  with ThreadPoolExecutor(max_workers=1) as pool, sender, worker:
    task = pool.submit(p.bench_qcom_loop, slot, worker, spec, dict(run_policy=policy), {}, inputs, tensor)
    for i in range(9001):
      hidden = np.full(512, i, np.float32)
      if i == 1 and fault == 'feedback':
        hidden[511] = -1.
      if i % 2:
        observer.stage_image(i)
        with pytest.raises(ValueError, match='fixture order'):
          observer.stage_image(i)
      image, packet = observer.submit(i, hidden, time.perf_counter_ns()+5_000_000_000)
      if i == 0:
        with pytest.raises(ValueError, match='fixture order'):
          observer.stage_image(1)
      assert image.readonly and packet.readonly and packet.obj is image.obj is slot
      assert bytes(packet[p.PIXELS:]) == p.level5.bridge_state(p.level5.usb_controls(i, hidden))
      if i == 1 and fault != 'ok':
        with pytest.raises(ValueError, match='input drift' if fault == 'feedback' else 'Offroad lost'):
          task.result(timeout=2)
        assert stats['frames'] == 1
        return
      tick = time.perf_counter_ns()
      observer.compare(np.full(p.OUTPUTS, i+1, np.float32), (tick, tick, tick+1))
    task.result(timeout=2)
    assert calls == stats['frames'] == 9001 and stats['different_values'] == 0


@pytest.mark.parametrize('flags', [[], ['--prefer-home-bulk'], ['--require-home-bulk']])
def test_parallel_cli_fails_without_proven_composite(monkeypatch, flags):
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench',
                                   '--test-jetlink-home-hud', '--parallel-qcom', *flags])
  monkeypatch.setattr(p.level5, 'agnos_profile', dict)
  monkeypatch.setattr(p.level5, 'bulk_gadget', lambda: (0x1209, 1))
  monkeypatch.setattr(p.level5, 'run_cli', lambda *a: pytest.fail('Reached worker'))
  if flags == ['--require-home-bulk']:
    assert p.level5.main() == 1
  else:
    with pytest.raises(SystemExit):
      p.level5.main()


def test_parallel_verdict_requires_9001_complete_overlaps_and_recovery():
  proof = dict(profile='18.4', mapped=True, mapped_since_ns=1, interface=3)
  hello = dict(interface=3, elapsed_ns=100, request_wire_bytes=16384, agnos_owner=proof)
  usb = dict(received_sha256=p.level5.RENDERER_BASELINE, transport='ffs_bulk', frames=9001, bulk_hello=hello,
             wake=dict(clock='absolute_timerfd', samples=9000, expirations=9000, late_before_guard=0),
             ncm_monitor=dict(samples=451, max_gap_ns=1_050_000_000, passed=True), first_ms=35, worst_ms=dict(total=47),
             steady_slot_hz=20, misses=0, skipped=0, service_over_50ms=0)
  row = dict(output_sha256=p.level5.RENDERER_BASELINE, usb=usb, bulk=dict(interface=3, frames=9001),
             sample_byte_identical=True, sample_20hz_exact=True, static_original=[0]*6, original=[0]*6,
             panel20=dict(missed=0, skipped=0, late_total=0, writes=9000, peak_render_and_output_ns=50_000_000))
  control = dict(recovery=dict(before_237ms=True, before_700ms=True))
  shadow = dict(frames=9001, overlaps=9001, different_values=0, clean_exit=True, warmup_ns=200_000_000,
                peak_policy_ns=27_000_000, peak_wait_ns=1_000_000)
  report = dict(status='native_usb_measured', frames=9001, usb_inference_measured=True,
                paths=dict(native_tuned=row, native_control=control), previous_6001_identical=True, previous_9001_identical=True,
                bulk_probe='present', ai_path_requested='ffs_bulk', ai_path_measured='ffs_bulk', agnos_owner_required=True,
                ncm_preservation=dict(same_usb0=True, same_listener=True), parallel_qcom_requested=True, parallel_qcom=shadow,
                renderer_bench=dict(source='cluster_sim_drive', writes_20fps=True, render_and_output_within_50ms=True,
                                    simultaneous_pass=True))
  assert p.level5.home_verdict(report)['passed']
  for field, value in [('overlaps', 9000), ('frames', 9000), ('different_values', 1), ('different_values', False),
                       ('clean_exit', False), ('warmup_ns', None), ('peak_policy_ns', 50_000_001)]:
    assert not p.level5.home_verdict(dict(report, parallel_qcom=dict(shadow, **{field: value})))['passed']
  for record, key, bad in [(usb, 'first_ms', 50.000001), (usb, 'skipped', 1), (row['panel20'], 'missed', 1),
                           (usb, 'wake', None), (usb['wake'], 'samples', 8999), (usb['wake'], 'clock', 'sleep'),
                           (usb['wake'], 'expirations', 9001), (usb['wake'], 'late_before_guard', 1),
                           (control['recovery'], 'before_237ms', False), (usb['ncm_monitor'], 'passed', False),
                           (report['ncm_preservation'], 'same_listener', False)]:
    original = record[key]
    record[key] = bad
    assert not p.level5.home_verdict(report)['passed']
    record[key] = original


@pytest.mark.parametrize('fault', ['ok', 'missing_receipts', 'startup', 'exit'])
def test_parallel_cli_requires_worker_and_clean_shutdown(monkeypatch, capsys, fault):
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench',
                                   '--test-jetlink-home-hud', '--parallel-qcom', '--require-home-bulk'])
  monkeypatch.setattr(p.level5, 'agnos_profile', lambda: dict(version='18.4', setup='18.4', bind_sequence='set_adb_after_adbd'))
  monkeypatch.setattr(p.level5, 'bulk_gadget', lambda: (0x04d8, 0x1234))
  proof = dict(profile='18.4', mapped=True, mapped_since_ns=1, interface=3)
  monkeypatch.setattr(p.level5, 'agnos_owner_proof', lambda iface: proof)
  monkeypatch.setattr(p.level5, 'home_ncm_snapshot', lambda: dict(usb0_ifindex=11, carrier=True, port7000_listeners=[123]))
  sentinel = object()
  @contextmanager
  def shadow(stats):
    if fault == 'startup':
      raise ValueError('Missing installed model')
    yield sentinel
    if fault == 'exit':
      raise ValueError('Shutdown error')
    if fault == 'ok':
      stats.update(frames=9001, overlaps=9001, peak_policy_ns=10, peak_wait_ns=10, different_values=0, warmup_ns=5, clean_exit=True)
  def client(mode, **kwargs):
    assert mode == p.level5.NATIVE_USB and kwargs['shadow'] is sentinel and kwargs['soak'] and kwargs['panel']
    usb = dict(ncm_monitor=dict(samples=451, max_gap_ns=1_050_000_000, passed=True))
    return dict(status='aborted', paths=dict(native_tuned=dict(usb=usb)))
  monkeypatch.setattr(p, 'bench_qcom', shadow)
  monkeypatch.setattr(p.level5, 'client', client)
  assert p.level5.main() == 1
  row = json.loads(capsys.readouterr().out)
  assert row['parallel_qcom_requested'] is True and not row['home_bench']['passed']
  assert bool(row['parallel_qcom']) is (fault == 'ok')
  assert not row['driving_approved'] and not row['vehicle_fallback_verified']


def _blocked_qcom(parent, slot, worker):
  with worker:
    assert parent == os.getppid()
    slot[0] = 1
    worker.send_bytes(struct.pack('<Q', 123))
    worker.poll(10)


def test_parallel_abort_cleans_slot_and_child(monkeypatch, tmp_path):
  monkeypatch.setattr(p, 'SHADOW_LOCK', tmp_path/'shadow.lock')
  children = {c.pid for c in p.multiprocessing.active_children()}
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', NS(Params=lambda: NS(get_bool=lambda _: False)))
  monkeypatch.setattr(p, 'guard_offroad', lambda: None)
  monkeypatch.setattr(p, 'memory_floor', lambda _: None)
  monkeypatch.setattr(p.probe, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'bench_qcom_worker', _blocked_qcom)
  monkeypatch.setattr(p, 'ram_buffer', lambda ctx, size: ctx.RawArray('B', size))
  stats = {}
  with pytest.raises(ValueError, match='lost'):
    with p.bench_qcom(stats) as shadow:
      assert shadow.slot[0] == 1 and stats['warmup_ns'] == 123
      with pytest.raises(BlockingIOError), p.shadow_lock():
        pytest.fail('Concurrent parked capture admitted')
      raise ValueError('Offroad lost')
  assert not any(shadow.slot) and not stats.get('clean_exit')
  assert not ({c.pid for c in p.multiprocessing.active_children()} - children)
