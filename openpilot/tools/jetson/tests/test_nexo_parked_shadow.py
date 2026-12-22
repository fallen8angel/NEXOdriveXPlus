"""Read-only FE observation and isolated replay. No vehicle, device or attached Camera required."""
import ast
import base64
import hashlib
import inspect
import json
import os
import shlex
import sys
import threading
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
                     liveCalibration=NS(calStatus='calibrated'), modelV2=NS(frameId=400))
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
  ('carControl', 'enabled', True), ('liveCalibration', 'calStatus', 'uncalibrated')])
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
    p.wait_offroad(NS(get_bool=lambda _: False), sm)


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


def sample(fault='ok', cls=p.ParkedReplay):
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


@pytest.mark.parametrize('field', ['frames', 'screen_exact', 'fixed_exact', 'gpu_frames', 'batch_sha256', 'comparisons'])
def test_forged_receipt(field):
  report, digest = sample()
  report[field] = {} if field == 'comparisons' else 0
  with pytest.raises(ValueError):
    p.validate_result(report, digest)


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


def test_flags_are_required(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['parked_shadow.py'])
  with pytest.raises(SystemExit):
    p.main()


@pytest.mark.parametrize('fault', ['ok', 'old', 'manager', 'device', 'duplicate', 'restart', 'should_run', 'ignition', 'controls', 'unknown'])
def test_shutdown_needs_fresh_manager_and_device(monkeypatch, fault):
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
  if fault == 'ok':
    p.wait_offroad(params, sm)
    assert len(seen) == 2
  else:
    with pytest.raises((ValueError, TimeoutError)):
      p.wait_offroad(params, sm)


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


@pytest.mark.parametrize('fault', ['ok', 'offroad', 'qcom', 'listener', 'iface', 'remote', 'mismatch'])
def test_phase_order_and_erasure(monkeypatch, fault):
  raw, order = bytearray(b'private'), []
  result, _ = sample('comma' if fault == 'mismatch' else 'ok')
  before = dict(carrier=True, usb0_ifindex=7, port7000_listeners=[8])
  after = dict(before, usb0_ifindex=5 if fault == 'iface' else 7, port7000_listeners=[0] if fault == 'listener' else [8])
  monkeypatch.setattr(p.level5, 'home_ncm_snapshot', iter([before, after]).__next__)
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
  def remote(batch, digest):
    assert not any(raw)
    step('remote')
    return dict(result, batch_sha256=digest)
  monkeypatch.setattr(p, 'wait_offroad', lambda *a: step('offroad'))
  monkeypatch.setattr(p, 'local_checked', lambda *a: step('qcom'))
  monkeypatch.setattr(p, 'remote', remote)
  report = {'exact': False}
  if fault in ('ok', 'mismatch'):
    p.observe(report, b'payload', None, None, None)
    assert report['exact'] == (fault == 'ok')
    assert order == ['offroad', 'qcom', 'remote']
  else:
    with pytest.raises(ValueError):
      p.observe(report, b'payload', None, None, None)
    assert not report['exact']
    if fault in ('offroad', 'qcom'):
      assert 'remote' not in order
  assert not any(raw)


def test_worker_killed_when_state_changes(monkeypatch):
  events = []
  child = NS(start=lambda: events.append('started'), is_alive=lambda: True, kill=lambda: events.append('killed'),
             join=lambda: events.append('joined'), close=lambda: events.append('closed'))
  def check():
    if events:
      raise ValueError('Onroad')
  monkeypatch.setattr(p, 'check_stopped', lambda _: check())
  monkeypatch.setattr(p, 'memory_floor', lambda _: None)
  with pytest.raises(ValueError, match='Onroad'):
    p.local_checked(NS(Process=lambda **kw: child), None, None, None, None, None)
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
