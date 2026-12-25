"""No physical devices. Exercise the actual FE CPU worker interface over anonymous pipes."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.tools.nexo_usb import parked_cpu as c
from openpilot.tools.jetson.tests.test_nexo_parked_shadow import Camera as SmallCamera, SM


def test_road_devices_have_independent_workers():
  root = Path(c.__file__).resolve().parents[2]/'system/camerad/cameras'
  src = (root/'spectra.cc').read_text()
  assert 'if (road_stream()) frame_wait = std::make_unique<AsyncFrameWait>();' in src
  assert src.index('frame_wait.reset()') < src.index('camera_close();')
  assert 'return cc.stream_type == VISION_STREAM_ROAD || cc.stream_type == VISION_STREAM_WIDE_ROAD;' in (root/'spectra.h').read_text()
  assert 'assert(sensor_fd >= 0);' in src
  assert 'bool ret = !expired && processFrame(' in src


def test_source_pins_original_only():
  source = c.worker_program()
  compile(source, '<cpu>', 'exec')
  assert len(source) < 100000
  assert len(c.worker_source('ab'*32)) < len(source)
  for token in ('session.get_providers()', 'CPUExecutionProvider', 'onnx_contract.inspect_model', 'reference.session',
                'def panel_history(', 'resettable=True', 'replay.exercise(spec, run, run.reset, panel_recovery)',
                'supervisor.RUNTIME_FLOOR', 'protected_data(ROOT)', 'verify_whole_vendor(', 'take_research_lock(lock)'):
    assert token in source
  for token in ('host_main(', 'PubMaster(', 'pub_sock(', 'put_bool(', 'systemctl', 'sudo ', 'build_engine(', 'np.save(',
                'guard_offroad =', 'local_policy(', 'start_panel('):
    assert token not in source and token not in inspect.getsource(c)
  with pytest.raises(ValueError):
    c.worker_source('bad')


def test_worker_program_is_identical_and_never_reinspected_after_capture(monkeypatch):
  for obj in (c.v.BoundCPU, c.ParkedReplay):
    assert c.worker_definition(obj) == inspect.getsource(obj)
  with pytest.raises(ValueError, match='Unexpected CPU worker class'):
    c.worker_definition(c.RoadWatch)
  original = inspect.getsource
  def forbid_class_scan(obj):
    assert not inspect.isclass(obj)
    return original(obj)
  monkeypatch.setattr(inspect, 'getsource', forbid_class_scan)
  c.worker_program.cache_clear()
  c.packed_program.cache_clear()
  try:
    code = c.worker_program()
    packed = c.packed_program()
    assert packed == c.v.bundle_source(code)
    monkeypatch.setattr(c.v, 'bundle_source', lambda src: pytest.fail('packing after capture'))
    monkeypatch.setattr(c, 'worker_definition', lambda obj: pytest.fail('source work after capture'))
    for digest in ('ab'*32, 'cd'*32):
      assert c.worker_source(digest) == packed+f'\ncpu_host({digest!r})\n'
    with pytest.raises(ValueError):
      c.worker_source('A'*64)
  finally:
    c.worker_program.cache_clear()
    c.packed_program.cache_clear()


@pytest.mark.parametrize('fault', ['none', 'lost_park', 'route', 'late_veto'])
def test_slow_local_read_keeps_main_thread_checking(fault):
  report, checks = {}, []
  caller = threading.get_ident()
  resume, finished = threading.Event(), threading.Event()
  def read():
    assert threading.get_ident() != caller
    assert resume.wait(2)
    finished.set()
    if fault == 'route':
      raise ValueError('route lost')
    return 'verified'
  def guard():
    assert threading.get_ident() == caller
    checks.append(True)
    # Keep >=40 ms of simulated latency and require four checks during it.
    if len(checks) == 5:
      if fault == 'lost_park':
        raise ValueError('park lost')
      resume.set()
    if fault == 'late_veto' and finished.is_set():
      raise ValueError('park lost')
  try:
    with c.local_reads() as pool:
      if fault == 'none':
        assert c.guarded_read(report, 'probe', guard, read, pool=pool) == 'verified'
        assert len(checks) >= 6 and 'stopped_at' not in report
      else:
        with pytest.raises(ValueError, match='route lost' if fault == 'route' else 'park lost'):
          c.guarded_read(report, 'probe', guard, read, pool=pool)
        assert report['stopped_at'] == 'probe'
        if fault == 'lost_park':
          assert not finished.is_set()
    assert report['step_ms']['probe'] >= 40
  finally:
    resume.set()
    assert finished.wait(2)


def test_reuse_reader_without_reusing_its_result():
  report, calls = {}, []
  def read(n):
    calls.append((threading.get_ident(), n))
    return n
  with c.local_reads() as pool:
    for i, key in enumerate(('ssh_config', 'connect_route', 'upload_route')):
      assert c.guarded_read(report, key, lambda: None, read, i, pool=pool) == i
  assert len(calls) == 3 and len({tid for tid, _ in calls}) == 1 and calls[0][0] != threading.get_ident()


@pytest.mark.parametrize('case', ['one', 'many', 'none', 'ignored', 'extra_worker', 'provider', 'held', 'changed_model'])
def test_only_the_single_cpu_candidate_changes_session(monkeypatch, tmp_path, case):
  order = []
  original = tmp_path/'original.onnx'
  original.write_bytes(b'changed' if case == 'changed_model' else b'fixture')
  monkeypatch.setattr(c, 'MODEL', hashlib.sha256(b'fixture').hexdigest())
  class Options:
    def add_session_config_entry(self, key, value):
      assert key == 'session.intra_op.allow_spinning' and value == '0'
      self.spin = value

    def get_session_config_entry(self, key):
      assert key == 'session.intra_op.allow_spinning'
      return '1' if case == 'ignored' else self.spin

  def close():
    order.append('close')
    if case != 'held':
      ref.session = None

  def create(path, sess_options, providers):
    assert path == str(original) and providers == ['CPUExecutionProvider']
    assert ref.session is None
    assert (sess_options.intra_op_num_threads, sess_options.inter_op_num_threads) == (1, 1)
    if case == 'extra_worker':
      sess_options.intra_op_num_threads = 2
    order.append('new')
    return NS(get_providers=lambda: [] if case == 'provider' else providers, get_session_options=lambda: sess_options,
              get_outputs=lambda: [NS(name='outputs')])

  ref = NS(session=object(), close=close)
  ort = NS(SessionOptions=Options, InferenceSession=create, GraphOptimizationLevel=NS(ORT_DISABLE_ALL=0))
  monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
  monkeypatch.setattr(c, 'BoundCPU', lambda session: session)
  if case == 'many':
    assert c.comparison_binding(ref, original, 2) is ref.session and not order
  elif case == 'one':
    session = c.comparison_binding(ref, original, 1)
    assert order == ['close', 'new'] and session.get_session_options().spin == '0'
  else:
    with pytest.raises(ValueError):
      c.comparison_binding(ref, original, 0 if case == 'none' else 1)
    if case in ('none', 'held', 'changed_model'):
      assert 'new' not in order


def test_camera_batch_digest_is_guarded_and_byte_identical():
  batch = bytearray(range(256))*(c.BATCH//256)
  checks = []
  assert c.batch_digest(batch, lambda: checks.append(True)) == hashlib.sha256(batch).hexdigest()
  assert len(checks) == 5
  def reject():
    raise ValueError('lost ignition')
  with pytest.raises(ValueError, match='lost ignition'):
    c.batch_digest(batch, reject)


@pytest.mark.parametrize('fault', ['none', 'timeout', 'late_success', 'disconnect', 'veto'])
def test_pending_visionipc_wait_services_model_without_new_deadline(monkeypatch, fault):
  elapsed = 0
  polls, checks = [], []
  def recv(ms):
    nonlocal elapsed
    polls.append(ms)
    elapsed += ms
    if fault == 'late_success' and elapsed >= 80 or fault == 'none' and elapsed >= 48:
      return object()
    return None
  def check():
    checks.append(elapsed)
    if fault == 'veto' and elapsed == 24:
      raise ValueError('Lost park')
  camera = NS(recv=recv, is_connected=lambda: fault != 'disconnect', frame_id=33, timestamp_sof=1, timestamp_eof=2)
  monkeypatch.setattr(c.time, 'perf_counter_ns', lambda: elapsed*1_000_000)
  waits = {}
  def read():
    return c.p.pair([(camera, False)]*2, check, poll_model=True, waits=waits, index=8)
  if fault == 'none':
    assert read()[0][1] == 33 and checks == [0, 12, 24, 36]
  else:
    with pytest.raises(ValueError, match={'disconnect': 'disconnected', 'veto': 'Lost park'}.get(fault, 'timeout')):
      read()
    assert elapsed == {'disconnect': 12, 'veto': 24}.get(fault, 80)
  assert max(polls) <= 12
  assert waits['road']['wall_ms'] == waits['road']['recv_ms'] == elapsed
  assert waits['road']['index'] == 8 and waits['road']['calls'] == len(polls)


def test_padded_nv12_and_ties(monkeypatch):
  w, h = 514, 274
  stride, rows, _, size = get_nv12_info(w, h)
  layout = (w, h, size, 2)
  raw = bytearray(c.COUNT*size*2)
  src = np.frombuffer(raw, np.uint8).reshape(24, 2, size)
  src[:] = np.random.default_rng(41).integers(0, 256, src.shape, np.uint8)
  identity = np.eye(3, dtype=np.float32)
  class Camera:
    def __init__(self, view):
      self.width, self.height, self.stride, self.uv_offset, self.buffer_len = w, h, stride, rows*stride, size
      self.frames = iter(view)
      self.frame_id = 0

    def recv(self, ms):
      self.frame_id += 1
      self.timestamp_sof = self.frame_id*50_000_000
      self.timestamp_eof = self.timestamp_sof+11_000_000
      self.data = memoryview(next(self.frames))
      return self
  cameras = [(Camera(src[:, i]), bool(i)) for i in range(2)]
  monkeypatch.setattr(c.p.time, 'monotonic_ns', lambda: cameras[0][0].timestamp_eof)
  data = bytearray(c.BATCH)
  indices = c.projection_indices(layout, [identity]*2, lambda: None)
  digest = hashlib.sha256()
  capture = c.p.collect(cameras, layout, lambda: None, data, indices=indices, digest=digest)
  assert digest.digest() == hashlib.sha256(data).digest()
  assert capture['pair_hash_total_ms'] >= capture['max_pair_hash_ms'] >= 0
  result = np.frombuffer(data, np.uint8).reshape(24, 2, 6, 128, 256)
  for i, (row, col) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
    np.testing.assert_array_equal(result[:, :, i], src[:, :, :256*stride].reshape(24, 2, 256, stride)[:, :, row::2, col:512:2])
  uv = src[:, :, rows*stride:(rows+128)*stride].reshape(24, 2, 128, stride)
  np.testing.assert_array_equal(result[:, :, 4], uv[:, :, :, :512:2])
  np.testing.assert_array_equal(result[:, :, 5], uv[:, :, :, 1:512:2])
  identity[0, 2] = .5
  assert c.warp_indices(w, h, identity)[:4, 0, 0].tolist() == [0, stride, 2, stride+2]
  with pytest.raises(ValueError):
    c.projection_indices((*layout[:3], 1), [identity], lambda: None)
  with pytest.raises(FloatingPointError):
    c.warp_indices(w, h, np.zeros_like(identity))


@pytest.mark.parametrize('fault', ['frozen_projection', 'replaced', 'expired', 'lost_park'])
def test_direct_projection_rejects_bad_pairs(monkeypatch, fault):
  first, second = SmallCamera(), SmallCamera()
  maps = [np.full(c.PIXELS//2, i, dtype=np.intp) for i in (1, int(fault != 'frozen_projection'))]
  clock = [0]
  take = np.take
  def gather(*args, **kwargs):
    take(*args, **kwargs)
    if second.i == 5 and args[1] is maps[1]:
      if fault == 'replaced':
        # Mutate the same VisionBuf immediately before the post-copy check.
        second.current.frame_id += 1
      elif fault == 'expired':
        clock[0] = 150_000_000
  recv = second.recv
  def remember(ms):
    second.current = recv(ms)
    return second.current
  def check():
    if fault == 'lost_park' and first.i == 6:
      raise ValueError('Lost park')
  monkeypatch.setattr(second, 'recv', remember)
  monkeypatch.setattr(c.p.np, 'take', gather)
  monkeypatch.setattr(c.time, 'monotonic_ns', lambda: first.timestamp_eof + clock[0])
  errors = {'frozen_projection': 'Frozen', 'replaced': 'changed during copy', 'expired': 'expired', 'lost_park': 'Lost park'}
  with pytest.raises(ValueError, match=errors[fault]):
    c.p.collect([(first, False), (second, True)], (4, 2, 12, 2), check, bytearray(c.BATCH), indices=maps)


def camera_state():
  sm = SM()
  sm['deviceState'].thermalStatus = 'green'
  sm['deviceState'].cpuUsagePercent, sm['deviceState'].memoryUsagePercent = [], 40
  sm['managerState'].processes = [NS(name=name, running=True, shouldBeRunning=True, pid=i+1)
                                  for i, name in enumerate(('camerad', 'modeld', 'calibrationd'))]
  for name in (*c.p.OBSERVED, 'onroadEvents'):
    sm.seen[name] = sm.updated[name] = sm.valid[name] = True
    sm.recv_time[name], sm.logMonoTime[name] = 2., 2_000_000_000
    sm[name] = NS(frameId=401)
  for name in ('roadCameraState', 'wideRoadCameraState'):
    sm[name].timestampSof, sm[name].timestampEof = 1_950_000_000, 1_980_000_000
  sm['modelV2'].timestampEof = 1_980_000_000
  sm['onroadEvents'] = []
  sm.valid['onroadEvents'] = False
  return sm


def test_initial_wait_and_terminal_silence_do_not_become_arrival_latency():
  sm, stats = camera_state(), {}
  window = c.StreamWindow(stats, 2.)
  k = 'wideRoadCameraState'
  for name in c.STREAMS:
    sm.updated[name] = False
  window.sample(sm, 2.2469, 'camera_health')
  row = stats[k]
  assert row['first_wait_ms'] is row['max_age_ms'] is row['silence_ms'] is None
  for i in range(3):
    sm.updated[k] = True
    sm.valid[k] = i > 0
    sm.logMonoTime[k] = 2_248_000_000+i*50_000_000
    sm[k].timestampSof = sm.logMonoTime[k]-31_000_000
    sm[k].timestampEof = sm.logMonoTime[k]-20_000_000
    sm[k].frameId += 1
    window.sample(sm, 2.25+i*.05, 'camera_health')
  assert row['first_wait_ms'] == 250 and row['first_valid_ms'] == 300
  assert row['max_interval_ms'] == row['max_adjacent_sof_ms'] == 50
  assert row['max_arrival_age_ms'] == row['max_age_ms'] == 2
  assert row['max_eof_to_publish_ms'] == 20
  sm.updated[k] = False
  window.sample(sm, 2.5989, 'camera_health')
  assert row['silence_ms'] == 248.9 and row['max_age_ms'] == 250.9
  assert row['max_interval_ms'] == 50 and stats['modelV2']['first_wait_ms'] is None


def test_window_skips_queued_packets_and_identifies_non_adjacent_ids():
  sm, stats = camera_state(), {}
  window = c.StreamWindow(stats, 2.5)
  k = 'roadCameraState'
  window.sample(sm, 2.51, 'stable_park')
  row = stats[k]
  assert row['queued_before_start'] and row['updates'] == 0 and row['first_valid_ms'] is None
  for i in (0, 11):
    sm.logMonoTime[k] = 2_525_000_000+i*50_000_000
    sm[k].frameId += i
    sm[k].timestampSof = sm.logMonoTime[k]-21_000_000
    sm[k].timestampEof = sm.logMonoTime[k]-10_000_000
    window.sample(sm, 2.53+i*.05, 'stable_park')
  assert row['max_id_step'] == 11 and row['max_interval_ms'] == 550
  assert row['first_valid_ms'] == 30 and row['max_age_ms'] == 5 and 'max_adjacent_sof_ms' not in row


def test_6886394d_both_publishers_stale_while_waiting_for_ready(monkeypatch):
  sm, report = camera_state(), {'phase': 'cpu_preflight', 'jetson_ready': False}
  watch = c.RoadWatch(sm, report)
  watch.strict = True
  now = 2.
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  for k, age in zip(c.STREAMS, (218_398_000, 219_961_000, 194_682_000), strict=True):
    sm.logMonoTime[k] = 2_189_109_000-age
    sm.recv_time[k] = 1.999683
    sm[k].frameId = 3077
    # Only ages and IDs were in the log. Use synthetic SOF/EOF here.
    sm[k].timestampSof = sm.logMonoTime[k]-20_000_000
    sm[k].timestampEof = sm.logMonoTime[k]-9_000_000
  watch.update(0)
  sm.updated = dict.fromkeys(sm.updated, False)
  steps = iter((30, 60, 90, 120, 148.206, 189.109))
  def poll(*args):
    nonlocal now
    now = 2+next(steps)/1000
    return [], [], []
  monkeypatch.setattr(c, 'select', NS(select=poll))
  with pytest.raises(ValueError, match='wideRoadCameraState'), c.timed_step(report, 'jetson_ready'):
    c.read_exact(-1, 6, lambda: watch.update(0), 27.)
    report['jetson_ready'] = True
  assert not report['jetson_ready'] and report['stopped_at'] == 'jetson_ready'
  assert watch.stats['max_poll_gap_ms']['cpu_preflight'] == 40.903
  issues = watch.stats['stale_streams']
  assert {k:v['publish_age_ms'] for k, v in issues.items()} == {'roadCameraState': 218.398, 'wideRoadCameraState': 219.961}
  for row in issues.values():
    assert row['last_id'] == 3077 and row['eof_to_publish_ms'] == 9
    assert row['reason'] == 'publish_stale' and row['recv_age_ms'] == 189.426


def test_0f842874_only_wide_expires_after_capture(monkeypatch):
  sm, report = camera_state(), {'phase': 'cpu_preflight'}
  watch = c.RoadWatch(sm, report)
  watch.strict = True
  now = 2.
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  for name, age in zip(c.STREAMS, (139_259_000, 211_340_000, 112_447_000), strict=True):
    sm[name].frameId = 3494 if 'wide' in name else 3495
    sm.logMonoTime[name] = 2_100_000_000-age
    sm[name].timestampEof = sm.logMonoTime[name]-54_030_000
    sm[name].timestampSof = sm[name].timestampEof-10_000_000
  sm.recv_time['wideRoadCameraState'] = 1.900179
  watch.update(0)
  sm.updated = dict.fromkeys(sm.updated, False)
  now = 2.1
  with pytest.raises(ValueError, match='wideRoadCameraState'):
    watch.update(0)
  assert set(watch.stats['stale_streams']) == {'wideRoadCameraState'}
  bad = watch.stats['stale_streams']['wideRoadCameraState']
  assert (bad['publish_age_ms'], bad['recv_age_ms'], bad['eof_to_publish_ms']) == (211.34, 199.821, 54.03)


@pytest.mark.parametrize('allowed', [{0, 3, 6, 7}, {2, 4}, {6, 7}])
def test_only_monitor_narrows_and_restores_through_veto(monkeypatch, allowed):
  changes = []
  monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: changes[-1][1] if changes else allowed)
  monkeypatch.setattr(os, 'sched_setaffinity', lambda pid, mask: changes.append((pid, mask)))
  record = {}
  with pytest.raises(ValueError, match='veto' if allowed-{6, 7} else 'No CPU'):
    with c.monitor_cores(record):
      assert set(record['tool_cores']['active']) == allowed-{6, 7}
      raise ValueError('veto')
  assert changes == ([(0, {0, 3}), (0, allowed)] if 0 in allowed else [])


def test_preflight_counters_on_veto_do_not_mix_restarted_processes(monkeypatch):
  rows = iter([(1, 0, 0), (2, 5, 0), (3, 3, 4), (1, 5_000_000, 1_000_000), (2, 7_000_005, 11_000_000), (4, 30, 40)])
  monkeypatch.setattr(c, 'task_sample', lambda path: next(rows))
  report = {}
  with pytest.raises(ValueError, match='guard'), c.preflight_cpu(report, NS(pids={'camerad': 5, 'modeld': 6})):
    raise ValueError('guard')
  data = report['preflight_cpu']
  assert data['monitor'] == dict(running_ms=5, runqueue_ms=1)
  assert data['camerad'] == dict(running_ms=7, runqueue_ms=11)
  assert data['modeld'] is None


def test_schedstat_read_only_and_optional(tmp_path):
  assert c.task_sample(tmp_path) is None
  (tmp_path/'stat').write_text('45 (unit)worker) S '+'0 '*18+'909 0 0')
  (tmp_path/'schedstat').write_text('700 890 11')
  assert c.task_sample(tmp_path) == (909, 700, 890)
  (tmp_path/'schedstat').write_text('bad input')
  assert c.task_sample(tmp_path) is None


def test_old_both_camera_messages_veto_with_short_monitor_gaps(monkeypatch):
  sm, report = camera_state(), {'phase': 'cpu_preflight'}
  watch = c.RoadWatch(sm, report)
  watch.strict = True
  now = 2.
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  for k, age in zip(c.STREAMS, (214_116_000, 221_981_000, 190_304_000), strict=True):
    sm.logMonoTime[k] = 2_180_000_000-age
    sm[k].frameId = 1531
  watch.update(0)
  sm.updated = dict.fromkeys(sm.updated, False)
  for i in range(1, 6):
    now = 2+i*.03
    watch.update(0)
  now = 2.18
  with pytest.raises(ValueError, match='wideRoadCameraState'):
    watch.update(0)
  stats = watch.stats
  assert stats['max_poll_gap_ms']['cpu_preflight'] == 30
  assert {k:v['publish_age_ms'] for k, v in stats['stale_streams'].items()} == {
    'roadCameraState': 214.116, 'wideRoadCameraState': 221.981}
  assert stats['publishers']['modelV2']['age_ms'] == 190.304


@pytest.mark.parametrize('fault', ['none', 'frozen_model', 'same_eof', 'late', 'park', 'old_publication'])
def test_advance_after_capture_requires_all_streams_without_renewing_deadline(monkeypatch, fault):
  sm, report = camera_state(), {}
  sm['modelV2'].timestampEof = 1_980_000_000
  now = 2_000_000_000
  monkeypatch.setattr(c.time, 'monotonic_ns', lambda: now)
  def check(wait):
    nonlocal now
    assert wait == 10
    now += 200_000_000 if fault == 'late' else 10_000_000
    if fault == 'park':
      raise ValueError('park lost')
    for k in c.STREAMS:
      if k == 'modelV2' and fault == 'frozen_model':
        continue
      if k == 'wideRoadCameraState' and now < 2_040_000_000:
        continue
      sm[k].frameId += 1
      if fault != 'same_eof':
        sm[k].timestampEof += 10_000_000
      if fault != 'old_publication':
        sm.logMonoTime[k] = now
  if fault == 'none':
    c.require_advance(sm, check, report)
    assert report['post_capture']['wideRoadCameraState']['observed_ms'] == 40
    assert set(report['post_capture']) == set(c.STREAMS)
  else:
    with pytest.raises(ValueError, match='park lost' if fault == 'park' else 'post-capture'):
      c.require_advance(sm, check, report)
    assert now <= 2_200_000_000


@pytest.mark.parametrize('key', c.STREAMS)
@pytest.mark.parametrize('fault', ['boundary', 'receive', 'publish', 'duplicate', 'old_eof', 'old_pub'])
def test_fresh_replacement_cannot_hide_stream_interruption(monkeypatch, key, fault):
  sm = camera_state()
  report = {'phase': 'cpu_preflight'}
  watch = c.RoadWatch(sm, report)
  watch.strict = True
  now = 2.
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  if fault == 'publish':
    sm.logMonoTime[key] -= 1
  watch.update(0)
  # Other streams keep advancing. The affected one returns on the poll
  # which would have detected the stale packet, possibly with a skipped ID.
  for delta in (50_000_000, 100_000_000, 150_000_000, 200_000_001):
    now = 2 + delta/1e9
    for name in sm.seen:
      if name == key and delta < 200_000_000:
        sm.updated[name] = False
        continue
      sm.updated[name] = True
      sm.logMonoTime[name] = 2_000_000_000 + delta
      sm.recv_time[name] = now
      if name in c.STREAMS:
        sm[name].frameId += 4 if name == key else 1
        sm[name].timestampSof = sm.logMonoTime[name]-50_000_000
        sm[name].timestampEof = sm.logMonoTime[name]-20_000_000
    if delta < 200_000_000:
      watch.update(0)
  if fault != 'receive':
    sm.recv_time[key] = 2.2
  sm.logMonoTime[key] = 2_200_000_000
  if fault == 'duplicate':
    sm[key].frameId -= 4
  if fault == 'old_eof':
    sm[key].timestampSof, sm[key].timestampEof = 1_960_000_000, 1_980_000_000
  if fault == 'old_pub':
    sm.logMonoTime[key] = 2_000_000_000
  if fault == 'boundary':
    watch.update(0)
    assert 'first_discontinuity' not in watch.stats
  else:
    with pytest.raises(ValueError, match=key):
      watch.update(0)
    row = watch.stats['first_discontinuity']
    assert row['stage'] == 'cpu_preflight' and list(row['streams']) == [key]
    if fault in ('receive', 'publish'):
      assert row['streams'][key][fault+'_gap_ns'] == 200_000_001


def test_park_proof_break_not_counted_as_stream_gap(monkeypatch):
  sm, report = camera_state(), {'phase': 'local_prepare'}
  watch = c.RoadWatch(sm, report)
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  for ms in (0, 50, 560, 610):
    if ms == 560:
      report.update(phase='parked_capture', capture_trace={'stage': 'startup'})
    now = 2 + ms/1000
    for key in sm.seen:
      sm.recv_time[key], sm.logMonoTime[key] = now, round(now*1e9)
    for key in c.STREAMS:
      sm[key].frameId += 10 if ms == 560 else 1
      sm[key].timestampSof, sm[key].timestampEof = sm.logMonoTime[key]-20_000_000, sm.logMonoTime[key]-10_000_000
    watch.update(0)
  assert watch.stats['max_poll_gap_ms']['startup'] == 510.
  for window in ('prepare', 'setup'):
    assert all(watch.stats['windows'][window][k]['max_interval_ms'] == 50 for k in c.STREAMS)


def test_failed_visionipc_call_keeps_its_duration(monkeypatch):
  ticks = [0, 0]
  def recv(ms):
    ticks[:] = [81_000_000, 1_000_000]
    raise OSError('camera read failed')
  monkeypatch.setattr(c.time, 'perf_counter_ns', lambda: ticks[0])
  monkeypatch.setattr(c.time, 'thread_time_ns', lambda: ticks[1])
  waits = {}
  with pytest.raises(OSError, match='camera read failed'):
    c.p.pair([(NS(recv=recv), False)]*2, lambda: None, poll_model=True, waits=waits, index=7)
  assert waits['road'] == dict(index=7, wall_ms=81., recv_ms=81., thread_cpu_ms=1., calls=1)


@pytest.mark.parametrize('fault', ['target', 'route', 'camera', 'startup_target', 'ready', 'write0', 'write1',
                                    'boot_change', 'clock_reversal', 'launch_timeout'])
def test_no_further_transfer_or_buffer_retention_on_veto(monkeypatch, fault):
  from contextlib import nullcontext
  report, calls = {}, []
  batch = bytearray(b'x')*c.BATCH
  sm = camera_state()
  sm.admit = lambda params: None
  sm['modelV2'].timestampEof = 1_980_000_000
  def capture(*args, **kwargs):
    calls.append('capture')
    kwargs['digest'].update(batch)
    args[3]['matched_camera_frames'] = c.COUNT
    return dict(wide=True, frames=c.COUNT, hud_connected_before=True, hud_connected_after=True), batch, None, None
  def progress(sm, check, report):
    calls.append('progress')
    if fault == 'camera':
      raise ValueError('stale')
  def route(name):
    calls.append('route')
    if fault == 'route':
      raise ValueError('changed route')
  def selector():
    return (fault == 'target' and 'capture' in calls) or (fault == 'startup_target' and 'config' in calls) or fault in calls[-1:]
  during_launch = ('boot_change', 'clock_reversal', 'launch_timeout')
  launched = False
  def child(args):
    nonlocal launched
    assert fault in ('ready', 'write0', 'write1', *during_launch)
    launched = True
    stream = NS(fileno=lambda: -1)
    return nullcontext(NS(stdin=stream, stdout=stream))
  def reply(fd, length, check, deadline):
    calls.append('ready')
    check()
    return b'ready\n'
  def upload(fd, data, check, *, stats):
    assert stats == {}
    for n in ('write0', 'write1'):
      calls.append(n)
      check()
      calls.append('sent')
    pytest.fail('Upload should have stopped')
  monkeypatch.setattr(c.p, 'ncm_baseline', lambda: {'usb0_ifindex': 5})
  monkeypatch.setattr(c.p, 'shutdown_link', lambda *args: None)
  monkeypatch.setattr(c.p, 'sha256_file', lambda path: (c.MODEL, 0))
  monkeypatch.setattr(c.p, 'parked', lambda *args: None)
  def peer(link):
    # Repeated reads of one healthy snapshot are expected. Only the first
    # post-launch observation differs, before the next ready or upload poll.
    if launched and 'glitch' not in calls and fault in during_launch:
      calls.append('glitch')
      return dict(jetson_boot_id='other-private' if fault == 'boot_change' else 'first-private',
                  jetson_state_mono=49.9 if fault == 'clock_reversal' else 50.)
    return dict(jetson_boot_id='first-private', jetson_state_mono=50.)
  monkeypatch.setattr(c, 'display_peer', peer)
  if fault == 'launch_timeout':
    monkeypatch.setattr(c, 'time', NS(monotonic=lambda: 85. if launched else 60.,
                                      monotonic_ns=time.monotonic_ns, thread_time_ns=time.thread_time_ns))
  monkeypatch.setattr(c.p, 'memory_floor', lambda n: None)
  monkeypatch.setattr(c, 'management_selector', selector)
  monkeypatch.setattr(c.probe, 'ssh_command', lambda _: calls.append('config') or ['ssh'])
  monkeypatch.setattr(c.p, 'capture', capture)
  monkeypatch.setattr(c, 'require_advance', progress)
  monkeypatch.setattr(c.probe, 'require_usb_route', route)
  monkeypatch.setattr(c.probe, 'child', child)
  monkeypatch.setattr(c, 'read_exact', reply)
  monkeypatch.setattr(c.p, 'upload', upload)
  reasons = dict(boot_change='Jetson boot changed', clock_reversal='Jetson display clock regressed',
                 launch_timeout='Jetson startup expired')
  with pytest.raises(ValueError, match=reasons.get(fault, 'Management target changed|changed route|stale')):
    c.run(report, None, sm)
  assert report['ssh_started'] == launched == (fault in ('ready', 'write0', 'write1', *during_launch)) and not report['upload_complete']
  assert 'private' not in json.dumps(report)
  if fault in during_launch:
    assert launched and calls[-1] == 'glitch' and not report['jetson_ready'] and 'sent' not in calls
    assert report['stopped_at'] == 'ssh_launch' and not any(batch)
  elif fault == 'startup_target':
    assert calls == ['config']
  elif report['ssh_started']:
    assert calls[-1] == fault and calls.count('sent') == int(fault == 'write1')
    assert batch.count(0) == len(batch)
  else:
    assert calls == ['config', 'capture', 'progress'] + (['route'] if fault == 'route' else [])
    assert batch.count(0) == len(batch)


@pytest.mark.parametrize('fresh', [False, True])
def test_2647ms_blind_preflight_rejects_even_fresh_latest_packets(monkeypatch, fresh):
  sm = camera_state()
  report = {'phase': 'cpu_preflight'}
  watch = c.RoadWatch(sm, report)
  watch.strict = True
  now = 2.
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  watch.update(0)
  now += 2.647684
  for k in sm.seen:
    sm.logMonoTime[k] = round(now*1e9)
    sm.recv_time[k] = now
  for k in ('roadCameraState', 'wideRoadCameraState'):
    sm[k].frameId += 35
    sm[k].timestampSof += 2_647_684_000 if fresh else 1_746_325_000
    sm[k].timestampEof = sm[k].timestampSof + 11_000_000
  with pytest.raises(ValueError, match='Park observation gap'):
    watch.update(0)
  stats = watch.stats
  assert stats['max_poll_gap_ms']['cpu_preflight'] == 2647.684
  if not fresh:
    assert stats['invalid_camera_updates'] == ['roadCameraState', 'wideRoadCameraState']
    assert all(s['max_sof_gap_ms'] == 1746.325 for s in stats['timing'].values())
  else:
    assert 'invalid_camera_updates' not in stats


@pytest.mark.parametrize('fault', ['ok', 'park', 'gas', 'controls', 'panda', 'ignition', 'frozen', 'warn', 'missing', 'wide',
                                   'late_model', 'pid', 'hot', 'invalid_calibration', 'offroad', 'external'])
def test_continuous_park_and_camera_veto(fault, monkeypatch):
  sm = camera_state()
  watch = c.RoadWatch(sm, {})
  watch.strict = True
  watch.validate(2.)
  if fault == 'park':
    sm['carState'].gearShifter = 'drive'
  elif fault == 'gas':
    sm['carState'].gasPressed = True
  elif fault == 'controls':
    sm['carControl'].latActive = True
  elif fault == 'panda':
    sm['pandaStates'][0].controlsAllowed = True
  elif fault == 'ignition':
    sm['pandaStates'][0].ignitionLine = False
  elif fault == 'frozen':
    watch.previous['wideRoadCameraState'] = sm['wideRoadCameraState'].timestampSof
  elif fault == 'warn':
    sm['onroadEvents'] = [NS(name='cameraMalfunction')]
  elif fault == 'missing':
    sm.seen['onroadEvents'] = False
  elif fault == 'wide':
    sm.valid['wideRoadCameraState'] = False
  elif fault == 'late_model':
    sm.logMonoTime['modelV2'] -= 210_000_000
  elif fault == 'pid':
    sm['managerState'].processes[0].pid += 1
  elif fault == 'hot':
    sm['deviceState'].thermalStatus = 'red'
  elif fault == 'invalid_calibration':
    sm.valid['liveCalibration'] = False
  params = NS(get_bool=lambda k: {'IsOnroad': True, 'IsOffroad': fault == 'offroad', 'NexoJetsonUsb': fault == 'external'}[k])
  monkeypatch.setattr(c.p, 'no_external', lambda: None)
  monkeypatch.setattr(c.time, 'monotonic', lambda: 2.01)
  if fault == 'ok':
    c.p.parked(params, watch)
    assert watch.stats['timing']['wideRoadCameraState']['max_sof_to_eof_ms'] == 30.
  else:
    with pytest.raises(ValueError):
      c.p.parked(params, watch)


def test_stopped_cameras_block_before_upload(monkeypatch):
  sm = camera_state()
  for name in ('roadCameraState', 'wideRoadCameraState', 'modelV2'):
    sm.seen[name] = sm.updated[name] = False
  sm['onroadEvents'] = [NS(name='cameraMalfunction')]
  monkeypatch.setattr(c.p, 'vehicle', lambda params: None)
  monkeypatch.setattr(c.p.park, 'live_park_proof', lambda: (True, None))
  ticks = iter(range(15))
  monkeypatch.setattr(c.time, 'monotonic', lambda: next(ticks)*.5)
  watch = c.RoadWatch(sm, {})
  with pytest.raises(ValueError, match='roadCameraState did not advance'):
    watch.admit(None)
  assert watch.stats['alerts'] == ['cameraMalfunction']
  assert watch.stats['publishers']['wideRoadCameraState']['updates'] == 0


@pytest.mark.parametrize('blind', [False, True])
def test_sof_gap_vs_blind_poll_and_setup_veto(monkeypatch, blind):
  sm = camera_state()
  watch = c.RoadWatch(sm, {'phase': 'parked_capture', 'capture_trace': {'stage': 'after_setup'}})
  frame = sm['roadCameraState']
  frame.requestId, frame.processingTime = 200, .017
  now = 2.
  monkeypatch.setattr(c.time, 'monotonic', lambda: now)
  watch.update(0)
  if not blind:
    sm.updated['roadCameraState'] = False
    for i in range(1, 25):
      now = 2+i*.05
      watch.update(0)
  now = 3.25233
  sm.updated['roadCameraState'] = True
  sm.logMonoTime['roadCameraState'] += 1_252_330_000
  frame.timestampSof += 1_252_330_000
  frame.timestampEof += 1_252_330_000
  frame.requestId += 25
  frame.frameId += 25
  sm['onroadEvents'] = [NS(name='cameraMalfunction')]
  with pytest.raises(ValueError, match='cameraMalfunction'):
    watch.update(0)
  timing = watch.stats['timing']['roadCameraState']
  assert timing['largest_interval'] == dict(stage='after_setup', from_id=401, to_id=426, requests=[200, 225],
                                            max_poll_gap_ms=1252.33 if blind else 52.33, publish_gap_ms=1252.33)
  assert timing['max_sof_gap_ms'] == 1252.33 and timing['max_processing_ms'] == 17.
  assert watch.stats['first_alert']['stage'] == 'after_setup'


@pytest.mark.parametrize('fault', ['signed_zero', 'drift', 'nan', 'wrong_provider', 'wrong_model', 'truncated',
                                   'missing_path', 'missing_step', 'no_overlap', 'no_cpu', 'missing_time', 'nan_time',
                                   'wall_overrun', 'late', 'late237', 'wrong_next', 'over_budget', 'ok', 'one_cpu',
                                   'missing_policy', 'changed_cpus', 'unexpected_spin', 'unverified_policy',
                                   'missing_threads', 'extra_worker', 'boolean_threads', 'many_cpus',
                                   'queue_short', 'queue_bool', 'queue_negative', 'late_queue', 'late_missing', 'late_cpu'])
def test_full_cpu_receipt(fault):
  original = np.zeros((c.COUNT, c.OUTPUTS), '<f2')
  original[:, 0] = np.arange(c.COUNT)
  observed = original.copy()
  if fault in ('signed_zero', 'drift', 'nan'):
    observed[-1, -1] = {'signed_zero': -0., 'drift': 1e-5, 'nan': np.nan}[fault]
  data = original.tobytes()+observed.tobytes()
  cases = ('late', 'closed', 'stale', 'short', 'nan', 'auth', 'late237')
  wait = {k: 50 if k.startswith('late') and k != fault else 1 for k in cases}
  cpu = dict.fromkeys(cases, 65)
  if fault == 'over_budget':
    cpu['closed'] = 236
  cpus = 1 if fault in ('one_cpu', 'unexpected_spin', 'extra_worker', 'boolean_threads') else 6 if fault == 'many_cpus' else 2
  recovery = dict(input_path=None if fault == 'missing_path' else 'verified_native_uint8_bound',
                  fresh_steps=20 if fault == 'missing_step' else 21, available_cpus=0 if fault == 'no_cpu' else cpus,
                  binding_cpus=cpus, binding_threads=min(cpus, 2), binding_spin_disabled=cpus == 1 and fault != 'unexpected_spin',
                  scope='jetson_cpu_socketpair', vehicle_fallback_verified=False, deadline_ms=50, cooldown_ms=5000,
                  delayed_ms=700, attempt_ms=dict(late=700, late237=237), prepared_cpu=True, rejoin_frame=3,
                  rejoin_sha256=hashlib.sha256(original[3]).hexdigest(),
                  same_frame_sha256=hashlib.sha256(original[1].tobytes()*7).hexdigest(),
                  next_frame_sha256=hashlib.sha256(original[2].tobytes()*7).hexdigest(),
                  quarantine_ms=wait, recompute_ms=cpu, elapsed_ms={k: wait[k]+cpu[k] for k in cases},
                  inference_ms={k: dict(wall_ms=64, process_cpu_ms=107) for k in cases})
  recovery['inference_ms']['late'].update(main_queue_ns=3_000_000, main_cpu_ms=57.)
  recovery['inference_ms']['late237'].update(main_queue_ns=None, main_cpu_ms=55.)
  if fault == 'late_queue':
    recovery['inference_ms']['late']['main_queue_ns'] = False
  if fault == 'late_missing':
    del recovery['inference_ms']['late237']['main_queue_ns']
  if fault == 'late_cpu':
    recovery['inference_ms']['late']['main_cpu_ms'] = -1
  if fault == 'missing_time':
    del recovery['inference_ms']['auth']
  if fault == 'missing_policy':
    del recovery['binding_spin_disabled']
  if fault == 'missing_threads':
    del recovery['binding_threads']
  if fault == 'extra_worker':
    recovery['binding_threads'] = 2
  if fault == 'boolean_threads':
    recovery['binding_threads'] = True
  if fault == 'changed_cpus':
    recovery['available_cpus'] = 1
  if fault == 'unverified_policy':
    recovery['binding_spin_disabled'] = 0
  if fault == 'nan_time':
    recovery['inference_ms']['short']['process_cpu_ms'] = float('nan')
  if fault == 'wall_overrun':
    recovery['inference_ms']['closed']['wall_ms'] = 66
  if fault == 'wrong_next':
    recovery['next_frame_sha256'] = recovery['same_frame_sha256']
  info = dict(input_sha256='ab'*32, model=c.MODEL if fault != 'wrong_model' else '', recovery=recovery,
              cpu_binding=dict(cpus=cpus, threads=min(2, cpus), same_session=cpus >= 2, checked_inputs=24,
                               first_changed_input_index={}), bound_ns=[60_000_000]*24,
              provider=['CPUExecutionProvider'] if fault != 'wrong_provider' else [], output_sha256=hashlib.sha256(data).hexdigest())
  info['bound_ns'][1] = 62_000_000
  info['main_queue_ns'] = [None, 4_000_000, 6_000_000]+[0]*21
  if fault == 'queue_short':
    info['main_queue_ns'].pop()
  if fault == 'queue_bool':
    info['main_queue_ns'][2] = True
  if fault == 'queue_negative':
    info['main_queue_ns'][-1] = -1
  report = dict(cpu_frames=24, parallel_model_frame=123 if fault != 'no_overlap' else None)
  if fault in ('ok', 'one_cpu', 'many_cpus'):
    c.verify(report, data, info, 'ab'*32)
    assert report['cpu_bit_exact'] and report['compared_values'] == 61824 and report['verified_recovery_cases'] == 7
    assert report['jetson_main_queue'] == dict(samples=23, slowest_pair=2, at_slowest_ms=4., max_ms=6.)
    assert report['local_model_overlap_observed']
  else:
    with pytest.raises(ValueError):
      c.verify(report, data[:-1] if fault == 'truncated' else data, info, 'ab'*32)
    assert not report.get('local_model_overlap_observed')
    if fault != 'no_overlap':
      assert not report.get('isolated_recovery_verified')
    if fault == 'over_budget':
      assert report['recovery']['before_237ms'] is False
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('fault', ['wrong_token', 'late_read', 'timely'])
def test_park_proof_checks_completion_after_read(monkeypatch, fault):
  clock = [0.]
  def answer(fd, n):
    clock[0] = .15 if fault == 'late_read' else .149999
    return (2 if fault == 'wrong_token' else 3).to_bytes(4, 'little')
  monkeypatch.setattr(c, 'time', NS(monotonic=lambda: clock[0]))
  monkeypatch.setattr(c, 'os', NS(write=lambda fd, data: len(data), read=answer))
  monkeypatch.setattr(c, 'select', NS(select=lambda *args: ([0], [], [])))
  if fault == 'timely':
    c.renew(3, 1)
  else:
    with pytest.raises(ValueError, match='token mismatch' if fault == 'wrong_token' else 'expired after read'):
      c.renew(3, 1)


@pytest.mark.parametrize('fault', ['stale', 'disconnect', 'timeout'])
def test_loss_of_park_proof_kills_real_child(fault):
  # Exercise the generated parent and real Linux child supervision, no vehicle data or USB.
  source = c.worker_source('ab'*32).rsplit('\ncpu_host(', 1)[0]+"""
from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
def cpu_child(*args):
  time.sleep(10)
try:
  supervised(None, None, supervisor, lambda: None)
except ValueError as exc:
  assert 'park' in str(exc).lower()
  try:
    os.waitpid(-1, os.WNOHANG)
  except ChildProcessError:
    sys.exit(0)
sys.exit(1)
"""
  with subprocess.Popen([sys.executable, '-B', '-c', source], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as peer:
    try:
      assert select.select([peer.stdout], [], [], 8)[0]
      assert peer.stdout.read(6) == b'P'+bytes(5)
      os.write(peer.stdin.fileno(), bytes(4))
      assert peer.stdout.read(6) == b'P\x01'+bytes(4)
      if fault == 'stale':
        os.write(peer.stdin.fileno(), bytes(4))
      elif fault == 'disconnect':
        peer.stdin.close()
      assert peer.wait(timeout=3) == 0
    finally:
      if peer.poll() is None:
        peer.kill()


def challenges(done):
  return b''.join(b'P'+i.to_bytes(4, 'little')+bytes([n]) for i, n in enumerate(done))


def hud_sample():
  return dict(samples=10, updates=4, faults=0, reason='', observed_s=1.45, measured_s=1.18, span_s=1.5,
              first_age_s=.07, last_age_s=.02, end_covered=True, writes=30, max_deficit_frames=.41, worst_interval_mean_ms=51)


@pytest.mark.parametrize('fault', ['missing', 'size', 'truncated', 'provider', 'no_grant', 'veto', 'next', 'ok'])
def test_bulk_requires_verified_cpu_checkpoint_and_fresh_grants(tmp_path, monkeypatch, fault):
  record = bytes(2*c.ROW_BYTES)+json.dumps(dict(panel_window=hud_sample(), provider=fault)).encode()
  wire = bytearray(b'K'+bytes(32)+challenges([0, 0, 1, 23, 24]))
  seq = 5
  if fault != 'missing':
    for offset in range(0, len(record), 4000):
      part = record[offset:offset+4000]
      size = len(record) if fault != 'size' else 2*c.ROW_BYTES+8193
      wire += b'C'+size.to_bytes(4, 'little')+len(part).to_bytes(2, 'little')+part
      if fault == 'truncated' or fault == 'no_grant' and offset+len(part) == len(record):
        break
      wire += b'P'+seq.to_bytes(4, 'little')+bytes([24])
      seq += 1
  for stage in range(26 if fault == 'next' else 25, 50):
    wire += b'P'+seq.to_bytes(4, 'little')+bytes([stage])
    seq += 1
  wire += b'R'+json.dumps(hud_sample()).encode()
  source = tmp_path/'source'
  source.write_bytes(wire)
  calls, report = [], {}
  class Trial:
    row, next, digest = {}, 0, 'ab'*32
    def advance(self, index, check, deadline):
      assert calls[0] == 'verified' and index == self.next
      self.next += 1
      calls.append(index)
    def confirm_mapping(self):
      calls.append('mapped')
  def verify(checkpoint, result, info, digest):
    assert len(result) == 2*c.ROW_BYTES and digest == Trial.digest
    if info['provider'] == 'provider':
      raise ValueError('untrusted provider')
    calls.append('verified')
  def check():
    if calls and fault == 'veto':
      raise ValueError('lost park')
  monkeypatch.setattr(c, 'verify', verify)
  class Local:
    def __getitem__(self, key):
      return NS(frameId=7, timestampEof=123)
  with source.open('rb', buffering=0) as data, (tmp_path/'ack').open('wb') as sink:
    peer = NS(stdout=data, stdin=sink, wait=lambda timeout: 0)
    if fault != 'ok':
      with pytest.raises(ValueError):
        c.receive(peer, check, Local(), report, Trial())
      assert not any(type(call) is int for call in calls)
    else:
      _, info = c.receive(peer, check, Local(), report, Trial())
      assert info['bulk_window'] == hud_sample()
      assert calls == ['verified', *range(25), 'mapped']


@pytest.mark.parametrize('change', [{}, {'end_covered': False}, {'writes': 28}, {'writes': 29}, {'writes': 34},
                                    {'max_deficit_frames': 1.01}, {'span_s': 1.1}, {'last_age_s': None},
                                    {'faults': 1, 'reason': 'hud_not_vehicle'}, {'measured_s': .85},
                                    {'first_age_s': .5, 'last_age_s': .45}, {'worst_interval_mean_ms': 49.}])
def test_no_credit_for_uncovered_or_interrupted_vehicle_writes(change):
  row = hud_sample() | change
  assert c.hud_writes(row)['writes_20fps'] is (not change)


@pytest.mark.parametrize('probe', ['none', 'untrusted', 'mapped', 'other'])
def test_parked_mapping_is_opt_in_and_never_proves_data(probe, monkeypatch):
  checked = []
  def gadget():
    checked.append(True)
    return None if probe == 'none' else (1, 2) if probe == 'other' else c.FE_IDS
  def proof(i):
    assert i == 3
    if probe == 'untrusted':
      raise PermissionError
    return {'mapped': True}
  monkeypatch.setattr(c.v, 'bulk_gadget', gadget)
  monkeypatch.setattr(c.v, 'agnos_owner_proof', proof)
  report = {}
  assert c.parked_mapping(report) is None and not checked
  report['request_bulk'] = True
  assert bool(c.parked_mapping(report)) == (probe == 'mapped')
  assert not report['bulk']['simultaneous_sample']


@pytest.mark.parametrize('fault', ['ok', 'wrong', 'changed', 'veto', 'skipped', 'late', 'short', 'drift', 'short_window'])
def test_fixed_slots_with_same_camera_batch_and_no_grant_replay(monkeypatch, fault):
  from contextlib import ExitStack, nullcontext
  tick = [0]
  sent = []
  batch = bytearray(c.BATCH)
  for i in range(c.COUNT):
    batch[i*c.PIXELS] = i
  def exchange(index, data, until):
    sent.append(index)
    if index == 0:
      return bytes(32) if fault == 'wrong' else hashlib.sha256(data).digest()
    assert data[0] == index-1 and len(data) == c.PIXELS
    assert until == index*50_000_000
    tick[0] = until+1 if fault == 'late' else until-10_000_000
    return bytes(1 if fault == 'short' else 2*c.OUTPUTS)
  exchange.stage = 'verify'
  def check():
    if fault == 'veto' and sent:
      raise ValueError('lost park')
  def sleep(t):
    tick[0] += max(1, round(t*1e9))
  monkeypatch.setattr(c, 'time', NS(perf_counter_ns=lambda: tick[0], sleep=sleep, monotonic=lambda: tick[0]*1e-9))
  monkeypatch.setattr(c.v, 'bulk_io', lambda ids, key: nullcontext(exchange))
  monkeypatch.setattr(c.v, 'bulk_gadget', lambda: c.FE_IDS)
  monkeypatch.setattr(c.v, 'agnos_owner_proof', lambda i: 2 if fault == 'changed' and sent else 1)
  report = {'bulk': {'simultaneous_sample': False}}
  with ExitStack() as stack:
    trial = c.BulkTrial(report, 1, batch, stack, 'ab'*32)
    trial.key = bytes(32)
    expect = nullcontext() if fault in ('ok', 'short_window') else pytest.raises(ValueError)
    with expect:
      for i in range(c.COUNT+1):
        if fault == 'skipped' and i == 2:
          continue
        trial.advance(i, check, 65.)
        trial.advance(i, check, 65.)
      result = bytearray(2*c.ROW_BYTES)
      result[0] = int(fault == 'drift')
      window = hud_sample()
      if fault == 'short_window':
        window['measured_s'] = 1.1
      c.verify_windows(report, result, {'bulk_window': window}, trial)
    assert report['bulk']['simultaneous_sample'] is (fault == 'ok')
    assert sent == list(range(len(sent)))
    if fault in ('changed', 'veto', 'wrong'):
      assert sent == [0]


@pytest.mark.parametrize('fault', ['none', 'input', 'output', 'interface'])
def test_shipped_bulk_host_consumes_wire_images_not_cached_outputs(monkeypatch, fault):
  from contextlib import nullcontext
  ns = {}
  exec(c.worker_program(True), ns)
  assert ns['JETSON_AI_FD'] is False and 'def ai_usb_fd' not in c.worker_program(True)
  spec = NS(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  replay = ns['ParkedReplay']('ab'*32)
  replay.bulk_key = bytes(32)
  replay.frames = [bytes([i])*c.PIXELS for i in range(c.COUNT)]
  replay.expected = [np.full(c.OUTPUTS, i, np.float16) for i in range(c.COUNT)]
  class Bound:
    def reset(self):
      self.n = 0
    def __call__(self, image, controls):
      assert image[0, 0, 0, 0] == self.n and controls[12] == max(0, self.n-1)
      self.n += 1
      return np.full(c.OUTPUTS, self.n-1+int(fault == 'output'), np.float16)
  def read(link, key, kind, index, size, timeout):
    return bytes([254 if fault == 'input' else max(0, index-1)])*size
  writes = []
  ns.update(bulk_host=lambda ids: nullcontext(NS(interface=1 if fault == 'interface' else 3)), usb_receive=read,
            usb_send=lambda link, key, kind, index, data, timeout: writes.append((index, data)))
  monkeypatch.setattr(ns['HudWindow'], 'observe', lambda h: h.record(time.monotonic(), None, None))
  run = Bound()
  with open(os.devnull, 'wb') as pipe:
    if fault != 'none':
      with pytest.raises(ValueError):
        ns['bulk_replay'](replay, spec, run, pipe.fileno())
      assert len(writes) <= 1
    else:
      row = ns['bulk_replay'](replay, spec, run, pipe.fileno())
      assert row['faults'] == 7 and run.n == 24
      assert writes[0] == (0, hashlib.sha256(bytes(32)).digest())
      assert writes[1:] == [(i+1, value.tobytes()) for i, value in enumerate(replay.expected)]


@pytest.mark.parametrize('updated,rx,reason', [
  (100.007, 100.005, None), (100., 98.0100001, None), (99.99, 98.003, 'peer_expired'),
  (100., 98.01, 'peer_expired'), (100.011, 100., 'status_clock'), (100., 100.011, 'peer_clock'),
  (97.76, 97.75, 'status_expired'), (True, 100., 'status_clock'), (100., None, 'peer_clock'),
  (10**400, 100., 'status_clock'), (100., 1e308, 'peer_clock'),
])
def test_display_replaced_before_open_uses_completion_clock(monkeypatch, tmp_path, updated, rx, reason):
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator, state
  path = tmp_path/'display'
  path.write_text('{}')
  monkeypatch.setattr(indicator, 'DISPLAY_STATUS', path)
  clock = [100.]
  monkeypatch.setattr(c, 'time', NS(monotonic=lambda: clock[0]))
  opened, real_open = [], Path.open
  def replace_then_open(self, mode, **kwargs):
    if self == path and mode == 'rb':
      opened.append(True)
      clock[0] = 100.008
      state.atomic_json(path, dict(updated=updated, last_peer_rx_mono=rx, state='connected', hello_complete=True,
                                   inference_enabled=False, peer=dict(jetson_boot_id='private')))
      clock[0] = 100.01
    return real_open(self, mode, **kwargs)
  monkeypatch.setattr(Path, 'open', replace_then_open)
  link = {}
  if reason is None:
    assert c.display_peer(link) == {'jetson_boot_id': 'private'}
    assert link['display']['updated_during_read'] == int(updated > 100.)
  else:
    with pytest.raises(ValueError, match=reason):
      c.display_peer(link)
    assert link['display']['failure']['reason'] == reason
  assert opened == [True] and link['display']['max_read_ms'] == 10.
  assert 'private' not in json.dumps(link, allow_nan=False)


@pytest.mark.parametrize('reason', ['unreadable', 'invalid_record', 'oversize', 'not_connected',
                                    'hello_incomplete', 'not_display_only', 'peer_expired'])
def test_display_veto_after_upload_denies_pending_grant(monkeypatch, tmp_path, reason):
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator
  path = tmp_path/'display'
  monkeypatch.setattr(indicator, 'DISPLAY_STATUS', path)
  monkeypatch.setattr(c, 'time', NS(monotonic=lambda: 100., monotonic_ns=lambda: 100_000_000_000))
  row = dict(updated=99.99, last_peer_rx_mono=99.9, state='connected', hello_complete=True, inference_enabled=False)
  path.write_text(json.dumps(row))
  ack, output = tmp_path/'ack', tmp_path/'output'
  output.write_bytes(challenges([0, 0, 8, 23]))
  report, link = {}, {}
  with output.open('rb', buffering=0) as source, ack.open('wb', buffering=0) as sink:
    def check():
      if source.tell() == 24:
        if reason == 'unreadable':
          path.unlink()
        elif reason == 'invalid_record':
          path.write_text('{"secret":')
        elif reason == 'oversize':
          path.write_text(json.dumps(row).ljust(65537))
        else:
          row.update(state='private' if reason == 'not_connected' else 'connected',
                     hello_complete=reason != 'hello_incomplete', inference_enabled=reason == 'not_display_only',
                     last_peer_rx_mono=98. if reason == 'peer_expired' else 99.9)
          path.write_text(json.dumps(row))
      c.display_peer(link)
    with pytest.raises(ValueError, match='Fresh Display Only HELLO'):
      c.receive(NS(stdout=source, stdin=sink), check, camera_state(), report)
  assert len(ack.read_bytes()) == 3*4
  assert report == dict(cpu_progress=dict(grants_sent=3, last_reported_frames=23))
  failure = link['display']['failure']
  assert failure['reason'] == ('invalid_record' if reason == 'oversize' else reason)
  if reason == 'peer_expired':
    assert failure['status_age_ms'] == 10 and failure['peer_age_ms'] == 2000
  assert 'private' not in json.dumps(link) and 'secret' not in json.dumps(link)


@pytest.mark.parametrize('done', [[1], [0, 1], [0, 0, 2, 1]])
def test_cpu_progress_requires_monotone_fresh_frames(done):
  sm = camera_state()
  rd, wr = os.pipe()
  rx, tx = os.pipe()
  with os.fdopen(rd, 'rb') as output, os.fdopen(tx, 'wb') as input_stream:
    try:
      os.write(wr, challenges(done))
      os.close(wr)
      with pytest.raises(ValueError, match='Out of order'):
        c.receive(NS(stdout=output, stdin=input_stream), lambda: None, sm, {})
      input_stream.close()
      assert len(os.read(rx, 64)) == 4*(len(done)-1)
    finally:
      os.close(rx)


@pytest.mark.parametrize('fault', ['advance', 'frozen_id', 'stale_eof', 'missing_gate', 'post_grant'])
def test_model_overlap_requires_fresh_id_and_time(fault):
  sm = camera_state()
  rd, wr = os.pipe()
  rx, tx = os.pipe()
  done = [0, 0, 1, 23, 23, 24] if fault != 'missing_gate' else [0, 0, 1, 24]
  with os.fdopen(rd, 'rb') as output, os.fdopen(tx, 'wb') as input_stream:
    try:
      os.write(wr, challenges(done)+b'R')
      peer = NS(stdout=output, stdin=input_stream)
      def check():
        if fault == 'post_grant':
          if not select.select([rx], [], [], 0)[0] or int.from_bytes(os.read(rx, 4), 'little') != 3:
            return
        if fault != 'frozen_id':
          sm['modelV2'].frameId += 1
        sm['modelV2'].timestampEof = 1 if fault == 'stale_eof' else time.monotonic_ns()
        sm.logMonoTime['modelV2'] = time.monotonic_ns()
      report = {}
      os.close(wr)
      with pytest.raises(ValueError, match='Missing CPU progress' if fault == 'missing_gate' else 'Truncated'):
        c.receive(peer, check, sm, report)
      assert bool(report.get('parallel_model_frame')) == (fault == 'advance')
      assert 'local_model_overlap_observed' not in report
    finally:
      os.close(rx)


@pytest.mark.parametrize('fault', ['expired_ack', 'exit_budget', 'total_budget', 'lost_park', 'bad_status', 'duplicate', 'ok'])
def test_receipt_until_worker_exit(monkeypatch, tmp_path, fault):
  done = [0, 0, 1, 23, 24]
  ack = tmp_path/'ack'
  out = tmp_path/'output'
  row = b'{"x":{"wall_ms":5,"wall_ms":1}}' if fault == 'duplicate' else b'{}'
  out.write_bytes(challenges(done)+b'R'+bytes(2*c.ROW_BYTES)+row)
  clock, waits = [100.], []
  monkeypatch.setattr(c, 'time', NS(monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0]*1e9)))
  with out.open('rb', buffering=0) as source, ack.open('wb', buffering=0) as sink:
    def check():
      if fault == 'expired_ack' and source.tell() == 6:
        clock[0] = 165.
      if fault == 'total_budget' and sink.tell() == 4*len(done):
        clock[0] = max(164.99, clock[0])
      if fault == 'lost_park' and waits:
        raise ValueError('Park lost')
    def wait(timeout):
      waits.append(timeout)
      if fault == 'total_budget':
        assert 0 < timeout <= .011
        clock[0] = 165.
      elif fault == 'exit_budget':
        clock[0] = 102.
      elif len(waits) == 1:
        clock[0] += timeout
        raise subprocess.TimeoutExpired('fixture', timeout)
      return int(fault == 'bad_status')
    peer = NS(stdout=source, stdin=sink, wait=wait)
    if fault == 'ok':
      assert c.receive(peer, check, camera_state(), {})[1] == {}
      assert len(waits) == 2
    else:
      errors = dict(lost_park='Park lost', duplicate='Duplicate', bad_status='audit failed')
      with pytest.raises(ValueError, match=errors.get(fault, 'deadline')):
        c.receive(peer, check, camera_state(), {})
      if fault == 'expired_ack':
        assert sink.tell() == 0


@pytest.mark.parametrize('stage', ['grant', 'exit'])
def test_worker_deadline_covers_final_grant_and_exit(monkeypatch, stage):
  clock, actions = [100.], []
  pipes = iter([(21, 22), (31, 32)])
  chunks = iter([bytes(range(1, 24)), b'\x18'+bytes(2*c.ROW_BYTES+2), b''])
  def renew(seq, done):
    if stage == 'grant' and done == 23:
      clock[0] = 160.
  def reap(pid, flags):
    if stage == 'exit':
      clock[0] = 160.
    return pid, 0
  fake = NS(getpid=lambda: 98, pipe=lambda: next(pipes), fork=lambda: 99, close=lambda fd: None,
            read=lambda *a: next(chunks), write=lambda fd, data: actions.append(data) or len(data),
            kill=lambda *a: actions.append('kill'), waitpid=reap)
  monkeypatch.setattr(c, 'os', fake)
  monkeypatch.setattr(c, 'select', NS(select=lambda *a: ([21], [], [])))
  monkeypatch.setattr(c, 'time', NS(monotonic=lambda: clock[0]))
  monkeypatch.setattr(c, 'renew', renew)
  with pytest.raises(ValueError, match='worker deadline'):
    c.supervised(None, None, None, lambda: None)
  assert actions == (['kill'] if stage == 'grant' else [b'G'])
