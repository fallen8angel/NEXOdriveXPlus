"""NEXO FE parked observation, then isolated Offroad replay. No vehicle publishers or service changes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import inspect
from itertools import pairwise
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import select
import shlex
import struct
import sys
import time

import numpy as np

if __package__:
  from . import level5
else:
  import level5

from openpilot.selfdrive.carrot.server.services import hud_update_safety as park
from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
from openpilot.tools.nexo_usb import probe

require = level5.require
COUNT = 24
PIXELS = 2 * 6 * 128 * 256
OUTPUTS = 2576
BATCH = COUNT * (PIXELS + 4 * OUTPUTS)
SERVICES = (*park.SERVICES, 'carControl', 'modelV2', 'roadCameraState', 'deviceState', 'liveCalibration', 'managerState', 'pandaStates')
FRAME_SERVICES = ('modelV2', 'roadCameraState')
OBSERVED = ('cameraOdometry', 'drivingModelData', 'wideRoadCameraState')
MARKER = Path('/data/nexo_jetlink_enabled')
SHADOW_LOCK = Path('/dev/shm/nexo-fe-parked-shadow.lock')


@contextmanager
def shadow_lock():
  with open(SHADOW_LOCK, 'a', opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)) as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    yield


class ParkedReplay:
  """Sent as source only to the authenticated Jetson. No device writes or live model clients."""
  def __init__(self, digest):
    self.digest = digest
    self.recovery = None
    self.received_ns = None
    self.receive_to_end_ns = None

  def receive(self, codec=None):
    # Consume exactly one bounded batch before the supervisor reserves stdin for disconnect detection.
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    self.data = bytearray(BATCH)
    end = time.monotonic() + 20
    def read_into(dest):
      offset = 0
      while offset < len(dest):
        left = end - time.monotonic()
        require(left > 0 and select.select([0], [], [], left)[0], 'Camera transfer timeout')
        chunk = os.read(0, min(65536, len(dest)-offset))
        require(chunk, 'Truncated camera transfer')
        dest[offset:offset+len(chunk)] = chunk
        offset += len(chunk)
    if codec is None:
      os.write(1, b'ready\n')
      read_into(self.data)
    else:
      # Negotiated only for the parked CPU trial. All blocks share the
      # original transfer deadline. Never feed a partial sequence to ORT.
      require(BATCH == COUNT*PIXELS, 'Unexpected camera contract')
      os.write(1, b'block\n')
      size = bytearray(4)
      for index in range(COUNT):
        read_into(size)
        n = int.from_bytes(size, 'little')
        require(0 < n <= PIXELS, 'Invalid camera block size')
        target = memoryview(self.data)[index*PIXELS:(index+1)*PIXELS]
        if n == PIXELS:
          read_into(target)
          continue
        payload = bytearray(n)
        read_into(payload)
        raw = codec.decode(payload, PIXELS+2096)
        require(len(raw) == 8+PIXELS+2096 and raw[:8] == (index+1).to_bytes(8, 'little')
                and raw[-2096:] == bytes(2096), 'Camera block order or padding changed')
        target[:] = raw[8:8+PIXELS]
    self.received_ns = time.monotonic_ns()
    require(time.monotonic() < end and hashlib.sha256(self.data).hexdigest() == self.digest, 'Camera transfer mismatch')

  def reference(self, spec, run, reset, controls, *, inject=None):
    import numpy as np
    require(spec.warped_shape == (2, 6, 128, 256) and len(self.data) == BATCH, 'Invalid camera batch')
    self.frames = [memoryview(self.data)[i*PIXELS:(i+1)*PIXELS].toreadonly() for i in range(COUNT)]
    self.local = np.frombuffer(self.data, '<f4', COUNT*OUTPUTS, offset=COUNT*PIXELS).reshape(COUNT, OUTPUTS)
    require(np.isfinite(self.local).all(), 'Nonfinite local reference')
    # Keep the standard screen (including its indexed stress pulses) separate from parked inputs.
    self.expected = self.sequence(spec, run, None)
    self.conditioned = None
    if self.local.tobytes() != np.stack(self.expected).astype(np.float32).tobytes():
      # Diagnostic only. Keep the independent histories for every acceptance check.
      reset()
      self.conditioned = self.sequence(spec, run, None, local_feedback=True)
    if inject is not None:
      # Reuse this ORT session before it closes. Never load two Jetson engines.
      self.recovery = self.exercise(spec, run, reset, inject)
    reset()
    return self.frames, self.sequence(spec, run, controls)

  @staticmethod
  def neutral(hidden):
    import numpy as np
    packed = np.zeros(524, np.float32)
    packed[8] = 1
    packed[12:] = hidden
    return packed

  def exercise(self, spec, run, reset, inject):
    import numpy as np
    # Seed frame 0 independently for each fault, then recompute frames 1 and 2.
    hidden = None
    next_frames = hashlib.sha256()
    steps = 0
    def replay(i, restart):
      nonlocal hidden, steps
      require(i == steps % 3 and restart == (i == 0), 'Invalid parked recovery order')
      steps += 1
      if restart:
        reset()
        hidden = np.zeros(512, np.float32)
      image = np.frombuffer(self.frames[i], np.uint8).reshape(spec.warped_shape)
      out = run(image, self.neutral(hidden))
      require(out.dtype == np.float16 and out.shape == (OUTPUTS,) and out.tobytes() == self.expected[i].tobytes(),
              'Parked recovery drift')
      if i == 2:
        next_frames.update(out.tobytes())
      hidden = out[spec.output_slices['hidden_state']].copy()
      return out
    result = inject(self.expected, replay, parked=True)
    require(steps == 7*3, 'Incomplete parked recovery sequence')
    result['next_frame_sha256'] = next_frames.hexdigest()
    return result

  def sequence(self, spec, run, controls, *, local_feedback=False, progress_fd=None):
    import numpy as np
    hidden = np.zeros(512, np.float32)
    rows = []
    for i, frame in enumerate(self.frames):
      packed = self.neutral(hidden) if controls is None else controls(i, hidden)
      image = np.frombuffer(frame, np.uint8).reshape(spec.warped_shape)
      out = run(image, packed)
      require(out.shape == (OUTPUTS,) and out.dtype == np.float16 and np.isfinite(out).all(), 'Invalid replay output')
      rows.append(out.copy())
      previous = self.local[i] if local_feedback else rows[-1]
      hidden = previous[spec.output_slices['hidden_state']]
      if progress_fd is not None:
        if i+1 == COUNT and self.received_ns is not None:
          self.receive_to_end_ns = time.monotonic_ns()-self.received_ns
        require(os.write(progress_fd, bytes([i+1])) == 1, 'Parked progress channel failed')
    return rows

  @staticmethod
  def difference(array, target, spec):
    import numpy as np
    require(array.shape == target.shape == (COUNT, OUTPUTS) and array.dtype == target.dtype, 'Output mismatch')
    bits = np.uint16 if array.dtype == np.float16 else np.uint32
    changed = array.view(bits) != target.view(bits)
    frames = np.flatnonzero(changed.any(axis=1))
    delta = np.abs(array.astype(np.float64) - target)
    tiny = (array == 0) & (target != 0) & (np.abs(target) < np.finfo(np.float16).tiny)
    return dict(different_frames=len(frames), first_difference=int(frames[0]) if len(frames) else None,
                different_values=int(changed.sum()), hidden_differences=int(changed[:, spec.output_slices['hidden_state']].sum()),
                tiny_to_zero=int(tiny.sum()), sign_only=int((changed & (delta == 0)).sum()),
                over_limit=int((delta > .005).sum()), max_abs=float(delta.max()))

  def measure(self, spec, run, gpu, screen, *, progress_fd=None):
    import numpy as np
    require(screen['selected'] == 'arm_chain' and screen['fixed_exact'] == screen['photo_exact'] == COUNT,
            'Incomplete candidate screening')
    actual = self.sequence(spec, run, None, progress_fd=progress_fd)
    require(len(gpu.times) == gpu.middle.frames == len(gpu.bundle.times) == len(gpu.policy.times) == COUNT,
            'Incomplete hybrid replay')
    require(hashlib.sha256(self.data).hexdigest() == self.digest, 'Replay input changed')
    values = np.stack(actual)
    original = np.stack(self.expected)
    # The Comma independently checks these receipts over all 24 rows, including signed zeros.
    outputs = {name: hashlib.sha256(rows.astype('<f4', copy=False).tobytes()).hexdigest()
               for name, rows in (('comma', self.local), ('cpu', original), ('hybrid', values))}
    comparison = dict(hybrid_vs_cpu=self.difference(values, original, spec),
                      comma_vs_cpu=self.difference(self.local, original.astype(np.float32), spec),
                      comma_vs_hybrid=self.difference(self.local, values.astype(np.float32), spec))
    diagnostic = None if self.conditioned is None else self.difference(self.local, np.stack(self.conditioned).astype(np.float32), spec)
    return dict(status='parked_replayed', frames=COUNT, batch_sha256=self.digest, outputs_sha256=outputs, fixed_exact=screen['fixed_exact'],
                screen_exact=screen['photo_exact'], comparisons=comparison, gpu_frames=len(gpu.times),
                diagnostic_cpu_with_comma_history=diagnostic, recovery=self.recovery, receive_to_end_ns=self.receive_to_end_ns)


def replay_source(digest):
  require(len(digest) == 64 and bytes.fromhex(digest).hex() == digest, 'Invalid batch hash')
  code = level5.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True)
  code += f'\nCOUNT, PIXELS, OUTPUTS, BATCH = {COUNT}, {PIXELS}, {OUTPUTS}, {BATCH}\n'
  for function in (level5.bridge_values, level5.recovery_step, level5.panel_recovery):
    code += inspect.getsource(function) + '\n'
  code += inspect.getsource(ParkedReplay)
  code += f'\nPARKED_REPLAY = ParkedReplay({digest!r})\nhost_main(NATIVE_USB)\n'
  return level5.bundle_source(code)


def valid_digest(value):
  return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_result(row, digest):
  if row.get('status') == 'aborted':
    raise RuntimeError(f"Jetson {row.get('phase')}: {str(row.get('error'))[:180]}")
  require(row.get('status') == 'parked_replayed' and row.get('batch_sha256') == digest and
          all(type(row.get(k)) is int and row[k] == COUNT for k in ('frames', 'gpu_frames', 'fixed_exact', 'screen_exact')),
          'Unverified replay receipt')
  require(set(row['comparisons']) == {'hybrid_vs_cpu', 'comma_vs_cpu', 'comma_vs_hybrid'}, 'Incomplete comparisons')
  outputs = row.get('outputs_sha256')
  require(isinstance(outputs, dict) and set(outputs) == {'comma', 'cpu', 'hybrid'} and all(map(valid_digest, outputs.values())),
          'Missing output receipts')
  for key, comparison in row['comparisons'].items():
    a, b = key.split('_vs_')
    require((outputs[a] == outputs[b]) == (comparison['different_values'] == 0), 'Inconsistent output receipts')
  diagnostic = row['diagnostic_cpu_with_comma_history']
  require((diagnostic is None) == (row['comparisons']['comma_vs_cpu']['different_frames'] == 0),
          'Inconsistent history diagnostic')
  for diff in [*row['comparisons'].values(), *([] if diagnostic is None else [diagnostic])]:
    n, first, over, peak = (diff[k] for k in ('different_frames', 'first_difference', 'over_limit', 'max_abs'))
    total, hidden, tiny, signs = (diff[k] for k in ('different_values', 'hidden_differences', 'tiny_to_zero', 'sign_only'))
    require(all(type(x) is int and x >= 0 for x in (n, total, hidden, tiny, signs, over))
            and n <= COUNT and n <= total <= n*OUTPUTS and tiny+signs+over <= total and hidden <= min(total, n*512) and
            type(peak) in (float, int) and math.isfinite(peak) and peak >= 0 and (peak > level5.LIMIT) == (over > 0)
            and ((n == 0 and first is None and peak == 0) or (n > 0 and type(first) is int and 0 <= first <= COUNT-n)),
            'Invalid comparison receipt')
  return all(diff['different_frames'] == 0 for diff in row['comparisons'].values())


def memory_floor(mib):
  available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:'))
  require(available >= mib*1024, 'Comma memory headroom lost')


def ram_buffer(ctx, size, *, reserve=None):
  # Python can fall back to /tmp for a large multiprocessing arena. Never put camera data there.
  reserve = size if reserve is None else reserve
  space = os.statvfs('/dev/shm')
  require(0 < size <= reserve <= 256 << 20 and space.f_bavail * space.f_frsize >= reserve + (64 << 20), 'Camera RAM reserve')
  memory_floor(1024 + (reserve >> 20))
  raw = ctx.RawArray('B', size)
  arena = raw._wrapper._state[0][0]
  require(os.fstat(arena.fd).st_dev == os.stat('/dev/shm').st_dev, 'Shared memory unavailable')
  return raw


def harness_present(ps):
  # On cuatro a disconnected harness also returns a low ignition flag.
  return str(ps.pandaType) != 'cuatro' or str(getattr(ps, 'harnessStatus', '')) in ('normal', 'flipped')


def model_state(sm, running):
  processes = [proc for proc in sm['managerState'].processes if proc.name == 'modeld']
  pandas = sm['pandaStates']
  return (len(pandas) > 0 and all(str(ps.pandaType) != 'unknown' and harness_present(ps) and ps.controlsAllowed is False for ps in pandas)
          and any(ps.ignitionLine or ps.ignitionCan for ps in pandas) is running
          and len(processes) == 1 and processes[0].running is running and processes[0].shouldBeRunning is running
          and sm['deviceState'].started is running)


def message_issue(sm, k, now):
  limit = {'liveCalibration': 1., 'deviceState': 2., 'managerState': 2., 'pandaStates': .5}.get(k, .20)
  rx = now - sm.recv_time[k]
  pub = (round(now*1e9) - sm.logMonoTime[k]) / 1e9
  if sm.seen[k] and sm.valid[k] and sm.logMonoTime[k] > 0 and 0 <= rx <= limit and 0 <= pub <= limit:
    return None
  reason = ('missing' if not sm.seen[k] else 'invalid' if not sm.valid[k] else
            'clock' if sm.logMonoTime[k] <= 0 or not (rx >= 0 and pub >= 0) else
            'receive_stale' if rx > limit else 'publish_stale')
  def age(value):
    return round(value*1000, 3) if sm.seen[k] and math.isfinite(value) else None
  return dict(service=k, reason=reason, seen=sm.seen[k], valid=sm.valid[k], updated=sm.updated[k],
              recv_age_ms=age(rx), publish_age_ms=age(pub), limit_ms=int(limit*1000))


def calibration_evidence(sm, now):
  # calibrationd checks its own cameraOdometry-polled subscriptions. These are
  # independent observations from our carState-polled subscriber, never a waiver.
  data = sm['liveCalibration']
  inputs = {}
  for name in ('cameraOdometry', 'carState'):
    seen = sm.seen.get(name, False)
    inputs[name] = dict(seen=seen, valid=sm.valid.get(name), updated=sm.updated.get(name),
                        alive=getattr(sm, 'alive', {}).get(name), freq_ok=getattr(sm, 'freq_ok', {}).get(name),
                        publish_age_ms=round((round(now*1e9)-sm.logMonoTime[name])/1e6, 3) if seen else None)
  return dict(status=str(data.calStatus), percent=data.calPerc, valid_blocks=data.validBlocks, valid=sm.valid['liveCalibration'],
              observer_inputs=inputs)


def fresh(sm, now, trace=None, *, admission=False):
  # Only the two pre-capture barriers may discard transient publications.
  pending = None
  for k in SERVICES:
    issue = message_issue(sm, k, now)
    if k == 'liveCalibration' and sm.seen[k]:
      calibrated = str(sm[k].calStatus) == 'calibrated'
      if trace is not None and (issue or not calibrated):
        trace['last_rejected_calibration'] = calibration_evidence(sm, now)
        if issue:
          issue['calibration'] = trace['last_rejected_calibration']
          trace['last_issue'] = issue
      require(calibrated, 'Calibration required')
      if not issue:
        angles = sm[k].rpyCalib
        require(len(angles) == 3 and all(math.isfinite(v) for v in angles), 'Missing calibration angles')
    if issue:
      if trace is not None:
        trace['last_issue'] = issue
        if k in FRAME_SERVICES:
          issue.update(frame=sm[k].frameId if sm.seen[k] else None, calibration=str(sm['liveCalibration'].calStatus))
        if admission:
          trace[trace['stage']].setdefault('first_rejected', {}).setdefault(k, issue)
      retry = k in FRAME_SERVICES and issue['reason'] != 'clock'
      if k == 'liveCalibration':
        # Only an in-date, already calibrated but invalid envelope may be
        # discarded. No old calibration or invalid angles can authorise capture.
        retry = (issue['reason'] == 'invalid' and 0 <= now-sm.recv_time[k] <= 1.
                 and sm.logMonoTime[k] > 0 and 0 <= round(now*1e9)-sm.logMonoTime[k] <= 1_000_000_000)
      require(admission and retry, f"{k}: {issue['reason']}")
      pending = issue
  require(model_state(sm, True), 'Expected ignition, local modeld and inactive Panda controls')
  cs, sd, controls = (sm[k] for k in park.SERVICES)
  reason = park._evaluate_park(cs, sd, controls)
  require(reason is None, reason)
  cc = sm['carControl']
  require(cs.canValid is True and sd.active is False and cc.enabled is False and cc.latActive is False
          and cc.longActive is False, 'CAN, steering or braking guard')
  return pending


def no_external():
  try:
    os.lstat(MARKER)
  except FileNotFoundError:
    pass
  else:
    raise ValueError('External AI marker present')
  require(os.getenv('SIMULATION', '0') == '0' and os.getenv('REPLAY', '0') == '0', 'External AI or replay active')


def parked(params, sm, wait=0, trace=None, *, admission=False):
  no_external()
  require(params.get_bool('IsOnroad') and not params.get_bool('IsOffroad') and
          not params.get_bool('NexoJetsonUsb'), 'Expected parked onroad NEXO with local model')
  sm.update(wait)
  return fresh(sm, time.monotonic(), trace, admission=admission)


class MissingModelOutputs(TimeoutError):
  """The initial subscriber observed no modeld output at all, before any camera was opened."""


def park_observer():
  from openpilot.cereal import messaging
  return messaging.SubMaster([*SERVICES, *OBSERVED], poll='carState')


def publisher_sample(sm, now, stats):
  # Count observed publications independently of admission resets. A conflated
  # reader cannot measure every publication or diagnose a daemon from its PID.
  samples = stats['publishers']
  for name in (*FRAME_SERVICES, *OBSERVED, 'liveCalibration'):
    if name not in sm.seen:
      continue
    row = samples.setdefault(name, dict(updates=0, valid_updates=0))
    row['seen'] = sm.seen[name]
    if not row['seen']:
      continue
    row['valid'] = sm.valid[name]
    row['age_ms'] = round((round(now*1e9)-sm.logMonoTime[name])/1e6, 3)
    if sm.updated[name]:
      row['updates'] += 1
      row['valid_updates'] += int(sm.valid[name])
      if name in (*FRAME_SERVICES, 'wideRoadCameraState', 'cameraOdometry'):
        fid = sm[name].frameId
        row.setdefault('first_id', fid)
        if 'last_id' in row:
          step = fid - row['last_id']
          row['max_step'] = max(row.get('max_step', 0), step)
          row['non_advancing'] = row.get('non_advancing', 0) + int(step <= 0)
        row['last_id'] = fid
  if sm.updated['managerState'] or 'processes' not in stats:
    processes = stats.setdefault('processes', {})
    for proc in sm['managerState'].processes:
      if proc.name in ('camerad', 'modeld', 'calibrationd'):
        pid = getattr(proc, 'pid', None)
        row = processes.setdefault(proc.name, dict(first_pid=pid, changes=0))
        row['changes'] += int(row.get('pid', pid) != pid)
        row.update(pid=pid, running=proc.running, expected=proc.shouldBeRunning)
  if sm.updated['deviceState'] or 'device' not in stats:
    dev = sm['deviceState']
    stats['device'] = dict(thermal=str(getattr(dev, 'thermalStatus', 'unknown')),
                           memory_pct=getattr(dev, 'memoryUsagePercent', None), cpu_pct=list(getattr(dev, 'cpuUsagePercent', [])))


def await_model(params, sm, trace):
  """Discard pre-setup publications. Camera and model may publish on different polls."""
  start = time.monotonic()
  previous = {}
  counters = {'modelV2': 'new_frames', 'roadCameraState': 'camera_frames'}
  stats = dict(new_frames=0, camera_frames=0, calibration_updates=0, blocked_polls=0, publishers={})
  trace[trace['stage']] = stats
  barrier = round(start*1e9)
  last_calibration = None
  while True:
    issue = parked(params, sm, 30, trace, admission=True)
    now = time.monotonic()
    elapsed = now-start
    publisher_sample(sm, now, stats)
    stats['elapsed_ms'] = round(elapsed*1000, 3)
    if elapsed >= 4 and trace['stage'] == 'startup' and sm.seen['roadCameraState'] and all(
        sm.seen.get(k) is False for k in ('modelV2', 'cameraOdometry', 'drivingModelData')):
      road = stats['publishers']['roadCameraState']
      stats['road_advanced'] = road.get('first_id') is not None and road['last_id'] > road['first_id']
      if stats['road_advanced'] and message_issue(sm, 'roadCameraState', now) is None:
        raise MissingModelOutputs('No modelV2, drivingModelData or cameraOdometry during startup')
    require(elapsed < 4, 'Camera/modelV2/liveCalibration admission timeout')
    if issue:
      stats['blocked_polls'] += 1
      previous.clear()
      stats['new_frames'] = stats['camera_frames'] = stats['calibration_updates'] = 0
      last_calibration = None
      barrier = round(now*1e9)
      continue
    if sm.updated['liveCalibration']:
      stamp = sm.logMonoTime['liveCalibration']
      require(last_calibration is None or stamp > last_calibration, 'liveCalibration did not advance')
      if stamp > barrier:
        last_calibration = stamp
        stats['calibration_updates'] = min(2, stats['calibration_updates']+1)
    for k, counter in counters.items():
      if not sm.updated[k]:
        continue
      stamp, fid = sm.logMonoTime[k], sm[k].frameId
      if k in previous:
        require(stamp > previous[k][0] and fid > previous[k][1], f'{k} did not advance')
      if stamp > barrier:
        previous[k] = stamp, fid
        stats[counter] = min(2, stats[counter]+1)
    if stats['new_frames'] == stats['camera_frames'] == stats['calibration_updates'] == 2:
      stats['accepted_calibration'] = calibration_evidence(sm, time.monotonic())
      return


def vehicle(params):
  from openpilot.cereal import car
  from openpilot.selfdrive.modeld.helpers import usbgpu_enabled
  require(not usbgpu_enabled(), 'Local QCOM model required')
  with car.CarParams.from_bytes(params.get('CarParams')) as cp:
    require(cp.carFingerprint == 'HYUNDAI_NEXO_1ST_GEN' and cp.notCar is False, 'NEXO FE required')


def geometry(params, sm, streams):
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  from openpilot.common.transformations.model import get_warp_matrix
  rpy = np.array(sm['liveCalibration'].rpyCalib, dtype=np.float32)
  require(rpy.shape == (3,) and np.isfinite(rpy).all(), 'Missing calibration angles')
  rpy[2] -= np.radians(params.get_float('CameraYawTrimDeg') * .01)
  dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['roadCameraState'].sensor))]
  transforms = []
  for i, (_, wide) in enumerate(streams):
    matrix = get_warp_matrix(rpy, dc.ecam.intrinsics if wide else dc.fcam.intrinsics, bool(i)).astype(np.float32)
    require(matrix.shape == (3, 3) and np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > 1e-10,
            'Invalid camera calibration')
    transforms.append(matrix)
  return transforms


def camera_layout(streams):
  from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
  first = streams[0][0]
  width, height = first.width, first.height
  require(0 < width <= 4096 and 0 < height <= 3072 and not (width%2 or height%2), 'Camera dimensions')
  stride, rows, _, size = get_nv12_info(width, height)
  for c, _ in streams:
    require((c.width, c.height, c.stride, c.uv_offset, c.buffer_len) == (width, height, stride, rows*stride, size),
            'Unsupported native camera layout')
  return width, height, size, 1 if first is streams[1][0] else 2


def connect_cameras(params):
  from msgq.visionipc import VisionIpcClient, VisionStreamType as V
  from openpilot.selfdrive.modeld.helpers import select_vision_streams
  available = VisionIpcClient.available_streams('camerad', block=False)
  wide = V.VISION_STREAM_WIDE_ROAD
  use_wide = bool(params.get('UseWideCamera', return_default=True))
  main, extra = select_vision_streams(available, V.VISION_STREAM_ROAD, wide, use_wide)
  require(main is not None and (not use_wide or extra), 'Expected camera streams unavailable')
  streams = []
  for stream in [main, wide] if extra else [main]:
    c = VisionIpcClient('camerad', stream, True)
    require(c.connect(False), 'VisionIPC unavailable')
    streams.append((c, stream == wide))
  return streams if extra else streams*2


def pair(streams, check, *, poll_model=False, waits=None, index=None):
  def read(client):
    check()
    if poll_model:
      # The model subscriber keeps only the latest message. Service it
      # during a camera wait, without renewing the original 80 ms budget.
      start, cpu = time.perf_counter_ns(), time.thread_time_ns()
      end = start+80_000_000
      receive_ns = calls = 0
      try:
        while True:
          before = time.perf_counter_ns()
          remaining = end-before
          require(remaining > 0, 'Camera timeout')
          calls += 1
          try:
            buf = client.recv(min(12, (remaining+999_999)//1_000_000))
          finally:
            after = time.perf_counter_ns()
            receive_ns += after-before
          require(after < end, 'Camera timeout')
          if buf is not None:
            break
          require(client.is_connected(), 'Camera disconnected')
          check()
      finally:
        if waits is not None:
          name = 'road' if client is first else 'wide'
          elapsed = round((time.perf_counter_ns()-start)/1e6, 3)
          if name not in waits or elapsed > waits[name]['wall_ms']:
            waits[name] = dict(index=index, wall_ms=elapsed, recv_ms=round(receive_ns/1e6, 3), calls=calls,
                               thread_cpu_ms=round((time.thread_time_ns()-cpu)/1e6, 3))
    else:
      buf = client.recv(80)
    require(buf is not None, 'Camera timeout')
    return buf, client.frame_id, client.timestamp_sof, client.timestamp_eof

  first, second = (s[0] for s in streams)
  a = read(first)
  if first is second:
    return a, a
  b = read(second)
  if abs(a[2]-b[2]) > 10_000_000:
    if a[2] < b[2]:
      a = read(first)
    else:
      b = read(second)
  require(abs(a[2]-b[2]) <= 10_000_000, 'Camera pair out of sync')
  return a, b


def copy_pair(views, streams, layout, previous, dst, indices, i):
  for j, (buf, fid, sof, eof) in enumerate(views[:layout[3]]):
    c = streams[j][0]
    require((buf.width, buf.height, buf.stride, buf.uv_offset, len(buf.data)) ==
            (c.width, c.height, c.stride, c.uv_offset, c.buffer_len), 'Camera layout changed')
    require(0 < sof <= eof and 0 <= time.monotonic_ns()-eof < 150_000_000, 'Stale camera buffer')
    if previous[j] is not None:
      old, stamp = previous[j]
      require(fid == old+1 and 25_000_000 < sof-stamp < 75_000_000, f'Camera discontinuity at {i}')
    previous[j] = (fid, sof)
    require(buf.frame_id == fid, 'Camera buffer replaced')
    source = np.frombuffer(buf.data, np.uint8)
    if indices is None:
      dst[j] = source
    else:
      # Checked indices, gathered while VisionIPC still owns this frame.
      # Never retain the source across recv or send a partial projection.
      np.take(source, indices[j], out=dst[j], mode='clip')
    del source
    require(buf.frame_id == fid, 'Camera buffer changed during copy')
  if indices is not None:
    now = time.monotonic_ns()
    require(all(0 <= now-view[3] < 150_000_000 for view in views), 'Camera pair expired during projection')


def collect(streams, layout, check, raw, stamps=None, *, indices=None, digest=None, waits=None):
  previous = [None, None]
  start = time.monotonic()
  require(digest is None or indices is not None, 'Expected projected camera inputs')
  hash_ns = peak_hash_ns = 0
  view_bytes = layout[2] if indices is None else PIXELS//2
  images = np.frombuffer(raw, np.uint8).reshape(COUNT, layout[3], view_bytes)
  max_copy_ns = 0
  for i, dst in enumerate(images):
    views = pair(streams, check, poll_model=indices is not None, waits=waits, index=i)
    check()
    copy_start = time.perf_counter_ns()
    copy_pair(views, streams, layout, previous, dst, indices, i)
    max_copy_ns = max(max_copy_ns, time.perf_counter_ns()-copy_start)
    if digest is not None:
      # Only the owned, validated pair, in wire order. Never hash VisionIPC memory.
      started = time.perf_counter_ns()
      digest.update(memoryview(dst).cast('B'))
      elapsed = time.perf_counter_ns()-started
      hash_ns += elapsed
      peak_hash_ns = max(peak_hash_ns, elapsed)
    if stamps is not None:
      stamps.append((views[0][1], views[1][1], views[0][3]))
    check()
    require(time.monotonic()-start < 3, 'Capture deadline')
  require(all(any(not np.array_equal(img, view[0]) for img in view[1:]) for view in images.swapaxes(0, 1)),
          'Frozen road image')
  record = dict(frames=COUNT, elapsed_s=round(time.monotonic()-start, 4), wide=streams[0][0] is not streams[1][0],
                max_pair_copy_ms=round(max_copy_ns/1e6, 3))
  if digest is not None:
    record.update(pair_hash_total_ms=round(hash_ns/1e6, 3), max_pair_hash_ms=round(peak_hash_ns/1e6, 3))
  return record


def concurrent_proof(params, sm, trace):
  """Keep the existing camera subscriber current during the independent P check."""
  from concurrent.futures import ThreadPoolExecutor, wait
  start = time.monotonic()
  row = trace['park_proof'] = dict(polls=0)
  try:
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='p24-proof') as reader:
      proof = reader.submit(park.live_park_proof)
      while not wait([proof], timeout=.012).done:
        parked(params, sm)
        row['polls'] += 1
      allowed, reason = proof.result()
      require(allowed, reason)
      parked(params, sm)
  finally:
    row['wall_ms'] = round((time.monotonic()-start)*1000, 3)


def prepare_park(params, sm, trace, *, monitor=False):
  """Prove park from service metadata before opening any camera streams."""
  trace['stage'] = 'park_proof'
  vehicle(params)
  if monitor:
    concurrent_proof(params, sm, trace)
  else:
    allowed, reason = park.live_park_proof()
    require(allowed, reason)
  # Require a complete second sample window in our own subscriber after the initial proof.
  trace['stage'] = 'vehicle_messages'
  until = time.monotonic()+4
  while missing := [k for k in SERVICES if k not in FRAME_SERVICES and not sm.seen[k]]:
    require(time.monotonic() < until, f'Missing messages: {missing}')
    sm.update(50)
  trace['stage'] = 'startup'
  await_model(params, sm, trace)


def capture(params, sm, ctx, trace, *, projection=None, digest=None, prepare_ram=None):
  from openpilot.tools.jetson.state import read_fresh, RUNTIME
  prepare_park(params, sm, trace, monitor=projection is not None)
  trace['stage'] = 'camera_setup'
  setup = trace['setup_ms'] = {}
  def timed(name, fn, *args):
    start = time.perf_counter_ns()
    try:
      return fn(*args)
    finally:
      setup[name] = round((time.perf_counter_ns()-start)/1e6, 3)
  streams = timed('vision_ipc', connect_cameras, params)
  layout = timed('layout', camera_layout, streams)
  # Warm lazy imports before the second barrier. Only use post-barrier calibration.
  timed('geometry', geometry, params, sm, streams)
  full = COUNT*layout[3]*layout[2]
  if projection is None:
    raw = timed('ram', ram_buffer, ctx, full)
  else:
    require(layout[3] == 2, 'Both road cameras required')
    trace['buffer'] = dict(mode='direct_nv12_gather', bytes=COUNT*PIXELS, full_batch_bytes=full)
    def allocate():
      return ram_buffer(ctx, COUNT*PIXELS, reserve=full)
    raw = timed('ram', allocate) if prepare_ram is None else timed('ram', prepare_ram, allocate)
  trace['stage'] = 'after_setup'
  await_model(params, sm, trace)
  trace['stage'] = 'stable_park'
  start = time.monotonic()
  last_model = sm['modelV2'].frameId
  while time.monotonic()-start < park.STABLE_PARK_S:
    parked(params, sm, 30, trace)
  require(sm['modelV2'].frameId > last_model, 'Local model is not advancing')
  transforms = geometry(params, sm, streams)
  indices = None
  if projection is not None:
    trace['stage'] = 'projection_setup'
    indices = timed('projection', projection, layout, transforms, lambda: parked(params, sm, trace=trace))
  def hud():
    status = read_fresh(RUNTIME/'ncm-display.json', age=2)
    return bool(status and status.get('state') == 'connected' and status.get('hello_complete') is True
                and status.get('inference_enabled') is False)
  hud_before = hud()
  # Drop any frame queued during admission. Never use a VisionIPC buffer after a later recv.
  trace['stage'] = 'camera_sync'
  waits = trace.setdefault('longest_camera_wait', {}) if projection is not None else None
  pair(streams, lambda: parked(params, sm, trace=trace), poll_model=projection is not None, waits=waits)
  first_model = sm['modelV2'].frameId
  models, stamps = set(), []
  def check(wait=0):
    parked(params, sm, wait, trace)
    m = sm['modelV2']
    models.add((m.frameId, m.frameIdExtra, m.timestampEof))
  try:
    trace['stage'] = 'collect'
    record = collect(streams, layout, check, raw, stamps, indices=indices, digest=digest, waits=waits)
    trace['stage'] = 'local_alignment'
    deadline = time.monotonic()+.2
    while sm['modelV2'].frameId < stamps[-1][0] and time.monotonic() < deadline:
      check(10)
    check()
    vehicle(params)
    advance = sm['modelV2'].frameId - first_model
    require(0 < advance <= COUNT+5, 'Local model continuity lost')
    trace['matched_camera_frames'] = sum(stamp in models for stamp in stamps)
    trace['missing_indices'] = [i for i, stamp in enumerate(stamps) if stamp not in models]
    require(trace['matched_camera_frames'] == COUNT, 'Incomplete camera and modelV2 alignment')
    trace['stage'] = 'complete'
    record.update(local_model_advance=advance, hud_connected_before=hud_before, hud_connected_after=hud())
    return record, raw, layout, transforms
  except BaseException:
    np.frombuffer(raw, np.uint8).fill(0)
    raise


def guard_offroad():
  no_external()
  probe.guard()


def shutdown_link(trace, index):
  """A dropped carrier alone does not identify a power failure."""
  usb = trace['usb'] = dict(state=probe.read(probe.UDC/'state'), speed=probe.read(probe.UDC/'current_speed'),
                            carrier=probe.read(probe.NET/'usb0/carrier'), ifindex=probe.read(probe.NET/'usb0/ifindex'))
  if not (usb['state'] == 'configured' and usb['speed'] in ('super-speed', 'super-speed-plus')
          and usb['carrier'] == '1' and usb['ifindex'] == str(index)):
    trace['stage'] = 'usb_changed'
    raise ValueError('USB NCM lost or changed during shutdown')
  # An up/down cycle can fit entirely between samples. Older kernels may omit this counter.
  value = probe.read(probe.NET/'usb0/carrier_changes')
  count = int(value) if value is not None and value.isdecimal() else None
  history = trace.setdefault('carrier_changes', dict(first=count))
  history.update(last=count, unchanged=count == history['first'] if history['first'] is not None else None)
  if history['unchanged'] is False or (value is not None and count is None):
    trace['stage'] = 'carrier_changed'
    raise ValueError('USB carrier transition or lost counter')
  trace['usb_checks'] = trace.get('usb_checks', 0) + 1


def shutdown_status(sm, transition, now):
  missing = []
  for k in ('managerState', 'deviceState', 'pandaStates'):
    stamp = sm.logMonoTime[k]
    reason = ('invalid' if not sm.valid[k] else 'clock' if not 0 < stamp <= now else
              'before_offroad' if transition is not None and stamp <= transition else
              'stale' if now-stamp > 1_000_000_000 else None)
    if reason:
      missing.append(f'{k}.{reason}')
  models = [proc for proc in sm['managerState'].processes if proc.name == 'modeld']
  pandas = sm['pandaStates']
  return dict(pending_messages=missing, started=sm['deviceState'].started, modeld_count=len(models),
              modeld_running=models[0].running if len(models) == 1 else None,
              modeld_expected=models[0].shouldBeRunning if len(models) == 1 else None,
              pandas_known=bool(len(pandas)) and all(str(ps.pandaType) != 'unknown' for ps in pandas),
              ignition_line=any(ps.ignitionLine for ps in pandas), ignition_can=any(ps.ignitionCan for ps in pandas),
              controls_allowed=any(ps.controlsAllowed for ps in pandas))


def shutdown_stage(trace):
  """Explain the current observation. Never use these labels as permission to replay."""
  missing = trace['pending_messages']
  if not trace['pandas_known'] or any(reason.startswith('pandaStates.') for reason in missing):
    return 'panda_evidence'
  if trace['controls_allowed']:
    return 'controls_allowed'
  if trace['ignition_line']:
    return 'ignition_line'
  if trace['ignition_can']:
    return 'ignition_can'
  if missing:
    return 'shutdown_messages'
  if trace['started']:
    return 'device_started'
  if trace['is_onroad'] or not trace['is_offroad']:
    return 'offroad_params'
  if trace['modeld_count'] != 1 or trace['modeld_running'] or trace['modeld_expected']:
    return 'modeld_exit'
  return 'final_checks'


def check_panda_source(pandas, trace):
  """Keep the parked cuatro and its harness orientation across the power transition."""
  if 'parked_cuatro' not in trace:
    return
  if len(pandas) != 1 or str(pandas[0].pandaType) != 'cuatro':
    trace['stage'] = 'panda_changed'
    raise ValueError('Panda source changed during shutdown')
  ps = pandas[0]
  if not harness_present(ps) or str(ps.harnessStatus) != trace['parked_cuatro']['harness']:
    trace['stage'] = 'harness_changed'
    raise ValueError('Comma 4 harness lost or changed during shutdown')
  uptime = getattr(ps, 'uptime', None)
  last = trace.get('last_uptime_s', trace['parked_cuatro']['uptime_s'])
  if uptime is not None and last is not None and uptime < last:
    trace['stage'] = 'panda_restart'
    raise ValueError('Panda uptime decreased during shutdown')
  if uptime is not None:
    trace['last_uptime_s'] = uptime


def observe_power(ps, trace, sample):
  """Bounded, receive-only evidence. Cached harness ADC readings cannot prove ignition."""
  orientation = sample['harness']
  channel = {'normal': 1, 'flipped': 2}[orientation]
  sbu = getattr(ps, f'sbu{channel}Voltage', None)
  counts = [getattr(getattr(ps, f'canState{i}', None), 'totalRxCnt', None) for i in range(3)]
  current = dict(at_ms=sample['at_ms'], uptime_s=getattr(ps, 'uptime', None), supply_mv=getattr(ps, 'voltage', None),
                 ignition_sbu=channel, cached_sbu_v=round(sbu, 3) if sbu is not None and math.isfinite(sbu) else None,
                 can_rx=counts)
  power = trace.setdefault('power', dict(first=current, last=current, samples=0, last_rx_change_ms=None))
  previous = power['last']
  if power['samples'] and current['at_ms'] <= previous['at_ms']:
    return
  power.update(last=current, samples=power['samples']+1)
  if None not in counts and None not in previous['can_rx'] and counts != previous['can_rx']:
    power['last_rx_change_ms'] = current['at_ms']


def observe_ignition(sm, trace, start, now):
  """Count only new valid publications, including edges between USB samples."""
  stamp = sm.logMonoTime['pandaStates']
  pandas = sm['pandaStates']
  if not (sm.updated['pandaStates'] and sm.valid['pandaStates'] and start < stamp <= now
          and now-stamp <= 1_000_000_000 and len(pandas) and all(str(ps.pandaType) != 'unknown' for ps in pandas)):
    return
  line = any(ps.ignitionLine for ps in pandas)
  can = any(ps.ignitionCan for ps in pandas)
  sample = dict(at_ms=round((stamp-start)/1e6, 3), line=line, can=can)
  if len(pandas) == 1:
    sample.update(panda=str(pandas[0].pandaType), harness=str(getattr(pandas[0], 'harnessStatus', 'unknown')))
  trace.setdefault('first_ignition', sample)
  trace['last_ignition'] = sample
  if sample.get('panda') == 'cuatro' and 'parked_cuatro' not in trace:
    if trace['first_ignition'].get('panda') != 'cuatro':
      trace['stage'] = 'panda_changed'
      raise ValueError('Panda source changed during shutdown')
    trace['parked_cuatro'] = dict(harness=sample['harness'], uptime_s=getattr(pandas[0], 'uptime', None))
  check_panda_source(pandas, trace)
  if sample.get('panda') == 'cuatro':
    observe_power(pandas[0], trace, sample)
  if not line and not can:
    trace.setdefault('both_clear_at_ms', sample['at_ms'])
  elif 'both_clear_at_ms' in trace:
    trace['stage'] = 'ignition_returned'
    raise ValueError('Ignition returned during shutdown')


def wait_reply(trace, start, now):
  """Sample the existing status file. Never open a connection or renew a lease."""
  status = trace.setdefault('display_wait', dict(checks=0, fresh=0, last_fresh_ms=None))
  status['checks'] += 1
  status['latest_fresh'] = display_reply(start / 1e9) is not None
  if status['latest_fresh']:
    status['fresh'] += 1
    status['last_fresh_ms'] = round((now-start)/1e6, 3)


def wait_offroad(params, sm, trace, index, *, link_only=False):
  pandas = sm['pandaStates']
  if len(pandas) == 1 and str(pandas[0].pandaType) == 'cuatro':
    require(harness_present(pandas[0]), 'Parked harness missing')
    trace['parked_cuatro'] = dict(harness=str(pandas[0].harnessStatus), uptime_s=getattr(pandas[0], 'uptime', None))
  intro = '영상 수집 없는 연결 검사입니다.' if link_only else '도로 영상 입력 24개를 메모리에 확보했습니다.'
  print(intro, '[지금 차량 전원 OFF] P단과 주차 브레이크를 유지하고 현장에서 시동과 ACC를 모두 꺼 주세요.',
        '검사 도구가 자동으로 끄지 않습니다. 콤마4와 Jetson 전원 및 USB 연결을 유지해 주세요. 종료 확인 기한은 90초입니다.',
        sep='\n', file=sys.stderr, flush=True)
  start = time.monotonic_ns()
  end = start + 90_000_000_000
  next_link = next_notice = start
  transition = None
  while time.monotonic_ns() < end:
    no_external()
    sm.update(30)
    offroad, onroad = params.get_bool('IsOffroad'), params.get_bool('IsOnroad')
    off = offroad and not onroad
    now = time.monotonic_ns()
    trace.update(elapsed_ms=round((now-start)/1e6, 3), is_offroad=offroad, is_onroad=onroad)
    was_clear = 'both_clear_at_ms' in trace
    observe_ignition(sm, trace, start, now)
    if not was_clear and 'both_clear_at_ms' in trace:
      print('두 시동 신호가 모두 꺼졌습니다. 전원을 다시 켜지 말고 종료 확인을 기다려 주세요.', file=sys.stderr, flush=True)
    require(transition is None or off, 'Offroad lost during shutdown')
    # CAN may stop before hardwared publishes Offroad. A stale sample never grants permission.
    if sm.updated['carState'] and sm.valid['carState']:
      cs = sm['carState']
      car_stamp = sm.logMonoTime['carState']
      if start < car_stamp <= now and now-car_stamp <= 200_000_000 and cs.canValid and not getattr(cs, 'canTimeout', False):
        trace['last_valid_car_ms'] = round((car_stamp-start)/1e6, 3)
      require(str(cs.gearShifter) == 'park' and cs.standstill and math.isfinite(cs.vEgo) and abs(cs.vEgo) <= .05
              and not cs.gasPressed, 'Park lost before Offroad')
    require(not (sm['carControl'].enabled or sm['carControl'].latActive or sm['carControl'].longActive
                 or sm['selfdriveState'].active or sm['selfdriveState'].enabled or sm['controlsState'].deprecated.enabled),
            'Control active before Offroad')
    first_off = off and transition is None
    if not off and now < min(next_link, next_notice):
      continue
    trace.update(shutdown_status(sm, transition, now))
    trace['stage'] = shutdown_stage(trace)
    if first_off or now >= next_link or now >= next_notice:
      shutdown_link(trace, index)
      next_link = now + 200_000_000
    # manager writes Params before stopping modeld. Require all three publishers
    # to provide valid, fresh evidence strictly after observing that transition.
    if off:
      guard_offroad()
      if first_off:
        transition = time.monotonic_ns()
        trace['offroad_at_ms'] = trace['elapsed_ms']
    if first_off or now >= next_notice:
      if now-start >= 5_000_000_000:
        wait_reply(trace, start, now)
      hint = {'ignition_line': '시동선 켜짐. 시동이나 ACC를 켜 두면 검사가 진행되지 않습니다.',
              'ignition_can': 'CAN 시동 신호가 남아 있습니다.',
              'panda_evidence': '새 Panda 상태를 기다립니다.'}.get(trace['stage'], '장치와 자체 모델 종료를 확인하고 있습니다.')
      peer = {None: '대기', True: '확인', False: '미확인'}[trace.get('display_wait', {}).get('latest_fresh')]
      print(f"종료 확인 {trace['elapsed_ms']/1000:.1f}/90초  Offroad={off}  {hint}",
            f"USB 확인 {trace['usb_checks']}회  Jetson 새 응답 {peer}", file=sys.stderr, flush=True)
      next_notice = now + 5_000_000_000
    if off and not first_off and 'both_clear_at_ms' in trace and not trace['pending_messages'] and model_state(sm, False):
      shutdown_link(trace, index)
      guard_offroad()
      finished = time.monotonic_ns()
      if finished < end and not shutdown_status(sm, transition, finished)['pending_messages']:
        trace.update(stage='shutdown_verified', verified_at_ms=round((finished-start)/1e6, 3))
        return
      if finished >= end:
        break
  now = time.monotonic_ns()
  trace.update(shutdown_status(sm, transition, now))
  trace.update(timed_out=True, stage=shutdown_stage(trace))
  wait_reply(trace, start, now)
  raise TimeoutError('Offroad, ignition or modeld shutdown timeout')


def local_policy(parent):
  """Load the installed policy only in a supervised Offroad child."""
  import ctypes
  import signal
  require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == parent, 'Parent guard')
  guard_offroad()
  from types import SimpleNamespace
  from openpilot.common.file_chunker import open_file_chunked
  from openpilot.selfdrive.modeld.compile_modeld import make_input_queues
  from openpilot.selfdrive.modeld.helpers import get_tg_input_devices, load_oob, modeld_pkl_path, usbgpu_enabled
  from openpilot.selfdrive.modeld.jetlink.spec import native_spec
  from tinygrad import Device, Tensor
  devices = get_tg_input_devices('openpilot.selfdrive.modeld.modeld', False)
  require(not usbgpu_enabled() and Device.DEFAULT == 'QCOM' and devices['WARP_DEV'] == devices['QUEUE_DEV'] == 'QCOM',
          'Local QCOM required')
  require(sha256_file(NATIVE_MODEL)[0] == level5.MODEL, 'Changed local ONNX')
  guard_offroad()
  jits = load_oob(open_file_chunked(modeld_pkl_path(False)))
  meta = jits['metadata']
  spec = native_spec(SimpleNamespace(input_shapes=meta['input_shapes'], output_slices=meta['output_slices'], frame_skip=4))
  require(spec.sha256 == level5.MODEL and spec.output_nelem == OUTPUTS, 'Unexpected local model')
  return spec, jits, Tensor, make_input_queues


def local_replay(parent, raw, layout, transforms, batch, sync=None):
  spec, jits, Tensor, make_input_queues = local_policy(parent)
  from openpilot.selfdrive.modeld.compile_modeld import POLICY_INPUTS, WARP_INPUTS
  if sync is not None:
    with sync:
      args, inputs, warm_ns = warm_qcom(spec, jits, Tensor, make_input_queues, POLICY_INPUTS)
      sync.send_bytes(b'ready')
      deadline = time.monotonic()+390
      while not sync.poll(.05):
        guard_offroad()
        require(time.monotonic() < deadline, 'Shadow start deadline')
      require(sync.recv_bytes(8) == b'start', 'Unexpected shadow request')
      receipt = repeat_policy(batch, spec, jits, args, inputs, Tensor)
      sync.send_bytes(json.dumps(dict(receipt, warm_ns=warm_ns)).encode())
    return
  queues, inputs = make_input_queues(spec.input_shapes, 4, device='QCOM')
  args = {k: queues[k] for k in POLICY_INPUTS}
  warp_args = {k: queues[k] for k in WARP_INPUTS}
  replay_local_frames(raw, layout, transforms, batch, spec, jits, args, warp_args, inputs, Tensor)


def policy_step(warped, spec, jits, args, inputs):
  output, = jits['run_policy'](**args, warped=warped)
  values = output.numpy()
  require(values.shape == (1, OUTPUTS) and values.dtype == np.float32 and np.isfinite(values).all(), 'Bad local output')
  inputs['prev_feat'][:] = values[0, spec.output_slices['hidden_state']]
  return values[0]


def warm_qcom(spec, jits, tensor, make_input_queues, policy_inputs):
  """Pay first-use costs before readiness and discard all warm-up history."""
  def new_history():
    queues, inputs = make_input_queues(spec.input_shapes, 4, device='QCOM')
    return {k: queues[k] for k in policy_inputs}, inputs
  guard_offroad()
  start = time.perf_counter_ns()
  blank = tensor(np.zeros(spec.warped_shape, np.uint8), device='QCOM').realize()
  policy_step(blank, spec, jits, *new_history())
  warm_ns = time.perf_counter_ns()-start
  # The warm-up must never supply feedback to frame zero.
  args, inputs = new_history()
  guard_offroad()
  return args, inputs, warm_ns


def bench_qcom_worker(parent, slot, pipe):
  """Detached synthetic Bulk trial only. The child cannot submit a USB request."""
  spec, jits, Tensor, make_input_queues = local_policy(parent)
  from openpilot.selfdrive.modeld.compile_modeld import POLICY_INPUTS
  args, inputs, warm_ns = warm_qcom(spec, jits, Tensor, make_input_queues, POLICY_INPUTS)
  with pipe:
    pipe.send_bytes(struct.pack('<Q', warm_ns))
    bench_qcom_loop(slot, pipe, spec, jits, args, inputs, Tensor)


def bench_qcom_loop(slot, pipe, spec, jits, args, inputs, tensor):
  pixels = np.frombuffer(slot, np.uint8, PIXELS).reshape(spec.warped_shape)
  output = np.frombuffer(slot, '<f4', OUTPUTS, offset=level5.RAW_SIZE)
  idle = time.monotonic()+1600
  for i in range(9001):
    while not pipe.poll(.1):
      guard_offroad()
      memory_floor(512)
      require(time.monotonic() < idle, 'QCOM request deadline')
    request = pipe.recv_bytes(84)
    guard_offroad()
    memory_floor(512)
    # The recurrent state comes from this QCOM process. Never substitute Jetson feedback.
    control = level5.usb_controls(i, inputs['prev_feat'].reshape(-1))
    require(request == struct.pack('<I', i)+level5.bridge_state(control)[:80], f'QCOM input drift at {i}')
    inputs['desire'][:] = control[:8]
    inputs['traffic_convention'][:] = control[8:10]
    inputs['action_t'][:] = control[10:12]
    started = time.perf_counter_ns()
    warped = tensor(pixels.copy(), device='QCOM').realize()
    output[:] = policy_step(warped, spec, jits, args, inputs)
    finished = time.perf_counter_ns()
    guard_offroad()
    pipe.send_bytes(struct.pack('<IQQ', i, started, finished))
    idle = time.monotonic()+1


class BulkShadow:
  """One synthetic input slot. Both outputs must finish inside the same Bulk frame budget."""
  def __init__(self, slot, pipe, stats):
    self.slot, self.pipe, self.stats = memoryview(slot).cast('B'), pipe, stats
    require(len(self.slot) == level5.RAW_SIZE+4*OUTPUTS and PIXELS == level5.IMAGE_SIZE, 'Invalid QCOM slot')
    self.inputs = None
    self.pending = None
    self.prepared = None
    stats.update(frames=0, overlaps=0, different_values=0, peak_policy_ns=0, peak_wait_ns=0)

  def prepare(self, planes):
    require(self.inputs is None, 'QCOM slot already bound')
    self.inputs = level5.BulkInputs(planes, shared=self.slot[:level5.RAW_SIZE])

  def stage_image(self, i):
    require(self.inputs is not None and self.pending is None and self.prepared is None and
            0 < i < 9001 and i == self.stats['frames'], 'Invalid QCOM fixture order')
    self.inputs.fill_image(i)
    self.prepared = i

  def submit(self, i, hidden, until):
    require(self.inputs is not None and self.pending is None and self.prepared in (None, i)
            and i == self.stats['frames'] and 0 <= i < 9001,
            'Invalid QCOM dispatch')
    # Finalise after the sender guard. The worker writes only past the wire
    # packet. Never reuse it until both the Bulk reply and QCOM receipt match.
    level5.bulk_remaining(until)
    image, packet = self.inputs.fill(i, hidden, prepared=self.prepared is not None)
    self.prepared = None
    sent = time.perf_counter_ns()
    level5.bulk_remaining(until)
    self.pending = i, sent, until
    try:
      self.pipe.send_bytes(struct.pack('<I', i)+bytes(packet[PIXELS:PIXELS+80]))
    except (EOFError, OSError) as exc:
      raise ValueError(f'QCOM worker unavailable at {i}') from exc
    return image, packet

  def compare(self, values, timing):
    i, sent, until = self.pending
    entered, _, received = timing[:3]
    waiting = time.perf_counter_ns()
    require(self.pipe.poll(level5.bulk_remaining(until)), f'QCOM reply timeout at {i}')
    try:
      data = self.pipe.recv_bytes(20)
    except (EOFError, OSError) as exc:
      raise ValueError(f'QCOM worker disconnected at {i}') from exc
    require(len(data) == 20, 'Incomplete QCOM receipt')
    frame, started, finished = struct.unpack('<IQQ', data)
    now = time.perf_counter_ns()
    require(i == frame and sent <= started < finished <= now < until and sent <= entered < received <= waiting,
            f'Invalid QCOM receipt at {i}')
    local = np.frombuffer(self.slot, '<u4', OUTPUTS, offset=level5.RAW_SIZE)
    require(values.shape == (OUTPUTS,) and values.dtype == np.float32 and np.isfinite(values).all(), 'Invalid Bulk output')
    changed = int(np.count_nonzero(local != values.view(np.uint32)))
    stats = self.stats
    stats['different_values'] += changed
    stats['frames'] += 1
    stats['overlaps'] += int(started < received and finished > entered)
    if stats['overlaps'] != stats['frames']:
      stats.setdefault('first_serial_frame', i)
    stats['peak_policy_ns'] = max(stats['peak_policy_ns'], finished-started)
    stats['peak_wait_ns'] = max(stats['peak_wait_ns'], now-waiting)
    require(not changed, f'QCOM and verified Bulk output differ at {i} ({changed} values)')
    self.pending = None


@contextmanager
def bench_qcom(stats):
  from openpilot.common.params import Params
  guard_offroad()
  probe.require_usb_route('usb0')
  require(not Params().get_bool('NexoJetsonUsb'), 'Local model required')
  ctx = multiprocessing.get_context('spawn')
  with shadow_lock():
    slot = ram_buffer(ctx, level5.RAW_SIZE+4*OUTPUTS)
    parent, worker = ctx.Pipe()
    with parent, worker:
      child = ctx.Process(target=bench_qcom_worker, args=(os.getpid(), slot, worker))
      child.start()
      worker.close()
      try:
        deadline = time.monotonic()+60
        while not parent.poll(.05):
          guard_offroad()
          memory_floor(512)
          require(time.monotonic() < deadline, 'QCOM startup deadline')
        ready = parent.recv_bytes(8)
        require(len(ready) == 8, 'Invalid QCOM startup')
        stats['warmup_ns'], = struct.unpack('<Q', ready)
        guard_offroad()
        yield BulkShadow(slot, parent, stats)
        if stats['frames'] == 9001:
          child.join(2)
          require(child.exitcode == 0, 'QCOM worker shutdown failed')
          guard_offroad()
          require(sha256_file(NATIVE_MODEL)[0] == level5.MODEL, 'Native model changed')
          stats['clean_exit'] = True
      finally:
        if child.is_alive():
          child.kill()
        child.join()
        child.close()
        np.frombuffer(slot, np.uint8).fill(0)


def repeat_policy(batch, spec, jits, args, inputs, tensor):
  # A fresh QCOM process with its own queues. The first pass is only a comparator.
  view = memoryview(batch).toreadonly()
  images = np.frombuffer(view, np.uint8, COUNT*PIXELS).reshape(COUNT, *spec.warped_shape)
  expected = np.frombuffer(view, '<f4', COUNT*OUTPUTS, offset=COUNT*PIXELS).reshape(COUNT, OUTPUTS)
  inputs['traffic_convention'][:] = [1, 0]
  completed, mismatches = [], 0
  outputs = hashlib.sha256()
  for image, target in zip(images, expected, strict=True):
    guard_offroad()
    warped = tensor(image.copy(), device='QCOM').realize()
    actual = policy_step(warped, spec, jits, args, inputs)
    completed.append(time.monotonic_ns())
    outputs.update(actual.astype('<f4', copy=False).tobytes())
    mismatches += int(np.count_nonzero(actual.view(np.uint32) != target.view(np.uint32)))
  guard_offroad()
  return dict(completed=completed, different_values=mismatches, output_sha256=outputs.hexdigest())


def replay_local_frames(raw, layout, transforms, batch, spec, jits, args, warp_args, inputs, tensor):
  inputs['tfm'][:] = transforms[0]
  inputs['big_tfm'][:] = transforms[1]
  width, height, size, cameras = layout
  frames = np.frombuffer(raw, np.uint8).reshape(COUNT, cameras, size)
  warp = jits[width, height]
  inputs['traffic_convention'][:] = [1, 0]
  images = np.frombuffer(batch, np.uint8, COUNT*PIXELS).reshape(COUNT, *spec.warped_shape)
  results = np.frombuffer(batch, '<f4', COUNT*OUTPUTS, offset=COUNT*PIXELS).reshape(COUNT, OUTPUTS)
  for pair_frames, image, dst in zip(frames, images, results, strict=True):
    guard_offroad()
    main, extra = (tensor(pair_frames[j].copy(), device='QCOM').realize() for j in (0, -1))
    warped = warp(**warp_args, frame=main, big_frame=extra)
    pixels = warped.numpy()
    require(pixels.dtype == np.uint8 and pixels.shape == spec.warped_shape, 'Invalid native warp')
    image[:] = pixels
    dst[:] = policy_step(warped, spec, jits, args, inputs)
  guard_offroad()


def check_stopped(sm):
  guard_offroad()
  sm.update(0)
  now = time.monotonic_ns()
  require(all(sm.valid[k] and 0 <= now-sm.logMonoTime[k] <= 2_000_000_000 for k in ('managerState', 'deviceState', 'pandaStates'))
          and model_state(sm, False), 'Ignition, modeld or shutdown evidence changed')


def local_checked(ctx, raw, layout, transforms, batch, check):
  check()
  memory_floor(1024)
  child = ctx.Process(target=local_replay, args=(os.getpid(), raw, layout, transforms, batch))
  deadline = time.monotonic()+60
  child.start()
  try:
    while child.is_alive():
      check()
      memory_floor(512)
      require(time.monotonic() < deadline, 'Local policy deadline')
      child.join(.05)
    require(child.exitcode == 0, 'Local QCOM replay failed')
    guard_offroad()
  finally:
    if child.is_alive():
      child.kill()
    child.join()
    child.close()


def upload(fd, data, guard, *, stats=None):
  end = time.monotonic()+18
  view = memoryview(data).cast('B')
  require(len(view) > 0, 'Empty camera upload')
  os.set_blocking(fd, False)
  offset = 0
  if stats is not None:
    stats.update(polls=0, not_writable=0, writes=0, bytes=0, max_poll_ns=0, max_guard_ns=0, max_write_ns=0)
  while offset < len(view):
    remaining = end - time.monotonic()
    require(remaining > 0, 'Upload deadline')
    # Keep sampling the local model even when SSH backpressure fills the pipe.
    # This is a poll slice, never a new transfer budget.
    before = time.monotonic_ns() if stats is not None else None
    # On FE an SSH pipe poll requested for 12 ms returned at 30.887 ms.
    # Keep the same deadline, isolate wake-up overrun from a slow write.
    interval = min(.006 if stats is not None else .012, remaining)
    writable = select.select([], [fd], [], interval)[1]
    if stats is not None:
      ready = time.monotonic_ns()
      stats['polls'] += 1
      stats['not_writable'] += not writable
      if ready-before > stats['max_poll_ns']:
        stats.update(max_poll_ns=ready-before, slow_poll_budget_ns=round(interval*1e9),
                     slow_poll_excess_ns=max(0, ready-before-round(interval*1e9)), slow_poll_writable=bool(writable))
    # A blocked pipe may become writable after ignition returns or the deadline passes.
    guard()
    if stats is not None:
      stats['max_guard_ns'] = max(stats['max_guard_ns'], time.monotonic_ns()-ready)
    require(time.monotonic() < end, 'Upload deadline')
    if writable:
      try:
        started = time.monotonic_ns()
        n = os.write(fd, view[offset:offset+65536])
      except BlockingIOError:
        continue
      require(n > 0, 'Stopped camera transfer')
      offset += n
      if stats is not None:
        stats['writes'] += 1
        stats['bytes'] = offset
        stats['max_write_ns'] = max(stats['max_write_ns'], time.monotonic_ns()-started)
  guard()
  require(time.monotonic() < end, 'Late camera transfer')
  return started


def parallel_report(peer, sync, check, last_write_ns):
  # One ordered byte per completed hybrid frame, followed by the original SSH JSON.
  # Measure both streams on Comma's monotonic clock. Do not subtract device clocks.
  end = time.monotonic()+330
  local_end = end
  markers, payload = [], bytearray()
  while True:
    check()
    require(time.monotonic() < end, 'Parked report deadline')
    require(time.monotonic() < local_end or sync.poll(0), 'Parallel QCOM deadline')
    if not select.select([peer.stdout], [], [], .05)[0]:
      continue
    chunk = os.read(peer.stdout.fileno(), 65536)
    if not chunk:
      break
    now = time.monotonic_ns()
    while not payload and chunk and chunk[0] != ord('{'):
      require(len(markers) < COUNT and chunk[0] == len(markers)+1, 'Invalid hybrid progress')
      markers.append(now)
      if len(markers) == 1:
        local_end = min(end, time.monotonic()+60)
        sync.send_bytes(b'start')
      chunk = chunk[1:]
    payload.extend(chunk)
    require(len(payload) <= 512*1024, 'Oversized parked report')
  require(peer.wait(timeout=1) == 0, 'Jetson observation failed')
  row = json.loads(payload)
  if row.get('status') == 'aborted':
    raise RuntimeError(f"Jetson {row.get('phase')}: {str(row.get('error'))[:180]}")
  require(len(markers) == COUNT, 'Missing hybrid progress')
  while not sync.poll(.05):
    check()
    require(time.monotonic() < local_end, 'Parallel replay deadline')
  local = json.loads(sync.recv_bytes(2048))
  stamps, changed = local['completed'], local['different_values']
  require(len(stamps) == COUNT and all(type(t) is int for t in stamps) and stamps[-1]-markers[0] < 60_000_000_000
          and all(a < b for a, b in zip([markers[0], *stamps], [*stamps, time.monotonic_ns()], strict=True))
          and type(changed) is int and 0 <= changed <= COUNT*OUTPUTS, 'Invalid local replay receipt')
  require(valid_digest(local.get('output_sha256')) and type(local.get('warm_ns')) is int and 0 < local['warm_ns'] < 60_000_000_000,
          'Missing QCOM output or warm-up receipt')
  # The last write begins before the Jetson has the complete batch. Bound the
  # overlap using durations as well, so a buffered final marker cannot grant it.
  elapsed = row.get('receive_to_end_ns')
  require(type(elapsed) is int and 0 < elapsed <= 330_000_000_000 and 0 < last_write_ns < markers[0],
          'Missing hybrid duration')
  return row, dict(scope='offroad_qcom_and_hybrid_receipts', local_frames=len(stamps), hybrid_frames=len(markers),
                   warm_ms=round(local['warm_ns']/1e6, 3), output_sha256=local['output_sha256'],
                   different_values=changed, local_completions_during_replies=sum(
                     t < markers[-1] and t-last_write_ns < elapsed for t in stamps),
                   first_local_from_write_ms=round((stamps[0]-last_write_ns)/1e6, 3),
                   jetson_receive_to_end_ms=round(elapsed/1e6, 3),
                   reply_span_ms=round((markers[-1]-markers[0])/1e6, 3))


def remote(batch, digest, ctx, check_link):
  guard_offroad()
  probe.require_usb_route('usb0')
  source = replay_source(digest)
  command = probe.ssh_command(None) + [str(level5.ROOT/'venv/bin/python') + ' -I -B -c ' + shlex.quote(source)]
  check_link()
  memory_floor(1024)
  sync, worker = ctx.Pipe()
  child = ctx.Process(target=local_replay, args=(os.getpid(), None, None, None, batch, worker))
  def check():
    check_link()
    memory_floor(512)
    require(child.exitcode in (None, 0), 'Parallel QCOM worker failed')
  with sync, worker:
    child.start()
    worker.close()
    try:
      deadline = time.monotonic()+60
      while not sync.poll(.05):
        check()
        require(time.monotonic() < deadline, 'Parallel QCOM startup deadline')
      require(sync.recv_bytes(8) == b'ready', 'Parallel QCOM not ready')
      require(time.monotonic() < deadline, 'Parallel QCOM startup deadline')
      check()
      print('콤마4 병행 추론 예열 완료. Jetson 수신 준비를 확인합니다.', file=sys.stderr, flush=True)
      with probe.child(command) as peer:
        # Poll through SSH startup as well. The installed probe still checks the exact greeting.
        deadline = time.monotonic()+25
        while not select.select([peer.stdout], [], [], .05)[0]:
          check()
          require(time.monotonic() < deadline, 'Jetson readiness deadline')
        probe.read_peer(peer, ready=True, timeout=deadline-time.monotonic())
        require(time.monotonic() < deadline, 'Jetson readiness deadline')
        probe.require_usb_route('usb0')
        check_link(force=True)
        last_write_ns = upload(peer.stdin.fileno(), batch, check)
        print('24프레임 전송 완료. 원본 비교와 격리 복귀 7종을 확인하는 동안 차량 전원을 꺼 둔 채 기다려 주세요.',
              file=sys.stderr, flush=True)
        result = parallel_report(peer, sync, check, last_write_ns)
      child.join(2)
      require(child.exitcode == 0, 'Parallel QCOM did not exit cleanly')
    finally:
      if child.is_alive():
        child.kill()
      child.join()
      child.close()
  guard_offroad()
  probe.require_usb_route('usb0')
  return result


def capture_once_or_resubscribe(params, sm, ctx, trace):
  try:
    return capture(params, sm, ctx, trace), sm
  except MissingModelOutputs:
    # The only retry is before setup, never after opening VisionIPC or
    # observing a vehicle, timing, calibration status or control failure.
    require(trace['stage'] == 'startup', 'Unexpected camera retry')
    parked(params, sm, 30, trace, admission=True)
    trace['first_startup'] = trace.pop('startup')
    if 'last_issue' in trace:
      trace['first_startup']['last_issue'] = trace.pop('last_issue')
    trace['resubscribed'] = True
    print('자체 모델 출력이 수신되지 않아 검사 도구만 한 번 다시 연결합니다. P단을 유지해 주세요.', file=sys.stderr, flush=True)
  # Begin a completely fresh park proof. No frame, timestamp or eligibility
  # from the abandoned subscriber can authorise capture or Offroad replay.
  sm = park_observer()
  return capture(params, sm, ctx, trace), sm


def ncm_baseline():
  no_external()
  before = level5.home_ncm_snapshot()
  require(before['carrier'] is True and before['port7000_listeners'] and before['usb0_ifindex'] > 0, 'NCM and port 7000 required')
  probe.require_usb_route('usb0')
  return before


def display_reply(since):
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator
  # A newly written status file can still describe a stale peer.
  display = indicator._read(indicator.DISPLAY_STATUS, time.monotonic())
  if (not indicator._display_live(display, time.monotonic()) or display.get('inference_enabled') is not False
      or display['last_peer_rx_mono'] <= since):
    return None
  peer = display.get('peer')
  return peer if isinstance(peer, dict) else {}


def check_link_only(report, params, sm):
  """No VisionIPC, frame buffers, SSH, model execution or uploads."""
  before = ncm_baseline()
  report.update(phase='park_proof', park_trace={})
  prepare_park(params, sm, report['park_trace'])
  verify_shutdown_link(report, params, sm, before, link_only=True)
  report.update(phase='complete', status='offroad_link_observed')


def verify_peers(peers, trace):
  """Legacy HUDs may omit identity. Check available evidence without logging identifiers."""
  ids = [i for item in peers if isinstance(i := item.get('jetson_boot_id'), str) and i]
  stamps = [t for item in peers if type(t := item.get('jetson_state_mono')) in (int, float) and math.isfinite(t)]
  same_boot = len(set(ids)) <= 1
  advanced = all(a < b for a, b in pairwise(stamps))
  trace['same_jetson_boot'] = same_boot if not same_boot or len(ids) == len(peers) else None
  trace['peer_clock_advanced'] = advanced if not advanced or len(stamps) == len(peers) else None
  require(same_boot, 'Jetson boot changed during shutdown')
  require(advanced, 'Jetson display state did not advance')


def verify_shutdown_link(report, params, sm, before, *, link_only):
  """Use the same physical transition for the link check and the optional replay."""
  trace = report['shutdown_trace'] = {}
  index = before['usb0_ifindex']
  shutdown_link(trace, index)
  initial = display_reply(0)
  trace['display_before'] = initial is not None
  require(trace['display_before'], 'No fresh Jetson Display Only reply before shutdown')
  report['phase'] = 'wait_offroad'
  try:
    wait_offroad(params, sm, trace, index, link_only=link_only)
  except TimeoutError:
    if trace.get('timed_out'):
      keep = level5.home_preservation(before, level5.home_ncm_snapshot())
      trace['timeout_ncm'] = dict(same_usb0=keep['same_usb0'], same_listener=keep['same_listener'])
    raise
  report['phase'] = 'offroad_link'
  print('Offroad 전환을 확인했습니다. 5초간 USB 연결과 Jetson 새 응답 2회를 확인합니다.', file=sys.stderr, flush=True)
  start = time.monotonic()
  since = start
  trace['offroad_replies_ms'] = []
  peers = [initial]
  for window in range(2):
    while True:
      shutdown_link(trace, index)
      check_stopped(sm)
      check_panda_source(sm['pandaStates'], trace)
      remaining = since + 2.5 - time.monotonic()
      if remaining <= 0:
        break
      time.sleep(min(.2, remaining))
    peer = display_reply(since)
    since = time.monotonic()  # The second observation must contain a later receive timestamp.
    trace['fresh_display_reply'] = peer is not None
    keep = level5.home_preservation(before, level5.home_ncm_snapshot())
    trace.update(same_usb0=keep['same_usb0'], same_listener=keep['same_listener'])
    require(keep['same_usb0'] and keep['same_listener'], 'NCM or 7000 listener changed')
    require(peer is not None, 'No fresh Jetson Display Only reply after Offroad')
    trace['offroad_replies_ms'].append(round((since-start)*1000, 3))
    peers.append(peer)
    verify_peers(peers, trace)
    print(f'Offroad 상태에서 Jetson 새 응답 {window+1}/2회 확인', file=sys.stderr, flush=True)
  probe.require_usb_route('usb0')
  shutdown_link(trace, index)
  check_stopped(sm)
  check_panda_source(sm['pandaStates'], trace)
  report['offroad_link_observed'] = True


def replay_guard(report, sm, before):
  """Keep checking the source and NCM while local inference and the SSH peer are busy."""
  trace = report['shutdown_trace']
  stats = report['replay_monitor'] = dict(usb_checks=0, listener_checks=0)
  next_usb = next_listener = 0
  def check(*, force=False):
    nonlocal next_usb, next_listener
    check_stopped(sm)
    check_panda_source(sm['pandaStates'], trace)
    now = time.monotonic()
    if force or now >= next_usb:
      shutdown_link(trace, before['usb0_ifindex'])
      stats['usb_checks'] += 1
      next_usb = now+.2
    if force or now >= next_listener:
      keep = level5.home_preservation(before, level5.home_ncm_snapshot())
      require(keep['same_usb0'] and keep['same_listener'], 'NCM or 7000 listener changed')
      stats['listener_checks'] += 1
      next_listener = now+1
  return check


def verify_outputs(batch, result, parallel):
  """Verify the Jetson's local copy and the second QCOM run against the actual first pass."""
  outputs = memoryview(batch).cast('B')[COUNT*PIXELS:]
  require(len(outputs) == COUNT*OUTPUTS*4, 'Incomplete local outputs')
  first = hashlib.sha256(outputs).hexdigest()
  require(first == result['outputs_sha256']['comma'], 'Returned local output receipt changed')
  require(valid_digest(parallel.get('output_sha256')) and
          (first == parallel['output_sha256']) == (parallel['different_values'] == 0), 'Inconsistent QCOM repeat receipt')
  return parallel['different_values'] == 0


def verify_parked_recovery(recovery, reference):
  require(level5.verify_recovery(recovery, reference, parked=True) and recovery['before_237ms'],
          'Incomplete isolated recovery')
  require(recovery.get('next_frame_sha256') == hashlib.sha256(reference[2]*7).hexdigest(),
          'Recovery next-frame drift')
  return len(recovery['elapsed_ms'])


def observe(report, batch, ctx, params, sm):
  before = ncm_baseline()
  report['phase'] = 'parked_capture'
  report['capture_trace'] = {}
  (report['capture'], raw, layout, transforms), sm = capture_once_or_resubscribe(params, sm, ctx, report['capture_trace'])
  try:
    report['phase'] = 'pre_shutdown_link'
    verify_shutdown_link(report, params, sm, before, link_only=False)
    report['phase'] = 'local_replay'
    print('Offroad가 확인됐습니다. 콤마4 자체 모델을 분리 실행합니다.', file=sys.stderr, flush=True)
    check_link = replay_guard(report, sm, before)
    local_checked(ctx, raw, layout, transforms, batch, check_link)
  finally:
    np.frombuffer(raw, np.uint8).fill(0)
    del raw
  digest = hashlib.sha256(batch).hexdigest()
  report['phase'] = 'pre_upload'
  check_link(force=True)
  report['phase'] = 'jetson_replay'
  print('기존 USB NCM 연결로 Jetson 원본 CPU와 혼합 추론을 비교합니다.', file=sys.stderr, flush=True)
  result, parallel = remote(batch, digest, ctx, check_link)
  check_link()
  require(hashlib.sha256(batch).hexdigest() == digest, 'Local replay input changed')
  exact = validate_result(result, digest)
  report.update(comparisons=result['comparisons'], diagnostic_cpu_with_comma_history=result['diagnostic_cpu_with_comma_history'],
                gpu_frames=result['gpu_frames'], fixed_exact=result['fixed_exact'],
                screen_exact=result['screen_exact'], parallel=parallel, recovery=result['recovery'])
  exact = verify_outputs(batch, result, parallel) and exact
  report['comparison_exact'] = exact
  report['values_per_comparison'] = COUNT*OUTPUTS
  report['phase'] = 'final_checks'
  require(sha256_file(NATIVE_MODEL)[0] == level5.MODEL, 'Native model changed')
  check_link(force=True)
  report['ncm_boundaries_verified'] = True
  if exact:
    report['phase'] = 'isolated_recovery'
    local = np.frombuffer(batch, '<f4', 4*OUTPUTS, offset=COUNT*PIXELS).reshape(4, OUTPUTS)
    reference = [row.astype('<f2').tobytes() for row in local]
    report['verified_recovery_cases'] = verify_parked_recovery(result['recovery'], reference)
    report['isolated_recovery_verified'] = True
    report['phase'] = 'parallel_replay'
    require(parallel['local_completions_during_replies'] > 0, 'No observed parallel replay window')
    report['parallel_replay_observed'] = True
  guard_offroad()
  report.update(phase='complete', status='parked_replay_exact' if exact else 'accuracy_rejected', exact=exact)


def confirm_shutdown_ready():
  """Operator readiness only. Never use terminal input as evidence of ignition or Park."""
  print('현장에서 시동과 ACC를 모두 끌 수 있을 때만 시작하세요. 지금은 시동을 켜 두세요.',
        '종료 안내가 나오면 직접 차량 전원을 끌 준비가 되셨을 때 60초 안에 READY를 입력하고 Enter를 눌러 주세요.',
        '그 외 입력은 검사를 취소합니다.', sep='\n', file=sys.stderr, flush=True)
  require(sys.stdin.isatty(), 'Interactive terminal required')
  end = time.monotonic()+60
  require(select.select([sys.stdin], [], [], 60)[0] and sys.stdin.readline(16).strip() == 'READY'
          and time.monotonic() < end, 'Shutdown readiness not confirmed')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-fe-no-research', required=True, action='store_true')
  parser.add_argument('--guide-shutdown', action='store_true', help='Confirm readiness at the terminal before starting the parked check')
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument('--allow-offroad-camera-replay-to-jetson', action='store_true')
  mode.add_argument('--check-offroad-link-only', action='store_true', help='Check shutdown and the existing link without camera capture or replay')
  args = parser.parse_args()
  report = dict(status='aborted', phase='preflight', exact=False, offroad_link_observed=False,
                model_sha256=level5.MODEL, absolute_limit=level5.LIMIT,
                transport='ssh_over_usb_ncm', policy='neutral_lhd_reset', bulk_measured=False, live_inference_measured=False,
                physical_hud_verified=False, vehicle_fallback_verified=False, vehicle_data_published=False,
                isolated_recovery_verified=False, parallel_replay_observed=False,
                driving_approved=False, production_cache_published=False)
  if args.check_offroad_link_only:
    report.update(link_only=True, transport='passive_ncm', policy=None, camera_frames=0)
  try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.nice(5)
    with shadow_lock():
      if args.guide_shutdown:
        report['phase'] = 'operator_ready'
        confirm_shutdown_ready()
        report['phase'] = 'preflight'
      from openpilot.common.params import Params
      print('현장에서 P단과 주차 브레이크를 유지해 주세요. 차량 전원은 종료 안내가 나올 때까지 켜 두세요.',
            file=sys.stderr, flush=True)
      if args.check_offroad_link_only:
        check_link_only(report, Params(), park_observer())
      else:
        ctx = multiprocessing.get_context('spawn')
        batch = ram_buffer(ctx, BATCH)
        try:
          observe(report, batch, ctx, Params(), park_observer())
        finally:
          np.frombuffer(batch, np.uint8).fill(0)
  except (Exception, KeyboardInterrupt) as exc:
    report.update(status='aborted', exact=False, error=level5.failure(exc, report['phase'])['error'])
    if report['phase'] == 'operator_ready':
      print('준비 확인을 마치지 않아 촬영과 전송 없이 종료했습니다.', file=sys.stderr, flush=True)
    if report['phase'] == 'wait_offroad' and report['shutdown_trace'].get('timed_out'):
      report['error'] = 'Offroad timeout: ' + report['shutdown_trace']['stage']
      if report['shutdown_trace']['stage'] == 'ignition_line':
        print('90초 동안 시동선 해제를 확인하지 못했습니다. 영상 재생과 전송은 진행하지 않았습니다.',
              '이미 ACC까지 끄셨다면 반복 검사 전에 하네스와 전원 구성을 점검해 주세요.', file=sys.stderr, flush=True)
  if report['status'] == 'parked_replay_exact':
    print('Offroad·USB 확인, 24프레임 출력 일치, 병행 재생 및 격리 장애 복귀 7종 통과. 주행용 외장 추론은 비활성 상태입니다.',
          file=sys.stderr, flush=True)
  print(json.dumps(report, indent=2, allow_nan=False))
  return 0 if report['exact'] or (args.check_offroad_link_only and report['status'] == 'offroad_link_observed') else 1


if __name__ == '__main__':
  sys.exit(main())
