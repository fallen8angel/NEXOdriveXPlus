"""NEXO FE parked observation, then isolated Offroad replay. No vehicle publishers or service changes."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import inspect
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import select
import shlex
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
MARKER = Path('/data/nexo_jetlink_enabled')


class ParkedReplay:
  """Sent as source only to the authenticated Jetson. No device writes or live model clients."""
  def __init__(self, digest):
    self.digest = digest

  def receive(self):
    # Consume exactly one bounded batch before the supervisor reserves stdin for disconnect detection.
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    self.data = bytearray(BATCH)
    offset = 0
    end = time.monotonic() + 20
    os.write(1, b'ready\n')
    while offset < BATCH:
      left = end - time.monotonic()
      require(left > 0 and select.select([0], [], [], left)[0], 'Camera transfer timeout')
      chunk = os.read(0, min(65536, BATCH-offset))
      require(chunk, 'Truncated camera transfer')
      self.data[offset:offset+len(chunk)] = chunk
      offset += len(chunk)
    require(time.monotonic() < end and hashlib.sha256(self.data).hexdigest() == self.digest, 'Camera transfer mismatch')

  def reference(self, spec, run, reset, controls):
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
    reset()
    return self.frames, self.sequence(spec, run, controls)

  def sequence(self, spec, run, controls, *, local_feedback=False):
    import numpy as np
    hidden = np.zeros(512, np.float32)
    rows = []
    for i, frame in enumerate(self.frames):
      if controls is None:
        packed = np.zeros(524, np.float32)
        packed[8] = 1  # Zero desire and action time, left-hand drive, no vehicle commands.
        packed[12:] = hidden
      else:
        packed = controls(i, hidden)
      image = np.frombuffer(frame, np.uint8).reshape(spec.warped_shape)
      out = run(image, packed)
      require(out.shape == (OUTPUTS,) and out.dtype == np.float16 and np.isfinite(out).all(), 'Invalid replay output')
      rows.append(out.copy())
      previous = self.local[i] if local_feedback else rows[-1]
      hidden = previous[spec.output_slices['hidden_state']]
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

  def measure(self, spec, run, gpu, screen):
    import numpy as np
    require(screen['selected'] == 'arm_chain' and screen['fixed_exact'] == screen['photo_exact'] == COUNT,
            'Incomplete candidate screening')
    actual = self.sequence(spec, run, None)
    require(len(gpu.times) == gpu.middle.frames == len(gpu.bundle.times) == len(gpu.policy.times) == COUNT,
            'Incomplete hybrid replay')
    require(hashlib.sha256(self.data).hexdigest() == self.digest, 'Replay input changed')
    values = np.stack(actual)
    original = np.stack(self.expected)
    comparison = dict(hybrid_vs_cpu=self.difference(values, original, spec),
                      comma_vs_cpu=self.difference(self.local, original.astype(np.float32), spec),
                      comma_vs_hybrid=self.difference(self.local, values.astype(np.float32), spec))
    diagnostic = None if self.conditioned is None else self.difference(self.local, np.stack(self.conditioned).astype(np.float32), spec)
    return dict(status='parked_replayed', frames=COUNT, batch_sha256=self.digest, fixed_exact=screen['fixed_exact'],
                screen_exact=screen['photo_exact'], comparisons=comparison, gpu_frames=len(gpu.times),
                diagnostic_cpu_with_comma_history=diagnostic)


def replay_source(digest):
  require(len(digest) == 64 and bytes.fromhex(digest).hex() == digest, 'Invalid batch hash')
  code = level5.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True, bundle=True, middle=True, fused=True)
  code += f'\nCOUNT, PIXELS, OUTPUTS, BATCH = {COUNT}, {PIXELS}, {OUTPUTS}, {BATCH}\n'
  code += inspect.getsource(ParkedReplay)
  code += f'\nPARKED_REPLAY = ParkedReplay({digest!r})\nhost_main(NATIVE_USB)\n'
  return level5.bundle_source(code)


def validate_result(row, digest):
  if row.get('status') == 'aborted':
    raise RuntimeError(f"Jetson {row.get('phase')}: {str(row.get('error'))[:180]}")
  require(row.get('status') == 'parked_replayed' and row.get('batch_sha256') == digest and
          all(type(row.get(k)) is int and row[k] == COUNT for k in ('frames', 'gpu_frames', 'fixed_exact', 'screen_exact')),
          'Unverified replay receipt')
  require(set(row['comparisons']) == {'hybrid_vs_cpu', 'comma_vs_cpu', 'comma_vs_hybrid'}, 'Incomplete comparisons')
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


def ram_buffer(ctx, size):
  # Python can fall back to /tmp for a large multiprocessing arena. Never put camera data there.
  space = os.statvfs('/dev/shm')
  require(0 < size <= 256 << 20 and space.f_bavail * space.f_frsize >= size + (64 << 20), 'Camera RAM reserve')
  memory_floor(1024 + (size >> 20))
  raw = ctx.RawArray('B', size)
  arena = raw._wrapper._state[0][0]
  require(os.fstat(arena.fd).st_dev == os.stat('/dev/shm').st_dev, 'Shared memory unavailable')
  return raw


def model_state(sm, running):
  processes = [proc for proc in sm['managerState'].processes if proc.name == 'modeld']
  pandas = sm['pandaStates']
  return (len(pandas) > 0 and all(str(ps.pandaType) != 'unknown' and ps.controlsAllowed is False for ps in pandas)
          and any(ps.ignitionLine or ps.ignitionCan for ps in pandas) is running
          and len(processes) == 1 and processes[0].running is running and processes[0].shouldBeRunning is running
          and sm['deviceState'].started is running)


def fresh(sm, now):
  for k in SERVICES:
    limit = {'liveCalibration': 1., 'deviceState': 2., 'managerState': 2., 'pandaStates': .5}.get(k, .20)
    require(sm.seen[k] and sm.valid[k] and sm.logMonoTime[k] > 0 and 0 <= now - sm.recv_time[k] <= limit
            and 0 <= now - sm.logMonoTime[k] * 1e-9 <= limit, f'Stale or invalid {k}')
  require(model_state(sm, True), 'Expected ignition, local modeld and inactive Panda controls')
  cs, sd, controls = (sm[k] for k in park.SERVICES)
  reason = park._evaluate_park(cs, sd, controls)
  require(reason is None, reason)
  cc = sm['carControl']
  require(cs.canValid is True and sd.active is False and cc.enabled is False and cc.latActive is False
          and cc.longActive is False, 'CAN, steering or braking guard')
  require(str(sm['liveCalibration'].calStatus) == 'calibrated', 'Calibration required')


def no_external():
  try:
    os.lstat(MARKER)
  except FileNotFoundError:
    pass
  else:
    raise ValueError('External AI marker present')
  require(os.getenv('SIMULATION', '0') == '0' and os.getenv('REPLAY', '0') == '0', 'External AI or replay active')


def parked(params, sm, wait=0):
  no_external()
  require(params.get_bool('IsOnroad') and not params.get_bool('IsOffroad') and
          not params.get_bool('NexoJetsonUsb'), 'Expected parked onroad NEXO with local model')
  sm.update(wait)
  fresh(sm, time.monotonic())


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


def pair(streams, check):
  def read(client):
    check()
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


def collect(streams, layout, check, raw):
  previous = [None, None]
  start = time.monotonic()
  images = np.frombuffer(raw, np.uint8).reshape(COUNT, layout[3], layout[2])
  for i, dst in enumerate(images):
    views = pair(streams, check)
    check()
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
      dst[j] = np.frombuffer(buf.data, np.uint8)
      require(buf.frame_id == fid, 'Camera buffer changed during copy')
    check()
    require(time.monotonic()-start < 3, 'Capture deadline')
  require(all(any(not np.array_equal(img, view[0]) for img in view[1:]) for view in images.swapaxes(0, 1)),
          'Frozen road image')
  return dict(frames=COUNT, elapsed_s=round(time.monotonic()-start, 4), wide=streams[0][0] is not streams[1][0])


def capture(params, sm, ctx):
  from openpilot.tools.jetson.state import read_fresh, RUNTIME
  vehicle(params)
  allowed, reason = park.live_park_proof()
  require(allowed, reason)
  # Require a complete second sample window in our own subscriber after the initial proof.
  until = time.monotonic()+4
  while not all(sm.seen[k] for k in SERVICES):
    require(time.monotonic() < until, 'Missing vehicle or camera messages')
    sm.update(50)
  parked(params, sm)
  streams = connect_cameras(params)
  transforms = geometry(params, sm, streams)
  layout = camera_layout(streams)
  raw = ram_buffer(ctx, COUNT*layout[3]*layout[2])
  start = time.monotonic()
  last_model = sm['modelV2'].frameId
  while time.monotonic()-start < park.STABLE_PARK_S:
    parked(params, sm, 30)
  require(sm['modelV2'].frameId > last_model, 'Local model is not advancing')
  def hud():
    status = read_fresh(RUNTIME/'ncm-display.json', age=2)
    return bool(status and status.get('state') == 'connected' and status.get('hello_complete') is True
                and status.get('inference_enabled') is False)
  hud_before = hud()
  # Drop any frame queued during admission. Never use a VisionIPC buffer after a later recv.
  pair(streams, lambda: parked(params, sm))
  first_model = sm['modelV2'].frameId
  try:
    record = collect(streams, layout, lambda: parked(params, sm), raw)
    parked(params, sm)
    vehicle(params)
    advance = sm['modelV2'].frameId - first_model
    require(0 < advance <= COUNT+5, 'Local model continuity lost')
    record.update(local_model_advance=advance, hud_connected_before=hud_before, hud_connected_after=hud())
    return record, raw, layout, transforms
  except BaseException:
    np.frombuffer(raw, np.uint8).fill(0)
    raise


def guard_offroad():
  no_external()
  probe.guard()


def wait_offroad(params, sm):
  print('도로 영상 입력 24개를 메모리에 확보했습니다. 안전하게 주차한 상태에서 차량 시동을 꺼 주세요. 기어는 P단을 유지해 주세요.',
        file=sys.stderr, flush=True)
  end = time.monotonic()+90
  transition = None
  while time.monotonic() < end:
    no_external()
    sm.update(30)
    off = params.get_bool('IsOffroad') and not params.get_bool('IsOnroad')
    require(transition is None or off, 'Offroad lost during shutdown')
    # CAN may stop before hardwared publishes Offroad. A stale sample never grants permission.
    if sm.updated['carState'] and sm.valid['carState']:
      cs = sm['carState']
      require(str(cs.gearShifter) == 'park' and cs.standstill and math.isfinite(cs.vEgo) and abs(cs.vEgo) <= .05
              and not cs.gasPressed, 'Park lost before Offroad')
    require(not (sm['carControl'].enabled or sm['carControl'].latActive or sm['carControl'].longActive
                 or sm['selfdriveState'].active or sm['selfdriveState'].enabled or sm['controlsState'].deprecated.enabled),
            'Control active before Offroad')
    if off:
      guard_offroad()
      # manager writes the params before ensure_running stops modeld. Wait for new
      # evidence from all three publishers, including when CAN has already gone quiet.
      now = time.monotonic_ns()
      if transition is None:
        transition = now
      if all(sm.valid[k] and transition < sm.logMonoTime[k] <= now and now-sm.logMonoTime[k] <= 1_000_000_000
             for k in ('managerState', 'deviceState', 'pandaStates')) and model_state(sm, False):
        guard_offroad()
        return
  raise TimeoutError('Offroad, ignition or modeld shutdown timeout')


def local_replay(parent, raw, layout, transforms, batch):
  """Run the installed local policy only in a short-lived, supervised Offroad process."""
  import ctypes
  import signal
  require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == parent, 'Parent guard')
  guard_offroad()
  from types import SimpleNamespace
  from openpilot.common.file_chunker import open_file_chunked
  from openpilot.selfdrive.modeld.compile_modeld import make_input_queues, POLICY_INPUTS, WARP_INPUTS
  from openpilot.selfdrive.modeld.helpers import get_tg_input_devices, load_oob, modeld_pkl_path
  from openpilot.selfdrive.modeld.jetlink.spec import native_spec
  from tinygrad import Device, Tensor
  devices = get_tg_input_devices('openpilot.selfdrive.modeld.modeld', False)
  require(Device.DEFAULT == 'QCOM' and devices['WARP_DEV'] == devices['QUEUE_DEV'] == 'QCOM', 'Local QCOM required')
  require(sha256_file(NATIVE_MODEL)[0] == level5.MODEL, 'Changed local ONNX')
  guard_offroad()
  jits = load_oob(open_file_chunked(modeld_pkl_path(False)))
  meta = jits['metadata']
  spec = native_spec(SimpleNamespace(input_shapes=meta['input_shapes'], output_slices=meta['output_slices'], frame_skip=4))
  require(spec.sha256 == level5.MODEL and spec.output_nelem == OUTPUTS, 'Unexpected local model')
  queues, inputs = make_input_queues(spec.input_shapes, 4, device='QCOM')
  args = {k: queues[k] for k in POLICY_INPUTS}
  warp_args = {k: queues[k] for k in WARP_INPUTS}
  replay_local_frames(raw, layout, transforms, batch, spec, jits, args, warp_args, inputs, Tensor)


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
    output, = jits['run_policy'](**args, warped=warped)
    values = output.numpy()
    require(values.shape == (1, OUTPUTS) and values.dtype == np.float32 and np.isfinite(values).all(), 'Bad local output')
    dst[:] = values[0]
    inputs['prev_feat'][:] = dst[spec.output_slices['hidden_state']]
  guard_offroad()


def check_stopped(sm):
  guard_offroad()
  sm.update(0)
  now = time.monotonic_ns()
  require(all(sm.valid[k] and 0 <= now-sm.logMonoTime[k] <= 2_000_000_000 for k in ('managerState', 'deviceState', 'pandaStates'))
          and model_state(sm, False), 'Ignition, modeld or shutdown evidence changed')


def local_checked(ctx, raw, layout, transforms, batch, sm):
  check_stopped(sm)
  memory_floor(1024)
  child = ctx.Process(target=local_replay, args=(os.getpid(), raw, layout, transforms, batch))
  deadline = time.monotonic()+60
  child.start()
  try:
    while child.is_alive():
      check_stopped(sm)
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


def upload(fd, data, guard):
  end = time.monotonic()+18
  view = memoryview(data).cast('B')
  os.set_blocking(fd, False)
  offset = 0
  while offset < len(view):
    guard()
    require(time.monotonic() < end, 'Upload deadline')
    if select.select([], [fd], [], .05)[1]:
      try:
        n = os.write(fd, view[offset:offset+65536])
      except BlockingIOError:
        continue
      require(n > 0, 'Stopped camera transfer')
      offset += n
  guard()
  require(time.monotonic() < end, 'Late camera transfer')


def remote(batch, digest):
  guard_offroad()
  probe.require_usb_route('usb0')
  source = replay_source(digest)
  command = probe.ssh_command(None) + [str(level5.ROOT/'venv/bin/python') + ' -I -B -c ' + shlex.quote(source)]
  guard_offroad()
  with probe.child(command) as peer:
    probe.read_peer(peer, ready=True, timeout=25)
    probe.require_usb_route('usb0')
    upload(peer.stdin.fileno(), batch, guard_offroad)
    result = probe.read_peer(peer, timeout=330)
  guard_offroad()
  probe.require_usb_route('usb0')
  return result


def observe(report, batch, ctx, params, sm):
  no_external()
  before = level5.home_ncm_snapshot()
  require(before['carrier'] is True and before['port7000_listeners'], 'NCM and port 7000 required')
  probe.require_usb_route('usb0')
  report['phase'] = 'parked_capture'
  report['capture'], raw, layout, transforms = capture(params, sm, ctx)
  try:
    report['phase'] = 'wait_offroad'
    wait_offroad(params, sm)
    report['phase'] = 'local_replay'
    print('Offroad가 확인됐습니다. 콤마4 자체 모델을 분리 실행합니다.', file=sys.stderr, flush=True)
    local_checked(ctx, raw, layout, transforms, batch, sm)
  finally:
    np.frombuffer(raw, np.uint8).fill(0)
    del raw
  digest = hashlib.sha256(batch).hexdigest()
  report['phase'] = 'jetson_replay'
  print('기존 USB NCM 연결로 Jetson 원본 CPU와 혼합 추론을 비교합니다.', file=sys.stderr, flush=True)
  check_stopped(sm)
  result = remote(batch, digest)
  check_stopped(sm)
  exact = validate_result(result, digest)
  report.update(comparisons=result['comparisons'], diagnostic_cpu_with_comma_history=result['diagnostic_cpu_with_comma_history'],
                gpu_frames=result['gpu_frames'], fixed_exact=result['fixed_exact'],
                screen_exact=result['screen_exact'])
  report['phase'] = 'final_checks'
  guard_offroad()
  keep = level5.home_preservation(before, level5.home_ncm_snapshot())
  require(keep['same_usb0'] and keep['same_listener'], 'NCM or 7000 listener changed')
  require(sha256_file(NATIVE_MODEL)[0] == level5.MODEL, 'Native model changed')
  guard_offroad()
  report.update(status='parked_replay_exact' if exact else 'accuracy_rejected', exact=exact, ncm_boundaries_verified=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-fe-no-research', required=True, action='store_true')
  parser.add_argument('--allow-offroad-camera-replay-to-jetson', required=True, action='store_true')
  parser.parse_args()
  report = dict(status='aborted', phase='preflight', exact=False, model_sha256=level5.MODEL, absolute_limit=level5.LIMIT,
                transport='ssh_over_usb_ncm', policy='neutral_lhd_reset', bulk_measured=False, live_inference_measured=False,
                physical_hud_verified=False, vehicle_fallback_verified=False, vehicle_data_published=False,
                driving_approved=False, production_cache_published=False)
  try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.nice(5)
    with open(Path('/dev/shm')/'nexo-fe-parked-shadow.lock', 'a', opener=lambda path, flags:
              os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)) as lock:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      ctx = multiprocessing.get_context('spawn')
      batch = ram_buffer(ctx, BATCH)
      try:
        from openpilot.cereal import messaging
        from openpilot.common.params import Params
        observe(report, batch, ctx, Params(), messaging.SubMaster(list(SERVICES), poll='carState'))
      finally:
        np.frombuffer(batch, np.uint8).fill(0)
  except (Exception, KeyboardInterrupt) as exc:
    report.update(status='aborted', exact=False, error=level5.failure(exc, report['phase'])['error'])
  print(json.dumps(report, indent=2, allow_nan=False))
  return 0 if report['exact'] else 1


if __name__ == '__main__':
  sys.exit(main())
