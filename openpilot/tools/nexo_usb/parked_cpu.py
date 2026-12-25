"""FE ignition-on diagnostic. The installed driving model keeps sole ownership of QCOM and all vehicle outputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, ExitStack
from functools import cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import select
import shlex
import sys
import time

import numpy as np

if __package__:
  from . import parked_shadow as p
else:
  import parked_shadow as p

v, probe, require = p.level5, p.probe, p.require
COUNT, PIXELS, OUTPUTS = p.COUNT, p.PIXELS, p.OUTPUTS
BATCH = COUNT * PIXELS
ROW_BYTES = 2 * COUNT * OUTPUTS
ParkedReplay = p.ParkedReplay
ROOT, MODEL, IMAGES, RESIDENT_MIN = v.ROOT, v.MODEL, v.IMAGES, v.RESIDENT_MIN
snapshot, BoundCPU, usb_runner, panel_recovery = v.snapshot, v.BoundCPU, v.usb_runner, v.panel_recovery
HudWindow, bulk_host = v.HudWindow, v.bulk_host
usb_receive, usb_send = v.usb_receive, v.usb_send
bulk_target = v.bulk_target
FE_IDS = (0x04d8, 0x1234)
take_research_lock, usb_interface, cpu_references = v.take_research_lock, v.usb_interface, v.cpu_references
STREAMS = ('roadCameraState', 'wideRoadCameraState', 'modelV2')


def warp_indices(width, height, matrix):
  """CPU gather matching compile_modeld.make_frame_prepare's NV12 layout, including padded UV rows."""
  from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
  stride, rows, _, size = get_nv12_info(width, height)
  def plane(scale):
    y, x = np.indices((256//scale, 512//scale), dtype=np.float32)
    m = matrix if scale == 1 else matrix * np.array([[1, 1, .5], [1, 1, .5], [2, 2, 1]], np.float32)
    # Mirror the original Tinygrad CPU kernel's float32 fused multiply-add
    # and shared reciprocal. Direct division changes near-half-pixel samples.
    with np.errstate(all='raise'):
      x64 = x.astype(np.float64)
      a, b, z = ((i*x64 + j*y).astype(np.float32) + k for i, j, k in m)
      inv = np.reciprocal(z)
      ix, iy = np.rint(a*inv), np.rint(b*inv)
    require(np.isfinite(ix).all() and np.isfinite(iy).all(), 'Invalid camera projection')
    return (iy.clip(0, height//scale-1).astype(np.intp)*stride + ix.clip(0, width//scale-1).astype(np.intp)*scale)
  y, uv = plane(1), plane(2) + rows*stride
  idx = np.stack((y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2], uv, uv+1))
  require(idx.min() >= 0 and idx.max() < size, 'NV12 index outside camera buffer')
  return idx


def projection_indices(layout, transforms, check):
  w, h, _, streams = layout
  require(streams == len(transforms) == 2, 'Both road cameras required')
  maps = []
  for matrix in transforms:
    check()
    maps.append(warp_indices(w, h, matrix).reshape(PIXELS//2))
  check()
  return maps


def comparison_binding(reference, original, cpus):
  """Never tune the reference. Only replace its session after all baseline rows have been copied."""
  if cpus > 1:
    return BoundCPU(reference.session)
  require(cpus == 1, 'No CPU available')
  import onnxruntime as ort
  reference.close()
  require(reference.session is None, 'Original CPU session still in use')
  require(hashlib.sha256(original.read_bytes()).hexdigest() == MODEL, 'Model changed before CPU binding')
  opts = ort.SessionOptions()
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  # With a single available CPU even a sleeping second ORT worker competes
  # with its caller. The full two-thread reference above remains untouched.
  opts.intra_op_num_threads, opts.inter_op_num_threads = 1, 1
  opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
  session = ort.InferenceSession(str(original), sess_options=opts, providers=['CPUExecutionProvider'])
  effective = session.get_session_options()
  require(session.get_providers() == ['CPUExecutionProvider'] and [v.name for v in session.get_outputs()] == ['outputs']
          and effective.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
          and (effective.intra_op_num_threads, effective.inter_op_num_threads) == (1, 1)
          and effective.get_session_config_entry('session.intra_op.allow_spinning') == '0', 'Unexpected parked CPU session')
  return BoundCPU(session)


def panel_window(hud, *, cover_end=False):
  end = hud.end
  # The vehicle service publishes at most twice a second. Seek a closing
  # snapshot under the existing park supervisor, never extrapolate a count.
  while cover_end and not hud.faults and hud.last and hud.last[0] < end and time.monotonic()-end < .65:
    time.sleep(.05)
    hud.observe()
  row = hud.result()
  row.update(first_age_s=hud.start-hud.first[0] if hud.first else None,
             last_age_s=hud.end-hud.last[0] if hud.last else None,
             measured_s=end-hud.start, end_covered=bool(hud.last and hud.last[0] >= end))
  return row


def bulk_replay(replay, spec, run, progress):
  """One fresh authenticated challenge, then 24 independent USB requests with the original recurrent order."""
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  key = replay.bulk_key
  require(len(key) == 32, 'Missing Bulk session key')
  with bulk_host(FE_IDS) as link:
    require(link.interface == 3, 'Unexpected AI interface')
    def request(index, size):
      # The parent renews park independently. A missing or stale grant kills this child.
      require(os.write(progress, b'B') == 1, 'Bulk progress failed')
      packet = usb_receive(link, key, Msg.INFER_REQ, index, size, timeout=.15)
      require(len(packet) == size, 'Short Bulk input')
      return packet
    nonce = request(0, 32)
    usb_send(link, key, Msg.INFER_RESP, 0, hashlib.sha256(nonce).digest(), timeout=.05)
    hud = HudWindow()
    count = 0
    run.reset()
    hud.observe()
    def step(image, controls):
      nonlocal count
      count += 1
      raw = request(count, PIXELS)
      require(raw == replay.frames[count-1], 'Different Bulk input')
      output = run(np.frombuffer(raw, np.uint8).reshape(spec.warped_shape), controls)
      require(output.tobytes() == replay.expected[count-1].tobytes(), 'Different Bulk output')
      usb_send(link, key, Msg.INFER_RESP, count, output.tobytes(), timeout=.05)
      if count % 4 == 0:
        hud.observe()
      return output
    replay.sequence(spec, step, None)
    require(count == COUNT, 'Incomplete Bulk replay')
    return panel_window(hud, cover_end=True)


def cpu_compare(replay, spec, reference, original_path, progress, final_gate):
  """Compare the original CPU path against independent native UINT8 rings and bound buffers."""
  import numpy as np
  from types import SimpleNamespace
  from jetlink.queues import PolicyQueues
  require(spec.warped_shape == (2, 6, 128, 256) and len(replay.data) == BATCH, 'Unexpected parked inputs')
  require(reference.names == ['outputs'] and not reference.fp16_images, 'Expected native UINT8 image bindings')
  replay.frames = [memoryview(replay.data)[i*PIXELS:(i+1)*PIXELS].toreadonly() for i in range(COUNT)]
  queue = PolicyQueues(spec)
  def baseline(image, controls):
    feeds = queue.step(image, controls)
    for name in IMAGES:
      feeds[name] = feeds[name].astype(np.uint8)
    return snapshot(reference.run(feeds))
  provider = reference.session.get_providers()
  replay.expected = replay.sequence(spec, baseline, None)
  require(len(replay.expected) == COUNT, 'Incomplete original CPU baseline')
  cpus = len(os.sched_getaffinity(0))
  bound = comparison_binding(reference, original_path, cpus)
  threads = bound.session.get_session_options().intra_op_num_threads
  require(threads == min(cpus, 2), 'Unexpected CPU binding thread count')
  steps = 0
  timings = []
  hud = HudWindow()
  def with_binding(feeds):
    nonlocal steps
    steps += 1
    if steps == COUNT:
      # Guarantee that the Comma saw progress while one inference was
      # still outstanding, even if SSH buffered all previous progress.
      require(os.read(final_gate, 1) == b'G', 'Missing live final frame grant')
    # The second step of each reset / fault / follow-up triple recomputes
    # the affected frame. Process time includes all ORT worker threads.
    if COUNT < steps <= COUNT+21 and (steps-COUNT) % 3 == 2:
      start, cpu = time.monotonic_ns(), time.process_time_ns()
      output = bound.run(feeds)[0]
      timings.append(dict(wall_ms=round((time.monotonic_ns()-start)/1e6, 3),
                          process_cpu_ms=round((time.process_time_ns()-cpu)/1e6, 3)))
      return {'outputs': output}
    value = bound.run(feeds)[0]
    if steps < COUNT and steps % 4 == 0:
      hud.observe()
    return {'outputs': value}
  run = usb_runner(spec, SimpleNamespace(run=with_binding), None, 'native2', resettable=True)
  hud.observe()
  actual = replay.sequence(spec, run, None, progress_fd=progress)
  hud.observe()
  cpu_panel = panel_window(hud, cover_end=True)
  original, observed = np.stack(replay.expected), np.stack(actual)
  recovery = None
  if original.tobytes() == observed.tobytes():
    # Only after exact equivalence, reuse the native buffers, never the
    # outputs. Each fault starts with empty rings and a new seed inference.
    recovery = replay.exercise(spec, run, run.reset, panel_recovery)
    require(steps == COUNT + 7*3, 'Missing bound CPU recovery steps')
    recovery.update(input_path='verified_native_uint8_bound', fresh_steps=steps-COUNT,
                    binding_cpus=cpus, binding_threads=threads, binding_spin_disabled=cpus == 1,
                    available_cpus=len(os.sched_getaffinity(0)), inference_ms=dict(zip(recovery['elapsed_ms'], timings, strict=True)))
  require(hashlib.sha256(replay.data).hexdigest() == replay.digest, 'Modified input batch')
  payload = original.tobytes() + observed.tobytes()
  receipt = dict(model=spec.sha256, input_sha256=replay.digest, output_sha256=hashlib.sha256(payload).hexdigest(),
                 provider=provider, recovery=recovery, panel_window=cpu_panel)
  if getattr(replay, 'bulk_key', None):
    replay.bulk_run = run
  return payload + json.dumps(receipt, allow_nan=False).encode()


def cpu_child(release, replay, progress, final_gate):
  from openpilot.tools.jetson import engine_candidates, prepare_engine, onnx_contract
  from jetlink.spec import spec_from_onnx
  original = release / prepare_engine.MODEL
  onnx_contract.inspect_model(original, MODEL)
  spec = spec_from_onnx(str(original), frame_skip=4)
  require(spec.sha256 == MODEL and spec.to_dict() == engine_candidates.read_json(release/'NEXO_RUNTIME.json')['model'],
          'Original NEXO contract mismatch')
  with ExitStack() as stack:
    ref, = cpu_references(stack, original, None, {})
    result = cpu_compare(replay, spec, ref, original, progress, final_gate)
    require(hashlib.sha256(original.read_bytes()).hexdigest() == MODEL, 'Model changed during comparison')
    if getattr(replay, 'bulk_key', None):
      # Never open an AI endpoint until Comma has independently checked the
      # whole CPU receipt, including the actual FP16 rows and recovery evidence.
      pending = memoryview(len(result).to_bytes(4, 'little')+result)
      while pending:
        pending = pending[os.write(progress, pending):]
      require(os.read(final_gate, 1) == b'V', 'CPU receipt not verified')
      hud = bulk_replay(replay, spec, replay.bulk_run, progress)
      require(hashlib.sha256(original.read_bytes()).hexdigest() == MODEL, 'Model changed during Bulk replay')
      return json.dumps(hud, allow_nan=False).encode()
    return result


def renew(sequence, done):
  # One outstanding challenge. No stored grants can keep the worker alive on a broken link.
  deadline = time.monotonic()+.15
  token = sequence.to_bytes(4, 'little')
  os.write(1, b'P'+token+bytes([done]))
  answer = bytearray()
  while len(answer) < 4:
    left = deadline-time.monotonic()
    require(left > 0 and select.select([0], [], [], left)[0], 'Park proof timed out')
    chunk = os.read(0, 4-len(answer))
    require(chunk, 'Park monitor disconnected')
    answer.extend(chunk)
  require(answer == token, 'Park proof token mismatch')
  require(time.monotonic() < deadline, 'Park proof expired after read')


def supervised(release, replay, supervisor, check):
  """Keep the TTL independent of ORT, including imports, socket delays and cooldown."""
  import signal
  check()
  renew(0, 0)
  parent = os.getpid()
  r, w = os.pipe()
  gate, grant = os.pipe()
  pid = os.fork()
  if pid == 0:
    try:
      os.close(r)
      os.close(grant)
      supervisor.child_session(parent)
      with open(os.devnull, 'rb') as empty:
        os.dup2(empty.fileno(), 0)
      os.dup2(2, 1)
      result = memoryview(cpu_child(release, replay, w, gate))
      while result:
        result = result[os.write(w, result):]
    except BaseException as exc:
      os.write(2, ('CPU reference stopped: '+type(exc).__name__+'\n').encode())
      os._exit(1)
    os._exit(0)
  os.close(w)
  os.close(gate)
  granted = False
  data = bytearray()
  markers = bytes(range(1, COUNT+1))
  bulk = bool(getattr(replay, 'bulk_key', None))
  verified = False
  deadline, seq, status = time.monotonic()+60, 0, None
  try:
    while True:
      check()
      require(time.monotonic() < deadline, 'Parked worker deadline')
      seq += 1
      progress = min(len(markers), len(data))
      require(data[:progress] == markers[:progress], 'Unexpected progress sequence')
      renew(seq, progress)
      require(time.monotonic() < deadline, 'Parked worker deadline')
      if not granted and len(data) == COUNT-1:
        require(data == bytes(range(1, COUNT)), 'Unexpected progress sequence')
        require(os.write(grant, b'G') == 1, 'Final grant failed')
        granted = True
      if bulk and not verified and len(data) >= COUNT+4:
        size = int.from_bytes(data[COUNT:COUNT+4], 'little')
        require(2*ROW_BYTES < size <= 2*ROW_BYTES+8192 and len(data) <= COUNT+4+size, 'Invalid CPU receipt size')
        if len(data) == COUNT+4+size:
          # Each SSH segment fits PIPE_BUF. A stalled reader cannot delay
          # disconnect detection through a large blocking stdout write.
          for offset in range(COUNT+4, len(data), 4000):
            check()
            part = data[offset:offset+4000]
            header = b'C'+size.to_bytes(4, 'little')+len(part).to_bytes(2, 'little')
            require(time.monotonic() < deadline and select.select([], [1], [], 0)[1]
                    and os.write(1, header+part) == len(header)+len(part), 'CPU receipt relay stalled')
            seq += 1
            renew(seq, COUNT)
          del data[COUNT:]
          check()
          require(time.monotonic() < deadline and os.write(grant, b'V') == 1, 'Missing Bulk grant')
          verified = True
          markers += b'B'*(COUNT+1)
      if select.select([r], [], [], .04)[0]:
        part = os.read(r, 65536)
        if not part:
          break
        data.extend(part)
        limit = 8192 if verified else 2*ROW_BYTES+8192+4*bulk
        require(len(data) <= len(markers)+limit, 'Oversized CPU report')
    _, status = os.waitpid(pid, 0)
    require(granted and status == 0 and bulk == verified and data[:len(markers)] == markers
            and len(data) > len(markers)+(0 if bulk else 2*ROW_BYTES),
            'Incomplete CPU comparison')
    check()
    require(time.monotonic() < deadline, 'Parked worker deadline')
    return data[len(markers):]
  finally:
    os.close(r)
    os.close(grant)
    if status is None:
      try:
        os.kill(pid, signal.SIGKILL)
      except ProcessLookupError:
        pass
      os.waitpid(pid, 0)


def bulk_session(iface):
  # Only an existing unprivileged mapping. Never request a privileged fd or attach a driver.
  import importlib.util
  target = bulk_target(Path('/sys/class/net')/iface/'device', FE_IDS)
  bus, address, _, interface, _, _ = target
  require(interface == 3, 'Unexpected AGNOS interface')
  if importlib.util.find_spec('usb1') is None or not os.access(f'/dev/bus/usb/{bus:03}/{address:03}', os.R_OK | os.W_OK):
    os.write(1, b'N')
    return None
  key = os.urandom(32)
  require(os.write(1, b'K'+key) == 33, 'Incomplete private Bulk handshake')
  return key


def cpu_host(digest, bulk=False):
  import shutil
  import stat
  import resource
  import signal
  signal.alarm(100)
  resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
  os.nice(10)
  os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
  require(Path('/etc/nv_tegra_release').is_file(), 'Expected Jetson')
  release = (ROOT/'current').resolve(strict=True)
  sys.path[:0] = [str(release), str(release/'carrot-server/third_party/jetlink')]
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor
  from openpilot.tools.jetson.nexo_n16_upstream_audit import VENDOR, blob_id, read_bounded
  protected_data(ROOT)
  verify_whole_vendor(release)
  for name, blob in (('queues.py', '87095fc02fe557628f18493ac02100295a05e9c2'),
                     ('spec.py', '97e6f48449b34fb8527df20ca5cb4b72f4520221')):
    require(blob_id(read_bounded(release/VENDOR/name)) == blob, 'Unverified Jetlink queue or spec')
  config = ROOT/'updates/nexo-ncm.json'
  original = config.read_bytes()
  setting = json.loads(original)
  require(setting.get('display_only') is True and setting.get('transport') == 'ncm-tcp' and setting.get('model_sha256') == MODEL,
          'Protected Display Only installation required')
  cache = ROOT/'cache'
  require(not cache.is_symlink() and cache.stat().st_dev == ROOT.stat().st_dev, 'Unsafe cache')
  iface = usb_interface()
  def opener(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
  with open(cache/'nexo-engine-preparation.lock', 'rb', opener=opener) as lock:
    require(stat.S_ISREG(os.fstat(lock.fileno()).st_mode), 'Bad research lock')
    take_research_lock(lock)
    def check():
      require(config.read_bytes() == original and (ROOT/'current').resolve(strict=True) == release
              and os.path.samestat(os.fstat(lock.fileno()), os.stat(lock.name, follow_symlinks=False))
              and (Path('/sys/class/net')/iface/'carrier').read_text().strip() == '1', 'Jetson configuration or USB changed')
      require(shutil.disk_usage(ROOT).free >= supervisor.DISK_FLOOR and supervisor.available() >= supervisor.RUNTIME_FLOOR,
              'Jetson headroom lost')
    check()
    require(supervisor.available() >= RESIDENT_MIN and shutil.disk_usage(ROOT).free >= supervisor.DISK_MIN, 'Jetson start reserve')
    replay = ParkedReplay(digest)
    try:
      replay.receive()
      require(usb_interface() == iface and supervisor.available() >= RESIDENT_MIN, 'Jetson entry changed')
      if bulk:
        check()
        replay.bulk_key = bulk_session(iface)
      result = supervised(release, replay, supervisor, check)
      require(usb_interface() == iface, 'Jetson route changed')
      sys.stdout.buffer.write(b'R'+result)
      sys.stdout.buffer.flush()
    finally:
      if hasattr(replay, 'data'):
        replay.data[:] = bytes(BATCH)


def worker_definition(obj):
  if not inspect.isclass(obj):
    return inspect.getsource(obj)
  # Python 3.12 finds a class by parsing the entire module. Both approved
  # classes are top-level with their constructor first. Locate the constructor
  # by its code object, then tokenize just the enclosing class.
  require(obj in (v.BoundCPU, ParkedReplay, HudWindow), 'Unexpected CPU worker class')
  lines, ctor = inspect.findsource(obj.__init__)
  start = lines.index(f'class {obj.__name__}:\n', max(0, ctor-8), ctor)
  block = inspect.getblock(lines[start:])
  require(start+len(block) > ctor, 'Incomplete CPU worker class')
  return ''.join(block)


@cache
def worker_program(bulk=False):
  # No engine candidates, GPU selection, cache builder, control publisher or Offroad override in this entry point.
  source = '''import os, sys, math, time, platform, select, fcntl, json, hashlib
from pathlib import Path
from contextlib import ExitStack, contextmanager
'''
  values = dict(COUNT=COUNT, PIXELS=PIXELS, BATCH=BATCH, OUTPUTS=OUTPUTS, ROW_BYTES=ROW_BYTES,
                MODEL=v.MODEL, IMAGES=v.IMAGES, RESIDENT_MIN=v.RESIDENT_MIN, JETLINK_PANEL=False, HOME_HUD=False)
  source += f'ROOT = Path({str(v.ROOT)!r})\n' + ''.join(f'{k}={value!r}\n' for k, value in values.items())
  source += '\n'.join(worker_definition(f) for f in (
    require, v.take_research_lock, v.usb_interface, v.cpu_references, v.snapshot, v.BoundCPU, v.panel_history, v.usb_runner,
    v.usb_tag, v.usb_send, v.usb_receive, v.bridge_reply, v.bridge_values, v.recovery_step, v.panel_recovery,
    HudWindow, panel_window, ParkedReplay, comparison_binding, cpu_compare, cpu_child, renew, supervised, cpu_host))
  if bulk:
    source += f'\nFE_IDS={FE_IDS!r}\nJETSON_AI_FD=False\nOUTAGE_MS={v.OUTAGE_MS}\n'
    source += '\n'.join(worker_definition(f) for f in (bulk_target, bulk_host, bulk_session, bulk_replay))
  return source


@cache
def packed_program(bulk=False):
  # Only the immutable worker, before opening the cameras. The per-batch
  # digest remains outside the compressed program and is always validated.
  return v.bundle_source(worker_program(True) if bulk else worker_program())


def worker_source(digest, bulk=False):
  require(p.valid_digest(digest), 'Invalid transfer digest')
  if bulk:
    return packed_program(True) + f'\ncpu_host({digest!r}, True)\n'
  return packed_program() + f'\ncpu_host({digest!r})\n'


@contextmanager
def timed_step(report, name):
  started = time.monotonic_ns()
  cpu = time.thread_time_ns()
  try:
    yield
  except BaseException:
    report.setdefault('stopped_at', name)
    raise
  finally:
    report.setdefault('step_ms', {})[name] = round((time.monotonic_ns()-started)/1e6, 3)
    report.setdefault('monitor_cpu_ms', {})[name] = round((time.thread_time_ns()-cpu)/1e6, 3)


@contextmanager
def local_reads():
  # Reuse the SSH configuration reader for the subsequent route checks.
  pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='p24-read')
  try:
    yield pool
  finally:
    # A failed park check must unwind the SSH context immediately. The
    # local ssh -G and ip commands have their own timeouts.
    pool.shutdown(wait=False, cancel_futures=True)


def guarded_read(report, name, check, fn, *args, pool):
  """Only local read-only checks. No camera, SSH session or car state on the helper thread."""
  with timed_step(report, name):
    check()
    future = pool.submit(fn, *args)
    while not wait([future], timeout=.025).done:
      check()
    result = future.result()
    check()
    return result


class StreamWindow:
  """Keep the first wait, gaps between observed messages and silence at the end separate."""
  def __init__(self, report, start):
    self.start, self.report = start, report
    self.last = {}
    self.observed = {}
    for key in STREAMS:
      report[key] = dict(updates=0, first_wait_ms=None, first_valid_ms=None, max_arrival_age_ms=None,
                         max_interval_ms=None, silence_ms=None, max_age_ms=None)

  def sample(self, sm, now, stage):
    self.report['elapsed_ms'] = elapsed = round((now-self.start)*1000, 3)
    for k in STREAMS:
      row = self.report[k]
      if sm.updated[k]:
        if row['first_wait_ms'] is None:
          row['first_wait_ms'] = elapsed
        if sm.logMonoTime[k] < round(self.start*1e9) and k not in self.last:
          # A pending packet may predate the window. It still goes through
          # every admission check but cannot start the new timing series.
          row['queued_before_start'] = True
          continue
        row['updates'] += 1
        if row['first_valid_ms'] is None and sm.valid[k]:
          row['first_valid_ms'] = elapsed
        frame = sm[k]
        sof = getattr(frame, 'timestampSof', None)
        if k in self.last:
          last, previous_id, previous_sof = self.last[k]
          interval = round((now-last)*1000, 3)
          if row['max_interval_ms'] is None or interval > row['max_interval_ms']:
            row.update(max_interval_ms=interval, interval_stage=stage)
          step = frame.frameId-previous_id
          row['max_id_step'] = max(row.get('max_id_step', 0), step)
          # Conflated subscribers cannot attribute skipped IDs to a sensor.
          if step == 1 and previous_sof and sof and sof > previous_sof:
            row['max_adjacent_sof_ms'] = max(row.get('max_adjacent_sof_ms', 0.), round((sof-previous_sof)/1e6, 3))
        if sof and frame.timestampEof >= sof:
          delay = round((sm.logMonoTime[k]-frame.timestampEof)/1e6, 3)
          row['max_eof_to_publish_ms'] = max(row.get('max_eof_to_publish_ms', delay), delay)
        self.last[k] = now, frame.frameId, sof
      if k not in self.last:
        continue
      # logMonoTime belongs to the publisher. A last packet can become
      # stale without another update arriving to close the interval.
      age = round((round(now*1e9)-sm.logMonoTime[k])/1e6, 3)
      row['silence_ms'] = round((now-self.last[k][0])*1000, 3)
      if sm.updated[k] and (row['max_arrival_age_ms'] is None or age > row['max_arrival_age_ms']):
        row['max_arrival_age_ms'] = age
      if row['max_age_ms'] is None or age > row['max_age_ms']:
        row.update(max_age_ms=age, age_stage=stage)

  def discontinuities(self, sm):
    # A conflated subscriber may see a fresh replacement on the very poll
    # that would have exposed an expired packet. Keep both observation clocks.
    issues = {}
    for key in STREAMS:
      prior = self.observed.get(key)
      if not sm.seen[key] or not sm.valid[key] or (prior is not None and not sm.updated[key]):
        continue
      frame = sm[key]
      current = (round(sm.recv_time[key]*1e9), sm.logMonoTime[key], frame.frameId, frame.timestampEof)
      self.observed[key] = current
      if prior is not None:
        rx, pub, step, eof = (a-b for a, b in zip(current, prior, strict=True))
        if rx < 0 or max(rx, pub) > 200_000_000 or min(pub, step, eof) <= 0:
          issues[key] = dict(receive_gap_ns=rx, publish_gap_ns=pub, id_step=step, eof_step_ns=eof)
    return issues


class RoadWatch:
  """Observe only. No camera restart, synthetic traffic or clearing of camera warnings."""
  def __init__(self, sm, report):
    self.sm, self.report = sm, report
    self.stats = report['road_health'] = dict(publishers={}, alerts=[], timing={})
    self.previous = {}
    self.last_poll = None
    self.last_cpu = None
    self.window = None
    self.section = None
    self.camera_meta = {}
    self.pids = None
    self.strict = False

  def __getitem__(self, key):
    return self.sm[key]

  def __getattr__(self, name):
    return getattr(self.sm, name)

  def update(self, wait):
    stage = self.report.get('phase', 'camera_health')
    if stage == 'parked_capture':
      stage = self.report['capture_trace']['stage']
    if stage == 'stable_park':
      self.strict = True
    monitored = self.strict or stage == 'local_prepare'
    # The additional live park proof uses its own subscriber for 0.5 s.
    # Never mix that intentional observation break with the running series.
    section = 'active' if self.strict else {'camera_health': 'baseline', 'local_prepare': 'prepare'}.get(stage, 'setup')
    if self.section != section:
      self.section = section
      self.window = StreamWindow(self.stats.setdefault('windows', {}).setdefault(section, {}), time.monotonic())
    self.sm.update(wait)
    now, cpu = time.monotonic(), time.thread_time_ns()
    p.publisher_sample(self.sm, now, self.stats)
    self.window.sample(self.sm, now, stage)
    breaks = self.window.discontinuities(self.sm) if monitored else {}
    if breaks:
      self.stats.setdefault('first_discontinuity', dict(stage=stage, streams=breaks))
    gap_ns = round(now*1e9)-round(self.last_poll*1e9) if self.last_poll is not None else 0
    gap = round(gap_ns/1e6, 3)
    self.last_poll = now
    polls = self.stats.setdefault('max_poll_gap_ms', {})
    if gap > polls.setdefault(stage, 0.) and self.last_cpu is not None:
      polls[stage] = gap
      self.stats.setdefault('monitor_cpu_at_max_gap_ms', {})[stage] = round((cpu-self.last_cpu)/1e6, 3)
    self.last_cpu = cpu
    invalid = []
    for k in ('roadCameraState', 'wideRoadCameraState'):
      prev = self.camera_meta.get(k)
      if prev:
        prev['poll_gap'] = max(prev['poll_gap'], gap)
      if self.updated[k]:
        frame = self[k]
        row = self.stats['timing'].setdefault(k, dict(max_sof_gap_ms=0., max_publish_age_ms=0., max_sof_to_eof_ms=0.))
        sof, eof = frame.timestampSof, frame.timestampEof
        pub, request = self.logMonoTime[k], getattr(frame, 'requestId', None)
        if prev:
          delta = round((sof-self.previous[k])/1e6, 3)
          if delta > row['max_sof_gap_ms']:
            row['max_sof_gap_ms'] = delta
            row['largest_interval'] = dict(stage=stage, from_id=prev['fid'], to_id=frame.frameId,
                                           requests=[prev['request'], request], max_poll_gap_ms=prev['poll_gap'],
                                           publish_gap_ms=round((pub-prev['pub'])/1e6, 3))
        self.camera_meta[k] = dict(fid=frame.frameId, request=request, pub=pub, poll_gap=0.)
        row['max_publish_age_ms'] = max(row['max_publish_age_ms'], round(now*1000-self.logMonoTime[k]/1e6, 3))
        # EOF is SOF plus sensor readout. camerad reports processingTime separately in seconds.
        row['max_sof_to_eof_ms'] = max(row['max_sof_to_eof_ms'], round((eof-sof)/1e6, 3))
        if hasattr(frame, 'processingTime') and np.isfinite(frame.processingTime):
          row['max_processing_ms'] = max(row.get('max_processing_ms', 0.), round(frame.processingTime*1000, 3))
        if monitored and not (0 < sof <= eof and sof > self.previous.get(k, 0) and 0 <= round(now*1e9)-eof < 200_000_000):
          invalid.append(k)
        self.previous[k] = sof
    if invalid:
      self.stats['invalid_camera_updates'] = invalid
    if self.updated['onroadEvents']:
      for event in self['onroadEvents']:
        name = str(event.name)
        if name in ('cameraMalfunction', 'cameraFrameRate', 'modeldLagging', 'selfdrivedLagging', 'processNotRunning'):
          if name not in self.stats['alerts']:
            self.stats['alerts'].append(name)
            ages = {key: self.stats['publishers'][key].get('age_ms') for key in (*p.FRAME_SERVICES, *p.OBSERVED)}
            self.stats.setdefault('first_alert', dict(stage=stage, name=name, poll_gap_ms=gap, publish_age_ms=ages))
    if self.stats['alerts'] and stage != 'camera_health':
      raise ValueError('Camera/model warning: '+self.stats['alerts'][0])
    if monitored:
      issues = {k: issue for k in STREAMS if (issue := p.message_issue(self.sm, k, now)) is not None}
      if issues:
        # Attribute delay to the actual last frame, not a maximum from another interval.
        for k, issue in issues.items():
          if self.seen[k] and self.valid[k]:
            frame = self[k]
            if 0 < frame.timestampEof <= self.logMonoTime[k]:
              issue.update(last_id=frame.frameId, eof_to_publish_ms=round((self.logMonoTime[k]-frame.timestampEof)/1e6, 3),
                           eof_age_ms=round((round(now*1e9)-frame.timestampEof)/1e6, 3))
        self.stats.setdefault('stale_streams', issues)
      # Even a fresh latest packet cannot establish continuous park across
      # an unobserved interval. Report both cameras before rejecting the poll.
      require(0 <= gap_ns < 200_000_000, 'Park observation gap')
      require(not invalid, 'Invalid or stalled '+', '.join(invalid))
      self.validate(now)
      require(not breaks, 'Stream continuity lost: '+', '.join(breaks))

  def validate(self, now):
    # onroadEvents is emitted once per second or on change without setting
    # Event.valid. It can veto but never authorize the test.
    require(self.seen['onroadEvents'] and 0 <= now-self.logMonoTime['onroadEvents']/1e9 < 2, 'Missing or stale event stream')
    require(not self.stats['alerts'], 'Camera/model warning: '+', '.join(self.stats['alerts']))
    for k in p.OBSERVED:
      require(p.message_issue(self.sm, k, now) is None, 'Missing or stale '+k)
    procs = {proc.name: proc.pid for proc in self['managerState'].processes
             if proc.name in ('camerad', 'modeld', 'calibrationd') and proc.running and proc.shouldBeRunning and proc.pid > 0}
    require(len(procs) == 3 and (self.pids is None or self.pids == procs), 'Camera/model process changed')
    self.pids = procs
    require(str(self['deviceState'].thermalStatus) == 'green', 'Thermal headroom required')

  def admit(self, params):
    p.vehicle(params)
    ok, reason = p.park.live_park_proof()
    require(ok, reason)
    start = time.monotonic()
    while time.monotonic()-start < 3:
      self.update(50)
      if all(self.seen[k] for k in p.park.SERVICES):
        reason = p.park._evaluate_park(*(self[k] for k in p.park.SERVICES))
        require(reason is None, reason)
    for k in ('roadCameraState', 'wideRoadCameraState', 'modelV2'):
      row = self.stats['publishers'][k]
      require(row['valid_updates'] >= 2 and row['last_id'] > row['first_id'], k+' did not advance')
    self.validate(time.monotonic())
    p.parked(params, self)


def read_exact(fd, n, check, deadline):
  result = bytearray()
  while len(result) < n:
    check()
    left = deadline-time.monotonic()
    require(left > 0, 'Jetson response deadline')
    if select.select([fd], [], [], min(.03, left))[0]:
      part = os.read(fd, n-len(result))
      require(part, 'Truncated Jetson response')
      result.extend(part)
  require(time.monotonic() < deadline, 'Expired Jetson response')
  return result


def receipt_fields(pairs):
  fields = dict(pairs)
  require(len(fields) == len(pairs), 'Duplicate CPU receipt field')
  return fields


class BulkTrial:
  """Already mapped, parked CPU replay only. No gadget, driver or engine setup."""
  def __init__(self, report, owner, batch, stack, digest):
    self.row, self.owner, self.batch, self.stack = report['bulk'], owner, batch, stack
    self.digest = digest
    self.next = 0
    self.outputs = hashlib.sha256()

  def confirm_mapping(self):
    require(v.bulk_gadget() == FE_IDS and v.agnos_owner_proof(3) == self.owner, 'Changed parked Bulk mapping')

  def advance(self, index, check, deadline):
    # A repeated SSH grant is a heartbeat only. Never send the same frame twice.
    require(index in (self.next-1, self.next) and 0 <= index <= COUNT, 'Skipped Bulk grant')
    if index < self.next:
      return
    clock = time.perf_counter_ns
    if index == 0:
      self.row.update(status='host_challenge', frames=0, slot_ms=[])
      self.confirm_mapping()
      self.exchange = self.stack.enter_context(v.bulk_io(FE_IDS, self.key))
      nonce = os.urandom(32)
      check()
      require(time.monotonic() < deadline, 'Expired Bulk grant')
      reply = self.exchange(0, nonce, clock()+50_000_000)
      require(reply == hashlib.sha256(nonce).digest(), 'Dedicated Bulk challenge failed')
      self.row['status'] = 'timed_replay'
      self.start = clock()
    else:
      due = self.start+(index-1)*50_000_000
      until = due+50_000_000
      while clock() < due:
        check()
        time.sleep(min(.01, max(0., (due-clock())*1e-9)))
      self.row['attempt'] = index
      self.confirm_mapping()
      check()
      require(time.monotonic() < deadline and clock() < until, 'Missed parked Bulk slot')
      raw = memoryview(self.batch).cast('B')[(index-1)*PIXELS:index*PIXELS]
      try:
        reply = self.exchange(index, raw, until)
      finally:
        self.row['last_stage'] = self.exchange.stage
        self.row['last_elapsed_ms'] = (clock()-due)/1e6
      require(len(reply) == 2*OUTPUTS, 'Invalid parked Bulk output size')
      self.outputs.update(reply)
      finished = clock()
      self.row['slot_ms'].append((finished-due)/1e6)
      require(finished <= until, 'Late parked Bulk output')
      self.row['frames'] = index
    self.next += 1
    check()


def receive(peer, check, sm, report, bulk=None):
  from subprocess import TimeoutExpired
  fd = peer.stdout.fileno()
  deadline = time.monotonic()+65
  seq = done = observed = 0
  # An interrupted challenge stream is diagnostic only, never a verified receipt.
  progress = report['cpu_progress'] = dict(grants_sent=0, last_reported_frames=None)
  first = first_id = None
  seen_gate = False
  if bulk is not None:
    selection = read_exact(fd, 1, check, deadline)
    require(selection in (b'N', b'K'), 'Missing Bulk selection')
    if selection == b'N':
      bulk.row['status'] = 'host_access_or_usb1_missing'
      bulk = None
    else:
      bulk.key = bytes(read_exact(fd, 32, check, deadline))
      bulk.row['status'] = 'host_selected'
  maximum = COUNT if bulk is None else 2*COUNT+1
  stage = 0
  relay, size, receipt = bytearray(), None, None
  while True:
    tag = read_exact(fd, 1, check, deadline)
    relayed = tag == b'C'
    if relayed:
      require(bulk is not None and seen_gate and stage == COUNT and receipt is None, 'Unexpected CPU relay')
      header = read_exact(fd, 6, check, deadline)
      total, n = int.from_bytes(header[:4], 'little'), int.from_bytes(header[4:], 'little')
      require(2*ROW_BYTES < total <= 2*ROW_BYTES+8192 and size in (None, total)
              and n == min(4000, total-len(relay)), 'Malformed CPU relay')
      size = total
      relay.extend(read_exact(fd, n, check, deadline))
      if len(relay) == size:
        result = relay[:2*ROW_BYTES]
        receipt = json.loads(relay[2*ROW_BYTES:], object_pairs_hook=receipt_fields)
        checkpoint = report['cpu_checkpoint'] = dict(cpu_frames=done, parallel_model_frame=observed or None)
        verify(checkpoint, result, receipt, bulk.digest)
        require(receipt.get('bulk_window') is None, 'Premature Bulk evidence')
        checkpoint['cpu_hud'] = hud_writes(receipt['panel_window'])
      tag = read_exact(fd, 1, check, deadline)
      require(tag == b'P', 'Missing relay heartbeat')
    if tag == b'R':
      require(stage == maximum and seen_gate, 'Missing CPU progress')
      if bulk is not None:
        require(bulk.next == COUNT+1, 'Missing Bulk progress')
        bulk.confirm_mapping()
      break
    require(tag == b'P', 'Unknown CPU status')
    challenge = read_exact(fd, 5, check, deadline)
    # The supervisor issues two zero-progress challenges before reading the worker pipe.
    require(challenge[:4] == seq.to_bytes(4, 'little') and stage <= challenge[4] <= maximum
            and (not relayed or challenge[4] == COUNT) and (seq >= 2 or challenge[4] == 0), 'Out of order CPU progress')
    stage = challenge[4]
    require(stage <= COUNT or (receipt is not None and stage-COUNT-1 in (bulk.next-1, bulk.next)),
            'Premature or skipped Bulk grant')
    done = min(COUNT, stage)
    progress['last_reported_frames'] = done
    check()
    # The first grant at 23 releases the last inference. A repeated 23 may
    # arrive after that inference finished, so it cannot establish overlap.
    if 0 < done < COUNT and not seen_gate:
      if first is None:
        first, first_id = time.monotonic_ns(), sm['modelV2'].frameId
      elif sm['modelV2'].frameId > first_id and first < sm['modelV2'].timestampEof <= sm.logMonoTime['modelV2']:
        observed = sm['modelV2'].frameId
      if done == COUNT-1:
        seen_gate = True
    require(time.monotonic() < deadline, 'Jetson response deadline')
    require(os.write(peer.stdin.fileno(), challenge[:4]) == 4, 'Park response write failed')
    seq += 1
    progress['grants_sent'] = seq
    if stage > COUNT:
      report['phase'] = 'parked_bulk_replay'
      bulk.advance(stage-COUNT-1, check, deadline)
  report.update(park_checks=seq, cpu_frames=done, parallel_model_frame=observed or None)
  if bulk is None:
    result = read_exact(fd, 2*ROW_BYTES, check, deadline)
  info = bytearray()
  while True:
    check()
    require(time.monotonic() < deadline, 'CPU receipt deadline')
    if select.select([fd], [], [], .03)[0]:
      data = os.read(fd, 8193)
      if not data:
        break
      info.extend(data)
      require(len(info) <= 8192, 'Oversized receipt')
  # EOF alone does not establish successful worker exit. Keep checking park
  # through shutdown without extending either the receipt or exit budget.
  stop = min(deadline, time.monotonic()+2)
  while True:
    check()
    left = stop-time.monotonic()
    require(left > 0, 'CPU receipt deadline')
    try:
      status = peer.wait(timeout=min(.03, left))
      break
    except TimeoutExpired:
      continue
  check()
  require(time.monotonic() < stop, 'CPU receipt deadline')
  require(status == 0 and info, 'Jetson CPU audit failed')
  parsed = json.loads(info, object_pairs_hook=receipt_fields)
  return result, parsed if bulk is None else dict(receipt, bulk_window=parsed)


def verify_cpu_recovery(row, reference):
  require(isinstance(row, dict) and row.get('input_path') == 'verified_native_uint8_bound'
          and type(row.get('fresh_steps')) is int and row['fresh_steps'] == 7*3, 'Missing bound CPU recovery evidence')
  count = p.verify_parked_recovery(row, reference)
  cpus = row.get('binding_cpus')
  require(type(cpus) is int and cpus > 0 and row.get('binding_spin_disabled') is (cpus == 1)
          and type(row.get('binding_threads')) is int and row['binding_threads'] == min(cpus, 2)
          and cpus == row.get('available_cpus'), 'Inconsistent CPU binding policy')
  timings = row.get('inference_ms')
  require(type(row.get('available_cpus')) is int and row['available_cpus'] > 0
          and isinstance(timings, dict) and timings.keys() == row['elapsed_ms'].keys(), 'Missing CPU recovery timing')
  for case, timing in timings.items():
    # Wall time is rounded to microseconds. CPU time sums all ORT threads.
    require(isinstance(timing, dict) and v.valid_peak(timing.get('process_cpu_ms')) and v.valid_peak(timing.get('wall_ms'))
            and timing['wall_ms'] <= row['recompute_ms'][case]+.001, 'Inconsistent CPU recovery timing')
  require(all(row['quarantine_ms'][k] >= row['deadline_ms'] for k in ('late', 'late237')), 'Premature socket quarantine')
  return count


def hud_writes(row):
  require(isinstance(row, dict)
          and all(type(row.get(k)) is int and 0 <= row[k] < 2**31 for k in ('samples', 'updates', 'faults', 'writes'))
          and row['updates']+row['faults'] <= row['samples'] and isinstance(row.get('reason'), str)
          and bool(row['reason']) == bool(row['faults'])
          and all(v.valid_peak(row.get(k)) for k in ('span_s', 'measured_s', 'observed_s', 'max_deficit_frames', 'worst_interval_mean_ms')),
          'Invalid vehicle HUD counters')
  span = row['span_s']
  fps = row['writes']/span if span else None
  require(fps is None or v.valid_peak(fps), 'Invalid HUD rate')
  covered = (not row['faults'] and row.get('end_covered') is True and row['samples'] >= 7 and row['updates'] >= 3
             and all(v.valid_peak(row.get(k)) and row[k] < 1.25 for k in ('first_age_s', 'last_age_s'))
             and abs(span-row['observed_s']-row['first_age_s']+row['last_age_s']) <= .000002
             and span+.000001 >= row['measured_s'] >= 1. and row['measured_s'] <= row['observed_s']+.000001
             and 0 < row['worst_interval_mean_ms'] <= 100)
  return dict(window=row, fps=round(fps, 4) if fps is not None else None,
              writes_20fps=bool(covered and fps and 20 <= fps <= 21 and row['max_deficit_frames'] <= 1))


def verify(report, result, info, digest):
  from types import SimpleNamespace
  require(info['input_sha256'] == digest and info['model'] == v.MODEL and info['provider'] == ['CPUExecutionProvider']
          and len(result) == 2*ROW_BYTES and info['output_sha256'] == hashlib.sha256(result).hexdigest(), 'CPU receipt mismatch')
  expected, actual = np.frombuffer(result, '<f2').reshape(2, COUNT, OUTPUTS)
  require(np.isfinite(expected).all() and np.isfinite(actual).all(), 'Invalid original inference values')
  comparison = ParkedReplay.difference(actual, expected, SimpleNamespace(output_slices={'hidden_state': slice(1064, 1576)}))
  # Never copy non-finite receipt values into the strict JSON failure report.
  json.dumps(info['recovery'], allow_nan=False)
  report.update(cpu_comparison=comparison, compared_values=expected.size, recovery=info['recovery'])
  require(comparison['different_values'] == 0, 'CPU output drift')
  report['cpu_bit_exact'] = True
  report['verified_recovery_cases'] = verify_cpu_recovery(info['recovery'], [row.tobytes() for row in expected[:4]])
  report['isolated_recovery_verified'] = True
  require(report.get('parallel_model_frame') and report['cpu_frames'] == COUNT, 'No concurrent local model frame observed')
  report['local_model_overlap_observed'] = True


def verify_windows(report, result, info, trial):
  if 'panel_window' in info:
    report['cpu_hud'] = hud_writes(info['panel_window'])
  if trial is None or trial.next == 0:
    require(info.get('bulk_window') is None, 'Unsolicited Bulk window')
    return
  row = trial.row
  require(trial.next == COUNT+1 and row['frames'] == len(row['slot_ms']) == COUNT
          and all(v.valid_peak(t) and 0 < t <= 50 for t in row['slot_ms'])
          and trial.outputs.digest() == hashlib.sha256(result[:ROW_BYTES]).digest(), 'Bulk timing or original output mismatch')
  hud = hud_writes(info['bulk_window'])
  row.update(status='replayed', cpu_replay_20hz=True, bit_exact=True, hud=hud,
             simultaneous_sample=bool(hud['writes_20fps'] and hud['window']['measured_s'] >= (COUNT-1)*.05))


def batch_digest(batch, check):
  view = memoryview(batch).cast('B')
  sha = hashlib.sha256()
  for i in range(0, len(view), 2 << 20):
    sha.update(view[i:i+(2 << 20)])
    check()
  return sha.hexdigest()


def management_selector():
  # probe.ssh_command uses this environment override or management file.
  # Abort on any change during capture. Don't write identifiers to the report.
  try:
    st = Path('/data/carrot/jetson-management.json').stat()
    stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
  except FileNotFoundError:
    stamp = None
  return os.environ.get('NEXO_JETSON_SSH_TARGET'), stamp


def require_advance(sm, check, report):
  """Before launching the remote worker, prove each stream still advances after capture."""
  start = time.monotonic_ns()
  before = {k: (sm[k].frameId, sm[k].timestampEof) for k in STREAMS}
  progress = report['post_capture'] = {}
  while len(progress) < len(before):
    check(10)
    elapsed = time.monotonic_ns()-start
    require(elapsed < 200_000_000, 'No fresh post-capture camera and model progress')
    for k, (fid, eof) in before.items():
      if k not in progress and sm[k].frameId > fid and sm.logMonoTime[k] > start and eof < sm[k].timestampEof <= sm.logMonoTime[k]:
        progress[k] = dict(advance=sm[k].frameId-fid, observed_ms=round(elapsed/1e6, 3))


def task_sample(task):
  """Linux per-task counters only. No scheduler changes, raw process names or camera content."""
  try:
    start = int((task/'stat').read_text().rsplit(')', 1)[1].split()[19])
    running, waiting, _ = map(int, (task/'schedstat').read_text().split())
    return start, running, waiting
  except (OSError, ValueError, IndexError):
    return None


@contextmanager
def preflight_cpu(report, sm):
  # An idle monitor awaiting SSH and a runnable but unscheduled camera are
  # different. Sample at the two boundaries only, never on every park poll.
  tasks = {'monitor': Path('/proc/thread-self')}
  for name in ('camerad', 'modeld'):
    pid = (getattr(sm, 'pids', None) or {}).get(name)
    if pid:
      tasks[name] = Path('/proc')/str(pid)
  start = time.monotonic_ns()
  initial = {name: task_sample(path) for name, path in tasks.items()}
  def launched(peer):
    if getattr(peer, 'pid', None):
      tasks['ssh'] = Path('/proc')/str(peer.pid)
      initial['ssh'] = task_sample(tasks['ssh'])
      report['ssh_launched_ms'] = round((time.monotonic_ns()-start)/1e6, 3)
  try:
    yield launched
  finally:
    rows = report['preflight_cpu'] = {}
    for name, path in tasks.items():
      a, b = initial[name], task_sample(path)
      rows[name] = None
      if a and b and a[0] == b[0] and b[1] >= a[1] and b[2] >= a[2]:
        rows[name] = dict(running_ms=round((b[1]-a[1])/1e6, 3), runqueue_ms=round((b[2]-a[2])/1e6, 3))
    rows['elapsed_ms'] = round((time.monotonic_ns()-start)/1e6, 3)


def display_peer(link):
  """Judge one bounded Display Only record and its last reply at the same instant."""
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator
  from openpilot.tools.jetson.state import decode_json, finite
  stats = link.setdefault('display', dict(checks=0, updated_during_read=0, max_read_ms=0., max_peer_age_ms=0.))
  stats['checks'] += 1
  started = time.monotonic()
  try:
    with indicator.DISPLAY_STATUS.open('rb') as stream:
      record = decode_json(stream.read(65537), 65536)
  except (OSError, ValueError, TypeError, RecursionError, OverflowError) as exc:
    stats['failure'] = dict(reason='unreadable' if isinstance(exc, OSError) else 'invalid_record')
    raise ValueError('Fresh Display Only HELLO required: '+stats['failure']['reason']) from None

  # Carrot jetlink_status._fresh: the writer can replace the file between
  # starting this check and open(). Never use the earlier time for admission.
  now = time.monotonic()
  stats['max_read_ms'] = max(stats['max_read_ms'], round((now-started)*1000, 3))
  def age_ms(stamp):
    try:
      if finite(stamp) and finite(ms := (now-stamp)*1000):
        return round(ms, 3)
    except OverflowError:
      pass
    return None
  updated, received = record.get('updated'), record.get('last_peer_rx_mono')
  status_ms, peer_ms = age_ms(updated), age_ms(received)
  if status_ms is not None and started < updated <= now:
    stats['updated_during_read'] += 1
  reason = None
  if status_ms is None or updated > now:
    reason = 'status_clock'
  elif not indicator._recent(updated, now):
    reason = 'status_expired'
  elif record.get('state') != 'connected':
    reason = 'not_connected'
  elif record.get('hello_complete') is not True:
    reason = 'hello_incomplete'
  elif record.get('inference_enabled') is not False:
    reason = 'not_display_only'
  elif peer_ms is None or received > now:
    reason = 'peer_clock'
  elif not indicator._display_live(record, now) or now-received >= 2:
    reason = 'peer_expired'
  if reason:
    stats['failure'] = dict(reason=reason, status_age_ms=status_ms, peer_age_ms=peer_ms)
    raise ValueError('Fresh Display Only HELLO required: '+reason)
  stats['max_peer_age_ms'] = max(stats['max_peer_age_ms'], peer_ms)
  peer = record.get('peer')
  return peer if isinstance(peer, dict) else {}


@contextmanager
def monitor_cores(report):
  # Narrow only the temporary task before spawning helpers. Do not change
  # camerad (6), modeld (7), realtime policy or the vehicle service cpuset.
  allowed = os.sched_getaffinity(0)
  selected = allowed - {6, 7}
  require(selected, 'No CPU outside camera and model cores')
  report['tool_cores'] = dict(inherited=sorted(allowed), requested=sorted(selected))
  try:
    if selected != allowed:
      os.sched_setaffinity(0, selected)
    actual = os.sched_getaffinity(0)
    report['tool_cores']['active'] = sorted(actual)
    require(actual == selected, 'Unexpected monitor affinity')
    yield
  finally:
    if selected != allowed:
      os.sched_setaffinity(0, allowed)


def parked_mapping(report):
  row = report['bulk'] = dict(status='not_requested', source='parked_camera_replay', simultaneous_sample=False)
  if not report.get('request_bulk'):
    return None
  try:
    ids = v.bulk_gadget()
    if ids is None:
      row['status'] = 'no_dedicated_function'
      return None
    require(ids == FE_IDS, 'Unrecognized USB composite')
    owner = v.agnos_owner_proof(3)
  except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
    row.update(status='mapping_unverified', reason=type(exc).__name__)
    return None
  row['status'] = 'mapped_only'
  return owner


def run(report, params, sm):
  with monitor_cores(report), local_reads() as pool:
    run_session(report, params, sm, pool)


def run_session(report, params, sm, pool):
  report['phase'] = 'camera_health'
  report.update(ssh_started=False, jetson_ready=False, upload_complete=False)
  before = p.ncm_baseline()
  link = report['link'] = {}
  p.shutdown_link(link, before['usb0_ifindex'])
  require(p.sha256_file(p.NATIVE_MODEL)[0] == v.MODEL, 'Local model changed')
  owner = parked_mapping(report)
  # Prepare only the immutable program. No expensive source inspection after capture.
  with timed_step(report, 'worker_program'):
    if owner:
      packed_program(True)
    else:
      packed_program()
  sm.admit(params)
  peers = []
  def check(wait=0):
    p.parked(params, sm, wait)
    p.shutdown_link(link, before['usb0_ifindex'])
    peer = display_peer(link)
    if not peers:
      peers.append(peer)
    p.memory_floor(512)
    return peer
  check()
  # Resolve and pin the management destination for this invocation only.
  # No connection until after capture, renewed progress and a fresh route check.
  report['phase'] = 'local_prepare'
  selector = management_selector()
  def transfer_check(wait=0):
    check(wait)
    require(management_selector() == selector, 'Management target changed')
  args = guarded_read(report, 'ssh_config', transfer_check, probe.ssh_command, None, pool=pool)
  report['phase'] = 'parked_capture'
  ctx = p.multiprocessing.get_context('spawn')
  trace = report['capture_trace'] = {}
  hasher = hashlib.sha256()
  record, batch, _, _ = p.capture(params, sm, ctx, trace, projection=projection_indices, digest=hasher)
  try:
    report['capture'] = record
    require(record['wide'] and record['hud_connected_before'] and record['hud_connected_after']
            and record['frames'] == trace['matched_camera_frames'] == COUNT, 'Incomplete dual-camera capture or HUD link')
    sm.strict = True
    require(len(batch) == BATCH, 'Incomplete projected batch')
    check()
    print('주·광각 24쌍 확보. 시동과 P단을 유지해 주세요. 원본 CPU 비교와 격리 복귀 7종을 검사합니다.', flush=True)
    report['phase'] = 'cpu_preflight'
    with ExitStack() as stack:
      with preflight_cpu(report, sm) as launched:
        with timed_step(report, 'stream_advance'):
          require_advance(sm, transfer_check, report)
        with timed_step(report, 'bind_digest'):
          digest = hasher.hexdigest()
          trial = BulkTrial(report, owner, batch, stack, digest) if owner else None
          source = worker_source(digest, True) if trial else worker_source(digest)
          command = args+[str(v.ROOT/'venv/bin/python')+' -I -B -c '+shlex.quote(source)]
          report['worker_command_bytes'] = len(command[-1].encode())
        guarded_read(report, 'connect_route', transfer_check, probe.require_usb_route, 'usb0', pool=pool)
        with timed_step(report, 'ssh_launch'):
          require(management_selector() == selector, 'Management target changed')
          peer = stack.enter_context(probe.child(command))
          report['ssh_started'] = True
          launched(peer)
          transfer_check()
        with timed_step(report, 'jetson_ready'):
          require(read_exact(peer.stdout.fileno(), 6, transfer_check, time.monotonic()+25) == b'ready\n', 'Jetson not ready')
          report['jetson_ready'] = True
      report['phase'] = 'upload'
      guarded_read(report, 'upload_route', transfer_check, probe.require_usb_route, 'usb0', pool=pool)
      with timed_step(report, 'upload'):
        require(management_selector() == selector, 'Management target changed')
        p.upload(peer.stdin.fileno(), batch, transfer_check)
        report['upload_complete'] = True
      report['phase'] = 'parked_cpu'
      with timed_step(report, 'cpu_and_recovery'):
        if trial:
          result, info = receive(peer, transfer_check, sm, report, trial)
        else:
          result, info = receive(peer, check, sm, report)
    report['phase'] = 'verify'
    require(batch_digest(batch, check) == digest, 'Camera batch changed')
    verify(report, result, info, digest)
    verify_windows(report, result, info, trial)
    report.pop('cpu_checkpoint', None)
  finally:
    np.frombuffer(batch, np.uint8).fill(0)
  report['phase'] = 'final_checks'
  p.vehicle(params)
  require(guarded_read(report, 'final_model', check, p.sha256_file, p.NATIVE_MODEL, pool=pool)[0] == v.MODEL, 'Local model changed')
  after = guarded_read(report, 'final_ncm', check, p.ncm_baseline, pool=pool)
  kept = report['ncm'] = v.home_preservation(before, after)
  require(kept['same_usb0'] and kept['same_listener'], 'USB or port 7000 changed')
  p.verify_peers([*peers, check()], link)
  report.update(status='parked_cpu_passed', phase='complete')
  if report.get('request_bulk') and not report['bulk']['simultaneous_sample']:
    report['status'] = 'parked_cpu_passed_bulk_unverified'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-fe-no-research', action='store_true', required=True)
  parser.add_argument('--allow-parked-camera-cpu-to-jetson', action='store_true', required=True)
  parser.add_argument('--check-existing-bulk', action='store_true', help='Only an already mapped, unprivileged FE interface')
  args = parser.parse_args()
  report = dict(status='aborted', phase='preflight', model_sha256=v.MODEL, policy='neutral_lhd_reset',
                request_bulk=args.check_existing_bulk, live_inference_measured=False, physical_hud_verified=False,
                transport='ssh_over_usb_ncm', cpu_bit_exact=False, isolated_recovery_verified=False,
                local_model_overlap_observed=False, qcom_output_compared=False, gpu_inference_measured=False,
                vehicle_fallback_verified=False, vehicle_data_published=False, driving_approved=False)
  try:
    from openpilot.common.params import Params
    from openpilot.cereal import messaging
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.nice(5)
    with p.shadow_lock():
      print('시동을 켠 채 P단과 주차 브레이크를 유지하세요. 카메라 경고가 뜨면 검사를 중단하세요.', flush=True)
      sm = messaging.SubMaster([*p.SERVICES, *p.OBSERVED, 'onroadEvents'], poll='carState')
      run(report, Params(), RoadWatch(sm, report))
  except (Exception, KeyboardInterrupt) as exc:
    report.update(v.failure(exc, report['phase']))
  print(json.dumps(report, indent=2, allow_nan=False))
  return 0 if report['status'] == 'parked_cpu_passed' else 1


if __name__ == '__main__':
  sys.exit(main())
