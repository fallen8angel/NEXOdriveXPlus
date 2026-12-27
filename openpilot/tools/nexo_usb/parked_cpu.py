"""FE ignition-on diagnostic. The installed driving model keeps sole ownership of QCOM and all vehicle outputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, ExitStack
from functools import cache, lru_cache
import hashlib
import inspect
import json
import os
import platform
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
cpu_execution_graph, ARM_EXPORT, arm_files, arm_chain = v.cpu_execution_graph, v.ARM_EXPORT, v.arm_files, v.arm_chain
sealed_file, policy_bindings, vision_cubes = v.sealed_file, v.policy_bindings, v.vision_cubes
policy_tail = v.policy_tail
# Keep the exact 4/2/6/2 segment boundaries and thread counts tested on FE.
# Prebind only verified constant casts. Keep the same live operators and feedback.
PARKED_BIND = ('u8', False, False, 2, 1, False, None, False, True, True, False, None, (), (), 0, 0, False, (False, 0), 0)
usb_receive, usb_send = v.usb_receive, v.usb_send
bulk_target = v.bulk_target
bulk_remaining, OUTAGE_MS = v.bulk_remaining, v.OUTAGE_MS
FE_IDS = (0x04d8, 0x1234)
JETSON_AI_FD = False
PARKED_RUN = Path('/run/nexo-fe-parked')
BOOT_ID = Path('/proc/sys/kernel/random/boot_id')
take_research_lock, usb_interface, cpu_references = v.take_research_lock, v.usb_interface, v.cpu_references
STREAMS = ('roadCameraState', 'wideRoadCameraState', 'modelV2')
LIVE_FRAMES = 9001
LIVE_SECONDS = 540  # Separate opt-in invocation, 450 s of camera time plus bounded setup and shutdown.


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


def upload_codec():
  # Reuse the installed NEXO adaptation of Carrot's independent blocks.
  # Older Jetson releases without the optional module retain the raw path.
  try:
    from openpilot.selfdrive.modeld.jetlink import block_codec, protocol
    if (block_codec.IMAGE_BYTES, block_codec.MAX_BYTES, protocol.INFER_REQ_FMT) != (PIXELS, PIXELS+2096, '<II'):
      return None
    codec = block_codec.select('delta_zstd')
    if codec and codec.capability == 'nexo_native_delta_zstd_crc_v1':
      return codec
  except (ImportError, OSError, AttributeError):
    pass
  return None


def reusable_block(codec, protocol):
  """One independent frame per Zstd call. No mutable compressor or pixels shared across trials."""
  import struct
  import zlib
  from openpilot.selfdrive.modeld.jetlink import block_codec
  if (type(codec) is not getattr(block_codec, 'NativeBlock', None) or codec.mode != 'delta_zstd'
      or codec.capability != 'nexo_native_delta_zstd_crc_v1' or block_codec.FLAG != 16
      or (block_codec.IMAGE_BYTES, block_codec.MAX_BYTES, protocol.INFER_REQ_FMT) != (PIXELS, PIXELS+2096, '<II')):
    return None, None
  compressor = codec.lib.ZstdCompressor(level=1)
  scratch = np.zeros(PIXELS+2096, dtype=np.uint8)
  def encode(prefix, parts):
    image, padding = parts
    values = np.frombuffer(image, np.uint8)
    # A contiguous difference avoids the strided 255-column subtract.
    # Restore every row's first pixel. The state suffix stays zero.
    np.subtract(values[1:], values[:-1], out=scratch[1:PIXELS])
    scratch[:PIXELS:256] = values[::256]
    block = compressor.compress(scratch)
    if len(block) > scratch.size-1024-4:
      return None
    fid, flags = struct.unpack('<II', prefix)
    crc = zlib.crc32(padding, zlib.crc32(image, zlib.crc32(prefix)))
    return protocol.pack_infer_req(fid, flags | block_codec.FLAG), struct.pack('<I', crc), block
  return encode, scratch


def camera_blocks(batch, codec, check, stats, *, framed=False, deadline=None):
  """Bound work on incompressible inputs. Keep the actual policy entirely on the host."""
  from openpilot.selfdrive.modeld.jetlink import protocol
  raw = memoryview(batch).cast('B')
  require(len(raw) == BATCH, 'Unexpected camera batch size')
  # The negotiated path can always fall back to a full raw block.
  # Keep one bounded region so expansion never copies preceding frames.
  packet = memoryview(np.empty(BATCH+4*COUNT, np.uint8)) if framed else bytearray()
  offset = 0
  def append(part):
    nonlocal offset
    if framed:
      packet[offset:offset+len(part)] = part
    else:
      packet.extend(part)
    offset += len(part)
  padding = bytes(2096)
  fast, scratch = reusable_block(codec, protocol)
  encode = fast or codec.encode
  stats['buffer_reuse'] = fast is not None
  longest = 0
  try:
    for i in range(COUNT):
      check()
      if deadline is not None:
        require(time.monotonic() < deadline, 'Jetson startup expired during compression')
      image = raw[i*PIXELS:(i+1)*PIXELS]
      encoded = None
      if i < 2 or stats['packed_pairs']:
        start, cpu = time.monotonic_ns(), time.thread_time_ns()
        encoded = encode(protocol.pack_infer_req(i+1), (image, padding))
        used = time.thread_time_ns()-cpu
        elapsed = time.monotonic_ns()-start
        if elapsed > longest:
          longest = elapsed
          stats['slowest_encode'] = dict(pair=i+1, wall_ms=elapsed/1e6, thread_ms=used/1e6)
      # The native contract includes a zero suffix. The host checks and
      # discards it. The suffix never becomes an inference input.
      size = sum(map(len, encoded)) if encoded else 0
      if 0 < size < PIXELS-1024:
        append(size.to_bytes(4, 'little'))
        for part in encoded:
          append(part)
        stats['packed_pairs'] += 1
      else:
        append(PIXELS.to_bytes(4, 'little'))
        append(image)
      check()
      if deadline is not None:
        require(time.monotonic() < deadline, 'Jetson startup expired during compression')
      if i == 1 and not stats['packed_pairs'] and not framed:
        break
    if i == COUNT-1 and (framed or len(packet) < BATCH-1024):
      return packet[:offset] if framed else packet
  except BaseException:
    np.frombuffer(packet, np.uint8).fill(0)
    raise
  finally:
    if scratch is not None:
      scratch.fill(0)
  np.frombuffer(packet, np.uint8).fill(0)
  return None


def binding_threads(cpus):
  require(type(cpus) is int and cpus > 0, 'No CPU available')
  # The 5381bb9a parked comparison with a four-thread request diverged.
  # Keep the original session whenever two CPUs are available.
  return min(cpus, 2)


def comparison_binding(reference, original, cpus):
  """Never tune the reference. Only replace its session after all baseline rows have been copied."""
  threads = binding_threads(cpus)
  if threads == 2:
    return BoundCPU(reference.session)
  import onnxruntime as ort
  reference.close()
  require(reference.session is None, 'Original CPU session still in use')
  require(hashlib.sha256(original.read_bytes()).hexdigest() == MODEL, 'Model changed before CPU binding')
  opts = ort.SessionOptions()
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  # Only the isolated single-CPU case needs a replacement session.
  opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
  opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
  session = ort.InferenceSession(str(original), sess_options=opts, providers=['CPUExecutionProvider'])
  effective = session.get_session_options()
  require(session.get_providers() == ['CPUExecutionProvider'] and [v.name for v in session.get_outputs()] == ['outputs']
          and effective.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
          and (effective.intra_op_num_threads, effective.inter_op_num_threads) == (threads, 1)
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


def split_screen(replay, spec, path, first, signatures, inputs):
  """Measure the pinned CPU-only chain with fresh feedback. Never substitute a partial match."""
  import numpy as np
  from types import SimpleNamespace
  from openpilot.tools.jetson.model_accuracy import input_digest
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  if len(os.sched_getaffinity(0)) < 6 or supervisor.available() < RESIDENT_MIN:
    return dict(status='insufficient_headroom')
  if platform.machine() != 'aarch64':
    return dict(status='unsupported_arch')
  # Validate the in-memory ORT export against a real original row, then
  # require all graph pins before instantiating any stage. Never write a cache.
  import onnxruntime as ort
  opts = ort.SessionOptions()
  opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  sample = (first, replay.expected[0], input_digest(first), None)
  model = cpu_execution_graph(path, opts, {'first': [sample]})
  if hashlib.sha256(model.SerializeToString()).hexdigest() != ARM_EXPORT:
    return dict(status='unrecognized_export')
  calls, differences, queue_wait = [], {}, []
  with ExitStack() as stack:
    parts = arm_files(model, stack)
    del model
    require(supervisor.available() >= supervisor.RUNTIME_FLOOR, 'Split CPU reserve')
    bound = getattr(replay, 'bind_policy', False)
    late = getattr(replay, 'bind_late', False)
    cubes = getattr(replay, 'cubes', False)
    tail2 = getattr(replay, 'tail2', False)
    require(not tail2 or cubes, 'Policy tail requires pinned vision')
    require(not late or bound, 'Missing policy binding')
    require(not cubes or late, 'Missing late binding')
    prepare = time.monotonic_ns()
    if bound:
      # Read from our sealed memfd. policy_bindings checks the input hash,
      # cast types, sizes and resulting pinned graph before creating any session.
      graph, weights = policy_bindings(parts[3].read_bytes())
      if tail2:
        # Preserve all nine attention rows. Only the row-local suffix shrinks.
        graph = policy_tail(graph, 2)
      parts[3] = (stack.enter_context(sealed_file(graph)), weights)
      require(supervisor.available() >= supervisor.RUNTIME_FLOOR, 'Bound policy reserve')
    if late:
      graph, vision = policy_bindings(parts[2].read_bytes(), late_vision=True)
      parts[2] = (stack.enter_context(sealed_file(graph)), vision)
      require(supervisor.available() >= supervisor.RUNTIME_FLOOR, 'Late vision reserve')
    if cubes:
      for index in range(3):
        source = parts[index] if index < 2 else parts[index][0]
        optimized = stack.enter_context(sealed_file(vision_cubes(source.read_bytes(), parked=True)))
        parts[index] = optimized if index < 2 else (optimized, vision)
        require(supervisor.available() >= supervisor.RUNTIME_FLOOR, 'Cube stage reserve')
    chain = arm_chain(parts, schedule=PARKED_BIND if bound else None, late_vision=late)
    setup_ns = time.monotonic_ns()-prepare
    require(supervisor.available() >= supervisor.RUNTIME_FLOOR, 'ARM chain reserve')
    prime_ns = 0
    if bound:
      # Allocate stage bindings on synthetic inputs before creating recurrent
      # rings. No camera row is consumed or omitted from the 24 measured runs.
      start = time.monotonic_ns()
      warm = chain.run({k: np.zeros_like(a) for k, a in first.items()})['outputs']
      require(warm.size == OUTPUTS and np.isfinite(warm).all(), 'Invalid priming output')
      prime_ns = time.monotonic_ns()-start
      for row in chain.durations:
        require(len(row) == 1, 'Missing priming duration')
        row.clear()
      chain.front_cpu.clear()
      require(supervisor.available() >= supervisor.RUNTIME_FLOOR, 'ARM reserve after priming')
    cpu, caller = [], []
    def checked(feeds):
      i = len(calls)
      current = signatures(feeds)
      require(current.keys() == inputs[i].keys(), 'Split input names changed')
      for key in current:
        if current[key] != inputs[i][key]:
          differences.setdefault(key, i)
      before = thread_queue_ns()
      start = time.monotonic_ns()
      begin = time.process_time_ns()
      thread = time.thread_time_ns()
      outputs = chain.run(feeds)
      caller.append(time.thread_time_ns()-thread)
      cpu.append(time.process_time_ns()-begin)
      calls.append(time.monotonic_ns()-start)
      after = thread_queue_ns()
      queue_wait.append(after-before if before is not None and after is not None and after >= before else None)
      return outputs
    run = usb_runner(spec, SimpleNamespace(run=checked), None, 'native2', resettable=True)
    actual = np.stack(replay.sequence(spec, run, None))
    delta = replay.difference(actual, np.stack(replay.expected), spec)
    require(len(calls) == COUNT and all(len(row) == COUNT for row in chain.durations), 'Short split CPU trial')
    peak = calls.index(max(calls))
    return dict(status='measured', ns=calls, main_queue_ns=queue_wait, policy_tail_rows=2 if tail2 else 9,
                widened_cubes=[2, 3, 10] if cubes else [], late_weights=len(vision) if late else 0,
                worst_stages_ms=[round(row[peak], 6) for row in chain.durations], stage_max_ms=[round(max(row), 6) for row in chain.durations],
                stage_ns=[[round(ms*1e6) for ms in stage] for stage in chain.durations],
                caller_ns=caller, process_ns=cpu, setup_ns=setup_ns, prime_ns=prime_ns, policy_weights=len(weights) if bound else 0,
                stage_mean_ms=[round(sum(row)/COUNT, 6) for row in chain.durations],
                first_changed_input_index=differences, comparison=delta, sha256=hashlib.sha256(actual).hexdigest())


def thread_queue_ns():
  # Only the calling Jetson thread. No inference about ORT workers from this counter.
  try:
    value = int(Path('/proc/thread-self/schedstat').read_bytes().split()[1])
    return value if value >= 0 else None
  except (OSError, ValueError, IndexError):
    return None


def cpu_compare(replay, spec, reference, original_path, progress, final_gate):
  """Compare the original CPU path against independent native UINT8 rings and bound buffers."""
  import numpy as np
  from types import SimpleNamespace
  from jetlink.queues import PolicyQueues
  require(spec.warped_shape == (2, 6, 128, 256) and len(replay.data) == BATCH, 'Unexpected parked inputs')
  require(reference.names == ['outputs'] and not reference.fp16_images, 'Expected native UINT8 image bindings')
  replay.frames = [memoryview(replay.data)[i*PIXELS:(i+1)*PIXELS].toreadonly() for i in range(COUNT)]
  queue = PolicyQueues(spec)
  inputs, changed_inputs = [], {}
  first = {}
  def signatures(feeds):
    # Compare the complete inputs, including recurrent feedback. No tensor
    # content or per-input hash is returned to the client.
    return {name: (value.shape, value.dtype.str, hashlib.sha256(np.ascontiguousarray(value)).digest())
            for name, value in feeds.items()}
  def baseline(image, controls):
    feeds = queue.step(image, controls)
    for name in IMAGES:
      feeds[name] = feeds[name].astype(np.uint8)
    if not inputs and getattr(replay, 'screen_split', False):
      first.update({k: value.copy() for k, value in feeds.items()})
    inputs.append(signatures(feeds))
    return snapshot(reference.run(feeds))
  provider = reference.session.get_providers()
  replay.expected = replay.sequence(spec, baseline, None)
  require(len(replay.expected) == COUNT, 'Incomplete original CPU baseline')
  cpus = len(os.sched_getaffinity(0))
  bound = comparison_binding(reference, original_path, cpus)
  threads = bound.session.get_session_options().intra_op_num_threads
  require(type(threads) is int and threads == binding_threads(cpus), 'Unexpected CPU binding thread count')
  steps = 0
  timings = []
  calls, queue_wait = [], []
  hud = HudWindow()
  def with_binding(feeds):
    nonlocal steps
    steps += 1
    if steps <= COUNT:
      before, current = inputs[steps-1], signatures(feeds)
      require(before.keys() == current.keys(), 'Different CPU input names')
      for name in before:
        if before[name] != current[name]:
          changed_inputs.setdefault(name, steps-1)
    if steps == COUNT:
      # Guarantee that the Comma saw progress while one inference was
      # still outstanding, even if SSH buffered all previous progress.
      require(os.read(final_gate, 1) == b'G', 'Missing live final frame grant')
    # The second step of each reset / fault / follow-up triple recomputes
    # the affected frame. Process time includes all ORT worker threads.
    if COUNT < steps <= COUNT+21 and (steps-COUNT) % 3 == 2:
      # Keep both scheduler reads inside the original recovery deadline.
      # This is the caller's runnable wait, not a sum over ORT workers.
      before = thread_queue_ns()
      start, cpu, thread = time.monotonic_ns(), time.process_time_ns(), time.thread_time_ns()
      output = bound.run(feeds)[0]
      wall, used, caller = time.monotonic_ns()-start, time.process_time_ns()-cpu, time.thread_time_ns()-thread
      after = thread_queue_ns()
      timings.append(dict(wall_ms=round(wall/1e6, 3), process_cpu_ms=round(used/1e6, 3),
                          main_cpu_ms=round(caller/1e6, 3),
                          main_queue_ns=after-before if before is not None and after is not None and after >= before else None))
      return {'outputs': output}
    before = thread_queue_ns() if steps <= COUNT else None
    begin = time.monotonic_ns()
    value = bound.run(feeds)[0]
    if steps <= COUNT:
      calls.append(time.monotonic_ns()-begin)
      after = thread_queue_ns()
      queue_wait.append(after-before if before is not None and after is not None and after >= before else None)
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
  if not changed_inputs and original.tobytes() == observed.tobytes():
    # Only after exact equivalence, reuse the native buffers, never the
    # outputs. Each fault starts with empty rings and a new seed inference.
    recovery = replay.exercise(spec, run, run.reset, panel_recovery)
    require(steps == COUNT + 7*3, 'Missing bound CPU recovery steps')
    recovery.update(input_path='verified_native_uint8_bound', fresh_steps=steps-COUNT,
                    binding_cpus=cpus, binding_threads=threads, binding_spin_disabled=threads != 2,
                    available_cpus=len(os.sched_getaffinity(0)), inference_ms=dict(zip(recovery['elapsed_ms'], timings, strict=True)))
  require(hashlib.sha256(replay.data).hexdigest() == replay.digest, 'Modified input batch')
  payload = original.tobytes() + observed.tobytes()
  receipt = dict(model=spec.sha256, input_sha256=replay.digest, output_sha256=hashlib.sha256(payload).hexdigest(),
                 cpu_binding=dict(cpus=cpus, threads=threads, same_session=bound.session is reference.session,
                                  checked_inputs=len(inputs), first_changed_input_index=changed_inputs),
                 provider=provider, recovery=recovery, panel_window=cpu_panel, bound_ns=calls, main_queue_ns=queue_wait)
  if getattr(replay, 'host_usb', None) is not None:
    receipt['host_usb'] = replay.host_usb
    receipt['hud_launch'] = hud_arguments(hud.identity[0] if getattr(hud, 'identity', None) else None)
  if recovery and getattr(replay, 'screen_split', False):
    receipt['arm_split'] = split_screen(replay, spec, original_path, first, signatures, inputs)
    require(hashlib.sha256(replay.data).hexdigest() == replay.digest, 'Split modified camera batch')
  if getattr(replay, 'bulk_key', None):
    replay.bulk_run = run
    replay.cpu_verified = recovery is not None
  return payload + json.dumps(receipt, allow_nan=False, separators=(',', ':')).encode()


def live_rows(replay, spec, run, link, progress, gate):
  """Independent recurrent state, a single new pair per authenticated request, no vehicle outputs."""
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  key = replay.bulk_key
  require(len(key) == 32 and link.interface == 3, 'Invalid live interface')
  hidden = np.zeros(512, np.float32)
  hud = HudWindow()
  transcript = hashlib.sha256()
  run.reset()
  for index in range(LIVE_FRAMES+1):
    size = PIXELS if index else 32
    require(os.write(progress, b'B') == 1, 'Lost live supervisor')
    require(os.read(gate, 1) == b'L', 'Missing live park grant')
    raw = usb_receive(link, key, Msg.INFER_REQ, index, size, timeout=.15)
    require(len(raw) == size, 'Truncated live request')
    if not index:
      hud.observe()
      reply = hashlib.sha256(raw).digest()
    else:
      out = run(np.frombuffer(raw, np.uint8).reshape(spec.warped_shape), replay.neutral(hidden))
      require(out.shape == (OUTPUTS,) and out.dtype == np.float16 and np.isfinite(out).all(), 'Invalid live output')
      hidden = out[spec.output_slices['hidden_state']].copy()
      reply = out.tobytes()
    usb_send(link, key, Msg.INFER_RESP, index, reply, timeout=.05)
    transcript.update(raw)
    transcript.update(reply)
    if index and (index % 5 == 0 or index == LIVE_FRAMES):
      hud.observe()
      require(not hud.faults, 'Vehicle HUD discontinuity')
  return dict(frames=LIVE_FRAMES, transcript=transcript.hexdigest(), panel=panel_window(hud, cover_end=True))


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
    opts = ref.session.get_session_options()
    require((opts.intra_op_num_threads, opts.inter_op_num_threads) == (2, 1), 'Original CPU policy changed')
    if getattr(replay, 'live_threads', 0):
      from types import SimpleNamespace
      import numpy as np
      require(ref.names == ['outputs'] and not ref.fp16_images and spec.warped_shape == (2, 6, 128, 256), 'Live contract changed')
      bound = comparison_binding(ref, original, len(os.sched_getaffinity(0)))
      threads = bound.session.get_session_options().intra_op_num_threads
      require(threads == replay.live_threads and bound.session.get_providers() == ['CPUExecutionProvider'], 'Live policy changed')
      runner = SimpleNamespace(run=lambda feeds: {'outputs': bound.run(feeds)[0]})
      run = usb_runner(spec, runner, None, 'native2', resettable=True)
      # Warm the new session without borrowing a camera frame. Reset every ring before slot one.
      warm = run(np.zeros(spec.warped_shape, np.uint8), replay.neutral(np.zeros(512, np.float32)))
      require(np.isfinite(warm).all(), 'Invalid CPU warmup')
      with bulk_host(FE_IDS) as link:
        receipt = live_rows(replay, spec, run, link, progress, final_gate)
      require(hashlib.sha256(original.read_bytes()).hexdigest() == MODEL, 'Model changed during live sample')
      return json.dumps(dict(receipt, model=MODEL, threads=threads), allow_nan=False).encode()
    result = cpu_compare(replay, spec, ref, original, progress, final_gate)
    require(hashlib.sha256(original.read_bytes()).hexdigest() == MODEL, 'Model changed during comparison')
    if getattr(replay, 'bulk_key', None):
      # Never open an AI endpoint until Comma has independently checked the
      # whole CPU receipt, including the actual FP16 rows and recovery evidence.
      pending = memoryview(len(result).to_bytes(4, 'little')+result)
      while pending:
        pending = pending[os.write(progress, pending):]
      require(os.read(final_gate, 1) == b'V', 'CPU receipt not verified')
      require(replay.cpu_verified, 'Unverified CPU result cannot open Bulk')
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


def live_progress(fd, check, gate):
  # One byte per request. A heartbeat cannot grant a second camera read.
  start = time.monotonic()
  deadline = start+60
  seq = requests = 0
  data = bytearray()
  while True:
    check()
    require(time.monotonic() < deadline, 'Live worker deadline')
    ready = select.select([fd], [], [], .025)[0]
    # A late first marker must never replace the startup deadline with
    # the much longer live window, even after a scheduler stall.
    require(time.monotonic() < deadline, 'Live worker deadline')
    grant = 0
    if ready:
      part = os.read(fd, 4096)
      received = time.monotonic()
      require(received < deadline, 'Live worker deadline')
      if not part:
        break
      if requests <= LIVE_FRAMES:
        require(part == b'B', 'Unexpected live progress')
        if not requests:
          deadline = min(start+LIVE_SECONDS-2, received+(LIVE_FRAMES-1)*.05+4)
        requests += 1
        grant = 1
      else:
        data.extend(part)
        require(len(data) <= 4096, 'Oversized live report')
    seq += 1
    renew(seq, grant)
    require(time.monotonic() < deadline, 'Live worker deadline')
    if grant:
      require(os.write(gate, b'L') == 1, 'Live grant write failed')
  require(requests == LIVE_FRAMES+1 and data and time.monotonic() < deadline, 'Incomplete live progress')
  return data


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
    if getattr(replay, 'live_threads', 0):
      receipt = live_progress(r, check, grant)
      _, status = os.waitpid(pid, 0)
      check()
      require(status == 0, 'Live worker failed')
      return receipt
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


def pinned_boot_file(board, key, path, uid, expected=None, *, runtime=False, generated=False):
  # Only the two account-specific lines vary by build. Match the running
  # unprivileged worker exactly, not a UID supplied by the remote receipt.
  pins = {
    'comma': {'program': '98fc2bbdbd57259900ada86501d720cb8e1a0b332a5d14c86813222e40e76b56',
              'opt_in': 'b7cb33621c989cea495157e234eced84d15a1351de92d5274110a93702073b46',
              'unit': '8ff09a4b0864e2fc36efbe05d7ae9860a15d627b00c0a022501ad02c8c059541'},
    'jetson': {'program': '4e02ccc48d9ea43812bf4411cfb00b4da1d2ad5cef7eec2d7f85d8d7f2807853',
               'broker': 'fc3bebdc6dd91244bea18ff64fcca3bc8ca9b9f50b2b4f1c263101b57df614f1',
               'unit': '35524f33bac413090d8ae66f9baf0a26a5f158082f14146d299578092e68b773'},
  }
  if runtime:
    pins['comma'].update(program='7e29593a587f55d78c55329b757920a554e0de744ca4b5c722a423211653fe21',
                         unit='1dbb1220a95c4ead059182d4718375366f309f834fe111d1e538f4c905e61687')
    pins['jetson']['broker'] = 'f6230e8a0216450f617d4160f61dac44f246f521ef255aa311113acac0d42084'
  if generated:
    pins['comma'].update(program='586f4c19671fe17314efcefec6fa7e417c2add7ca6fb65cc0b8eb3d1ee058920',
                         unit='250f5a230a298984192f6cee141126e8f0e0e79f62cb937825a0212db90a92ed')
    pins['jetson']['broker'] = 'caaf3a998b5d0ae064076658f0ecd6f6bad70f0f8f235503702780b22c50662f'
  with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as src:
    # As in Jetlink's handoff preflight, validate the opened object too.
    if expected is not None and not os.path.samestat(expected, os.fstat(src.fileno())):
      return False
    raw = src.read(65537)
    if expected is not None and (os.fstat(src.fileno()).st_ctime_ns != expected.st_ctime_ns
                                 or not os.path.samestat(expected, path.lstat())):
      return False
  if board == 'jetson' and key != 'broker':
    if type(uid) is not int or not 1000 <= uid < 65534:
      return False
    pattern = b'\nhandoff(%s)\n' if key == 'program' else b'\nSocketUser=%s\n'
    literal = pattern % str(uid).encode()
    if raw.count(literal) != 1:
      return False
    raw = raw.replace(literal, pattern % b'<uid>')
  return hashlib.sha256(raw).hexdigest() == pins[board][key]


def image_files(board, root=Path('/'), *, verify=False):
  """Inventory only. A file, socket or systemd wants link never grants access."""
  import stat
  units = root/'etc/systemd/system'
  lib = root/'usr/lib/nexo-fe-parked'
  if board == 'comma':
    name, target = 'nexo-fe-parked.service', 'adbd.service'
    paths = dict(program=lib/'owner.pyz', opt_in=root/'etc/nexo-fe-parked/opt-in')
  else:
    name, target = 'nexo-fe-ai3.socket', 'sockets.target'
    paths = dict(program=lib/'ai3.py', broker=units/'nexo-fe-ai3@.service')
  paths['unit'] = units/name
  paths['wants'] = units/(target+'.wants')/name
  volatile = {key: root/'run/systemd/system'/path.relative_to(units) if path.is_relative_to(units)
              else root/'run/nexo-fe-parked-code'/path.name for key, path in paths.items()}
  gen = root/'run/systemd/generator'
  auto = {key: gen/path.relative_to(units) if path.is_relative_to(units)
          else gen/'nexo-fe-parked-code'/path.name for key, path in paths.items()}
  def installed(files):
    for path in files.values():
      try:
        path.lstat()
        return True
      except FileNotFoundError:
        continue
    return False
  try:
    generated = installed(auto)
    runtime = installed(volatile)
    if generated:
      if runtime:
        return dict.fromkeys(paths, 'unexpected')
      runtime, volatile = True, auto
    if runtime:
      if installed(paths):
        return dict.fromkeys(paths, 'unexpected')
      # Never let the marker or a second copy of a unit select a different
      # executable. The code is separate from systemd's RuntimeDirectory.
      if verify:
        mounts = (root/'proc/self/mountinfo').read_text().splitlines()
        run = [parts for parts in map(str.split, mounts) if len(parts) > 5 and parts[4] == '/run']
        if len(run) != 1 or 'rw' not in run[0][5].split(',') or run[0][run[0].index('-')+1] != 'tmpfs':
          return dict.fromkeys(paths, 'unexpected')
        device = (root/'run').lstat().st_dev
        for base in (units, root/'run/systemd/system', root/'usr/lib/systemd/system', gen):
          for unit in (name, 'nexo-fe-ai3@.service' if board == 'jetson' else 'adbd.service'):
            if os.path.lexists(base/(unit+'.d')):
              return dict.fromkeys(paths, 'unexpected')
        for directory in {p for f in volatile.values() for p in f.parents if p.is_relative_to(root/'run')}:
          parent = directory.lstat()
          if not stat.S_ISDIR(parent.st_mode) or parent.st_uid or parent.st_mode & 0o022 or parent.st_dev != device:
            return dict.fromkeys(paths, 'unexpected')
      paths = volatile
  except (OSError, ValueError, IndexError):
    return dict.fromkeys(paths, 'unreadable')
  result = {}
  for key, path in paths.items():
    try:
      st = path.lstat()
      if key == 'wants':
        ok = stat.S_ISLNK(st.st_mode) and os.readlink(path) == '../'+name
      else:
        ok = stat.S_ISREG(st.st_mode) and not st.st_mode & 0o022 and st.st_size > 0
        if ok and verify:
          ok = st.st_uid == 0 and st.st_size <= 65536 and pinned_boot_file(board, key, path, os.geteuid(), st,
                                                                        runtime=runtime, generated=generated)
      if verify and runtime and st.st_dev != device:
        ok = False
      result[key] = 'present' if ok and st.st_uid == 0 else 'unexpected'
    except FileNotFoundError:
      result[key] = 'missing'
    except OSError:
      result[key] = 'unreadable'
  return result


def ai3_state(path=Path('/run/nexo-fe-ai3.sock')):
  import stat
  try:
    info = path.lstat()
  except FileNotFoundError:
    return 'missing'
  except OSError:
    return 'unreadable'
  if not stat.S_ISSOCK(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
    return 'invalid_socket'
  if info.st_uid != os.geteuid() or not 1000 <= info.st_uid < 65534:
    return 'account_mismatch'
  return 'present'


def ai3_socket(path=Path('/run/nexo-fe-ai3.sock')):
  return ai3_state(path) == 'present'


@contextmanager
def parked_fd(iface, target):
  """For a guarded boot challenge or CPU checkpoint. No device-wide permission or privileged client."""
  import socket
  import stat
  import struct
  bus, address, config, interface, ep_in, ep_out = target
  name = iface.encode('ascii')
  require(1 <= len(name) <= 15 and (config, interface) == (1, 3) and ai3_socket(), 'AI3 broker unavailable')
  with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
    channel.settimeout(3)
    channel.connect('/run/nexo-fe-ai3.sock')
    _, uid, _ = struct.unpack('3i', channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    require(uid == 0, 'Untrusted AI3 broker')
    channel.sendall(struct.pack('16p4I', name, bus, address, ep_in, ep_out))
    msg, fds, flags, _ = socket.recv_fds(channel, 4, 2)
    try:
      require(msg == b'AI3' and len(fds) == 1 and not flags, 'Invalid AI3 handoff')
      fd, = fds
      os.set_inheritable(fd, False)
      st = os.fstat(fd)
      require(stat.S_ISCHR(st.st_mode) and st.st_rdev == os.makedev(189, (bus-1)*128+address-1)
              and bulk_target(Path('/sys/class/net')/iface/'device', FE_IDS) == target, 'AI3 device changed')
      yield fd
    finally:
      for fd in fds:
        os.close(fd)


def bulk_session(iface):
  # Use the selected access path only. Never attach a driver or fall back to a wider grant.
  import importlib.util
  target = bulk_target(Path('/sys/class/net')/iface/'device', FE_IDS)
  bus, address, _, interface, _, _ = target
  require(interface == 3, 'Unexpected AGNOS interface')
  if importlib.util.find_spec('usb1') is None:
    os.write(1, b'N')
    return None
  if not (ai3_socket() if JETSON_AI_FD else os.access(f'/dev/bus/usb/{bus:03}/{address:03}', os.R_OK | os.W_OK)):
    os.write(1, b'D')
    return None
  key = os.urandom(32)
  require(os.write(1, b'K'+key) == 33, 'Incomplete private Bulk handshake')
  return key


def host_usb_status(net, ids, usbfs=Path('/dev/bus/usb')):
  """Passive inspection of the cdc_ncm parent, even when no AI function is advertised."""
  import importlib.util
  try:
    ncm = net.resolve(strict=True)
    device = ncm.parent
    require((ncm/'driver').resolve(strict=True).name == 'cdc_ncm'
            and tuple(int((device/k).read_text(), 16) for k in ('idVendor', 'idProduct')) == ids,
            'Unexpected composite')
    address = tuple(int((device/k).read_text()) for k in ('busnum', 'devnum'))
    require(1 <= address[0] <= 255 and 1 <= address[1] <= 127, 'Bad USB address')
    interfaces = [p for p in device.glob(device.name+':*') if (p/'interface').is_file()
                  and (p/'interface').read_text().strip() == 'NEXO FE AI bench']
    node = usbfs/f'{address[0]:03d}/{address[1]:03d}'
    access = ai3_state()
    row = dict(status='observed', usb1=importlib.util.find_spec('usb1') is not None, ai3_socket=access == 'present',
               ai3_state=access, image=image_files('jetson', verify=True), worker_uid=os.geteuid(),
               usbfs_rw=os.access(node, os.R_OK | os.W_OK), ai_interfaces=len(interfaces),
               superspeed=float((device/'speed').read_text()) >= 5000)
    require(address == tuple(int((device/k).read_text()) for k in ('busnum', 'devnum'))
            and net.resolve(strict=True) == ncm, 'USB parent changed')
    return row
  except (OSError, ValueError, ImportError, RuntimeError) as exc:
    return dict(status='unverified', error=type(exc).__name__)


def hud_arguments(pid, proc=Path('/proc')):
  """Observe just a numeric override, never log process arguments or infer a physical rate from them."""
  if type(pid) is not int or pid <= 1:
    return dict(source='unverified')
  try:
    path = proc/str(pid)
    args = (path/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    if not any(a.endswith(b'/hud.py') or a == b'openpilot.tools.jetson.hud' for a in args):
      return dict(source='unverified')
    values = [args[i+1] if a == b'--fps' else a[6:] for i, a in enumerate(args) if a == b'--fps' or a.startswith(b'--fps=')]
    if not values:
      return dict(source='no_override')
    if len(values) == 1 and values[0].isdigit() and 1 <= int(values[0]) <= 120:
      return dict(source='explicit', fps=int(values[0]))
  except (OSError, ValueError, IndexError):
    pass
  return dict(source='unverified')


@contextmanager
def protected_host():
  import shutil
  import stat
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
    yield release, iface, supervisor, check


def cpu_host(digest, bulk=False, *, compact=False, live_threads=0, screen_split=False, inspect_usb=False,
             bind_policy=False, bind_late=False, cubes=False, tail2=False):
  import resource
  import signal
  if live_threads:
    require(bulk and type(live_threads) is int and live_threads in (1, 2), 'Invalid live CPU policy')
    signal.alarm(LIVE_SECONDS)
  else:
    signal.alarm(100)
  resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
  os.nice(10)
  os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
  with protected_host() as (release, iface, supervisor, check):
    replay = ParkedReplay(digest)
    replay.live_threads = live_threads
    replay.screen_split = screen_split
    replay.bind_policy = bind_policy
    replay.bind_late = bind_late
    replay.cubes = cubes
    replay.tail2 = tail2
    if inspect_usb:
      replay.host_usb = host_usb_status(Path('/sys/class/net')/iface/'device', FE_IDS)
    try:
      if not live_threads:
        replay.receive(upload_codec() if compact else None)
      require(usb_interface() == iface and supervisor.available() >= RESIDENT_MIN, 'Jetson entry changed')
      if bulk:
        check()
        if JETSON_AI_FD and set(image_files('jetson', verify=True).values()) != {'present'}:
          # Keep the NCM comparison available, but never open a stale or foreign broker.
          require(os.write(1, b'D') == 1, 'Missing AI3 image decision')
          replay.bulk_key = None
        else:
          replay.bulk_key = bulk_session(iface)
      require(not live_threads or replay.bulk_key, 'Missing live Bulk access')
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
  require(obj in (v.BoundCPU, v.ChainFinite, ParkedReplay, HudWindow), 'Unexpected CPU worker class')
  lines, ctor = inspect.findsource(obj.__init__)
  start = lines.index(f'class {obj.__name__}:\n', max(0, ctor-8), ctor)
  block = inspect.getblock(lines[start:])
  require(start+len(block) > ctor, 'Incomplete CPU worker class')
  return ''.join(block)


@cache
def worker_program(bulk=False, *, restricted=False):
  require(not restricted or bulk, 'AI3 requires Bulk')
  # No engine candidates, GPU selection, cache builder, control publisher or Offroad override in this entry point.
  source = '''import os, sys, math, time, platform, select, fcntl, json, hashlib
from pathlib import Path
from contextlib import ExitStack, contextmanager
'''
  values = dict(COUNT=COUNT, PIXELS=PIXELS, BATCH=BATCH, OUTPUTS=OUTPUTS, ROW_BYTES=ROW_BYTES, FE_IDS=FE_IDS,
                ARM_CHAIN=v.ARM_CHAIN, ARM_EXPORT=v.ARM_EXPORT, JETLINK_FUSED=False, JETLINK_BUNDLE=False,
                ARM_SCHEDULES=(PARKED_BIND,), PARKED_BIND=PARKED_BIND, BOUND_POLICY_SHA=v.BOUND_POLICY_SHA, TAIL_PINS=v.TAIL_PINS,
                MODEL=v.MODEL, IMAGES=v.IMAGES, RESIDENT_MIN=v.RESIDENT_MIN, JETLINK_PANEL=False, HOME_HUD=False)
  source += f'ROOT = Path({str(v.ROOT)!r})\n' + ''.join(f'{k}={value!r}\n' for k, value in values.items())
  source += '\n'.join(worker_definition(f) for f in (
    require, v.take_research_lock, v.usb_interface, v.cpu_references, v.snapshot, v.BoundCPU, v.panel_history, v.usb_runner,
    v.usb_tag, v.usb_send, v.usb_receive, v.bridge_reply, v.bridge_values, v.recovery_step, v.panel_recovery,
    v.cpu_execution_graph, v.partition_bytes, v.cut_stage, v.sealed_file, v.arm_files, v.ChainFinite, v.policy_bindings, v.vision_cubes, v.policy_tail,
    v.arm_chain, split_screen, pinned_boot_file, image_files, ai3_state, ai3_socket, host_usb_status, hud_arguments,
    HudWindow, panel_window, ParkedReplay, upload_codec, binding_threads, comparison_binding, thread_queue_ns, cpu_compare,
    cpu_child, renew, supervised, protected_host, cpu_host))
  if bulk:
    source += f'\nJETSON_AI_FD={restricted!r}\nOUTAGE_MS={v.OUTAGE_MS}\nLIVE_FRAMES={LIVE_FRAMES}\nLIVE_SECONDS={LIVE_SECONDS}\n'
    if restricted:
      source += worker_definition(parked_fd)+'\nai_usb_fd = parked_fd\n'
    source += '\n'.join(worker_definition(f) for f in (bulk_target, bulk_host, bulk_session, bulk_replay, live_progress, live_rows))
  return source


@cache
def packed_program(bulk=False, *, restricted=False):
  # Only the immutable worker, before opening the cameras. The per-batch
  # digest remains outside the compressed program and is always validated.
  if restricted:
    return v.bundle_source(worker_program(bulk, restricted=True))
  return v.bundle_source(worker_program(True) if bulk else worker_program())


def worker_source(digest, bulk=False, *, compact=False, screen_split=False, inspect_usb=False, bind_policy=False, restricted=False,
                  bind_late=False, cubes=False, tail2=False):
  require(p.valid_digest(digest), 'Invalid transfer digest')
  require(not tail2 or cubes, 'Policy tail requires cubes')
  require(not cubes or bind_late, 'Widened cubes require late weights')
  require(not bind_late or bind_policy, 'Late vision requires policy bindings')
  require(not bind_policy or screen_split, 'Policy bindings require ARM screen')
  require(not restricted or (bulk and inspect_usb), 'Missing parked USB inspection')
  if screen_split or inspect_usb:
    program = packed_program(True, restricted=True) if restricted else (packed_program(True) if bulk else packed_program())
    return (program
            + f'\ncpu_host({digest!r}, {bool(bulk)!r}, compact={bool(compact)!r}, screen_split={bool(screen_split)!r},'
            + f' inspect_usb={bool(inspect_usb)!r}, bind_policy={bool(bind_policy)!r}, bind_late={bool(bind_late)!r},'
            + f' cubes={bool(cubes)!r}, tail2={bool(tail2)!r})\n')
  if compact:
    return (packed_program(True) if bulk else packed_program()) + f'\ncpu_host({digest!r}, {bulk!r}, compact=True)\n'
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
    while not wait([future], timeout=.010).done:
      check()
    result = future.result()
    check()
    return result


def prepare_camera_ram(allocate, check, trace, pool):
  """Only allocate blank shared RAM off the observer thread. Keep both model barriers."""
  stats = trace['ram_watch'] = dict(checks=0, max_gap_ms=0.)
  stamp = time.monotonic_ns()
  def sample():
    nonlocal stamp
    check()
    now = time.monotonic_ns()
    stats['checks'] += 1
    stats['max_gap_ms'] = max(stats['max_gap_ms'], round((now-stamp)/1e6, 3))
    stamp = now
  sample()
  future = pool.submit(allocate)
  try:
    while not wait([future], timeout=.008).done:
      sample()
    blank = future.result()
    sample()
    return blank
  finally:
    future.cancel()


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
    monitored = self.strict or stage in ('local_prepare', 'park_proof')
    # The independent proof cannot hide a break between preparation and capture.
    section = 'active' if self.strict else {'camera_health': 'baseline', 'local_prepare': 'prepare', 'park_proof': 'prepare'}.get(stage, 'setup')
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
    if select.select([fd], [], [], min(.012, left))[0]:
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
    require(v.bulk_gadget() == FE_IDS and transport_identity() == self.owner, 'Changed parked Bulk mapping')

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


def cpu_token(fd, check, deadline):
  # The tag has just been guarded and read. The supervisor sends P and
  # its five bytes in one write. Consume only available bytes here, then
  # poll under the same deadline for a short delivery. The fresh guard
  # immediately before each grant is mandatory in both cases.
  if not select.select([fd], [], [], 0)[0]:
    return read_exact(fd, 5, check, deadline)
  token = os.read(fd, 5)
  require(token, 'Truncated Jetson response')
  require(time.monotonic() < deadline, 'Expired Jetson response')
  return token if len(token) == 5 else token + read_exact(fd, 5-len(token), check, deadline)


def receive(peer, check, sm, report, bulk=None):
  fd = peer.stdout.fileno()
  deadline = time.monotonic()+65
  seq = done = observed = 0
  # An interrupted challenge stream is diagnostic only, never a verified receipt.
  progress = report['cpu_progress'] = dict(grants_sent=0, last_reported_frames=None)
  first = first_id = None
  seen_gate = False
  if bulk is not None:
    selection = read_exact(fd, 1, check, deadline)
    require(selection in (b'N', b'D', b'K'), 'Missing Bulk selection')
    bulk.row['host_access_checked'] = selection != b'N'
    if selection != b'K':
      denied = 'host_ai3_socket_unavailable' if report.get('restricted') else 'host_usbfs_access_denied'
      bulk.row['status'] = 'host_usb1_missing' if selection == b'N' else denied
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
        checkpoint = report['cpu_checkpoint'] = dict(cpu_frames=done, parallel_model_frame=observed or None,
                                                      screen_split=report.get('screen_split', False), bind_policy=report.get('bind_policy', False),
                                                      bind_late=report.get('bind_late', False), cubes=report.get('cubes', False),
                                                      tail2=report.get('tail2', False))
        verify(checkpoint, result, receipt, bulk.digest)
        if report.get('restricted'):
          require(not any(boot_blockers(bulk.row, checkpoint.get('host_usb', {}))), 'Unverified paired boot files before Bulk')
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
    challenge = cpu_token(fd, check, deadline)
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
  parsed = finish_peer(peer, check, deadline)
  return result, parsed if bulk is None else dict(receipt, bulk_window=parsed)


def finish_peer(peer, check, deadline):
  from subprocess import TimeoutExpired
  fd = peer.stdout.fileno()
  info = bytearray()
  while True:
    check()
    require(time.monotonic() < deadline, 'CPU receipt deadline')
    if select.select([fd], [], [], min(.010, max(0., deadline-time.monotonic())))[0]:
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
      status = peer.wait(timeout=min(.010, left))
      break
    except TimeoutExpired:
      continue
  check()
  require(time.monotonic() < stop, 'CPU receipt deadline')
  require(status == 0 and info, 'Jetson CPU audit failed')
  return json.loads(info, object_pairs_hook=receipt_fields)


def verify_cpu_recovery(row, reference):
  require(isinstance(row, dict) and row.get('input_path') == 'verified_native_uint8_bound'
          and type(row.get('fresh_steps')) is int and row['fresh_steps'] == 7*3, 'Missing bound CPU recovery evidence')
  count = p.verify_parked_recovery(row, reference)
  cpus = row.get('binding_cpus')
  threads = binding_threads(cpus)
  require(row.get('binding_spin_disabled') is (threads != 2)
          and type(row.get('binding_threads')) is int and row['binding_threads'] == threads
          and cpus == row.get('available_cpus'), 'Inconsistent CPU binding policy')
  timings = row.get('inference_ms')
  require(type(row.get('available_cpus')) is int and row['available_cpus'] > 0
          and isinstance(timings, dict) and timings.keys() == row['elapsed_ms'].keys(), 'Missing CPU recovery timing')
  for case, timing in timings.items():
    # Wall time is rounded to microseconds. CPU time sums all ORT threads.
    require(isinstance(timing, dict) and v.valid_peak(timing.get('process_cpu_ms')) and v.valid_peak(timing.get('wall_ms'))
            and timing['wall_ms'] <= row['recompute_ms'][case]+.001, 'Inconsistent CPU recovery timing')
    if 'main_queue_ns' in timing or 'main_cpu_ms' in timing:
      queued = timing.get('main_queue_ns')
      require('main_queue_ns' in timing and v.valid_peak(timing.get('main_cpu_ms'))
              and (queued is None or (type(queued) is int and 0 <= queued < 100_000_000_000)), 'Invalid recovery scheduler evidence')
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
             # The final write is dated relative to the final observation.
             # span_s, observed_s and interval means are rounded to six decimals.
             and row['observed_s']+.000001 >= row['measured_s']+row['last_age_s']
             and row['writes'] >= row['updates']-1
             and 0 < row['worst_interval_mean_ms'] <= 100
             and span*1000 <= (row['worst_interval_mean_ms']+.000001)*row['writes']+.001)
  return dict(window=row, fps=round(fps, 4) if fps is not None else None,
              writes_20fps=bool(covered and fps and 20 <= fps <= 21 and row['max_deficit_frames'] <= 1))


def queue_summary(waits, calls):
  require(isinstance(waits, list) and len(waits) == COUNT
          and all(w is None or (type(w) is int and 0 <= w < 100_000_000_000) for w in waits), 'Invalid CPU queue evidence')
  slow = calls.index(max(calls))
  valid = [w for w in waits if w is not None]
  return dict(samples=len(valid), slowest_pair=slow+1,
              at_slowest_ms=None if waits[slow] is None else waits[slow]/1e6,
              max_ms=max(valid)/1e6 if valid else None)


def verify_split(report, row, expected):
  require(isinstance(row, dict), 'Missing split screen')
  if row.get('status') in ('insufficient_headroom', 'unsupported_arch', 'unrecognized_export'):
    require(set(row) == {'status'}, 'Inconsistent split screen')
    report['arm_split'] = dict(status=row['status'], bit_exact=False)
    return
  times, peaks = row.get('ns'), row.get('stage_max_ms')
  require(row.get('status') == 'measured' and isinstance(times, list) and len(times) == COUNT
          and all(type(n) is int and 0 < n < 60_000_000_000 for n in times)
          and isinstance(peaks, list) and len(peaks) == 4 and all(v.valid_peak(t) and 0 < t <= max(times)/1e6+.001 for t in peaks),
          'Invalid split timing')
  checked = report['arm_split'] = dict(status='measured', bit_exact=False, stage_max_ms=peaks, first_ms=times[0]/1e6,
                                      mean_ms=sum(times)/COUNT/1e6, max_ms=max(times)/1e6,
                                      over_50ms=sum(t > 50_000_000 for t in times))
  if 'main_queue_ns' in row:
    checked['main_queue'] = queue_summary(row['main_queue_ns'], times)
  if report.get('tail2') or 'policy_tail_rows' in row:
    rows = row.get('policy_tail_rows')
    require(type(rows) is int and rows == (2 if report.get('tail2') else 9)
            and (rows == 9 or report.get('cubes') is True), 'Invalid policy tail proof')
    checked['policy_tail_rows'] = rows
  if report.get('cubes') or 'widened_cubes' in row:
    counts = row.get('widened_cubes')
    require(counts == ([2, 3, 10] if report.get('cubes') else []) and all(type(n) is int for n in counts)
            and (not counts or (report.get('bind_late') and report.get('bind_policy'))), 'Invalid widened cube proof')
    checked['widened_cubes'] = counts
  if report.get('bind_policy') or 'policy_weights' in row:
    cpu, means = row.get('process_ns'), row.get('stage_mean_ms')
    require(type(row.get('policy_weights')) is int and row['policy_weights'] == (43 if report.get('bind_policy') else 0)
            and type(row.get('setup_ns')) is int and 0 < row['setup_ns'] < 60_000_000_000
            and isinstance(cpu, list) and len(cpu) == COUNT and all(type(n) is int and 0 < n < 360_000_000_000 for n in cpu)
            and isinstance(means, list) and len(means) == 4 and all(v.valid_peak(n) and 0 < n <= peak for n, peak in zip(means, peaks, strict=True)),
            'Invalid split binding receipt')
    checked.update(policy_weights=row['policy_weights'], stage_mean_ms=means, setup_ms=row['setup_ns']/1e6,
                   mean_process_cpu_ms=sum(cpu)/COUNT/1e6)
    if report.get('bind_late') or 'late_weights' in row:
      stages = row.get('worst_stages_ms')
      require(type(row.get('late_weights')) is int and row['late_weights'] == (8 if report.get('bind_late') else 0)
              and isinstance(stages, list) and len(stages) == 4
              and all(v.valid_peak(n) and 0 < n <= peak for n, peak in zip(stages, peaks, strict=True))
              and sum(stages) <= checked['max_ms']+.001 and 'prime_ns' in row, 'Invalid late vision evidence')
      checked.update(late_weights=row['late_weights'], worst_stages_ms=stages)
    if 'prime_ns' in row:
      prime = row['prime_ns']
      require(type(prime) is int and (0 < prime < 60_000_000_000 if report.get('bind_policy') else prime == 0),
              'Invalid ARM priming duration')
      checked.update(prime_ms=prime/1e6, worst_frame=times.index(max(times))+1, measured_frames=COUNT)
  if 'stage_ns' in row or 'caller_ns' in row or report.get('boot_first'):
    matrix, caller = row.get('stage_ns'), row.get('caller_ns')
    require('stage_mean_ms' in checked and 'main_queue' in checked and 'prime_ms' in checked
            and isinstance(matrix, list) and len(matrix) == 4 and isinstance(caller, list) and len(caller) == COUNT
            and all(type(t) is int and 0 < t <= wall+100_000 for t, wall in zip(caller, times, strict=True))
            and all(isinstance(stage, list) and len(stage) == COUNT and all(type(t) is int and t > 0 for t in stage)
                    for stage in matrix), 'Invalid split frame timings')
    peak = times.index(max(times))
    sums = [sum(parts) for parts in zip(*matrix, strict=True)]
    require(all(total <= wall for total, wall in zip(sums, times, strict=True))
            and [max(stage)/1e6 for stage in matrix] == peaks
            and [stage[peak]/1e6 for stage in matrix] == row.get('worst_stages_ms')
            and all(abs(sum(stage)/COUNT/1e6-mean) <= .00000051
                    for stage, mean in zip(matrix, checked['stage_mean_ms'], strict=True)),
            'Inconsistent split frame timings')
    checked.update(p95_ms=sorted(times)[-2]/1e6, main_cpu_at_slowest_ms=caller[peak]/1e6,
                   outside_stages_at_slowest_ms=(times[peak]-sums[peak])/1e6,
                   slowest_stage_pairs=[stage.index(max(stage))+1 for stage in matrix],
                   over_budget_pairs=[i+1 for i, t in enumerate(times) if t > 50_000_000])
  require(row.get('first_changed_input_index') == {}, 'Split CPU input drift')
  require(row.get('sha256') == hashlib.sha256(expected).hexdigest() and row.get('comparison') == report['cpu_comparison'],
          'Split CPU output drift')
  checked['bit_exact'] = True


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
  # Timing, binding and input diagnostics must survive a numerical veto.
  binding, calls = info.get('cpu_binding'), info.get('bound_ns')
  require(isinstance(binding, dict) and isinstance(binding.get('first_changed_input_index'), dict), 'Missing CPU binding evidence')
  cpus, threads = binding.get('cpus'), binding.get('threads')
  changed = binding['first_changed_input_index']
  require(type(threads) is int and threads == binding_threads(cpus) and binding.get('same_session') is (threads == 2)
          and type(binding.get('checked_inputs')) is int and binding['checked_inputs'] == COUNT
          and all(k in (*IMAGES, 'features_buffer', 'desire_pulse', 'traffic_convention', 'action_t') and
                  type(i) is int and 0 <= i < COUNT for k, i in changed.items()), 'Unverified CPU comparison policy')
  report['cpu_binding'] = dict(cpus=cpus, threads=threads, same_session=binding['same_session'],
                               checked_inputs=COUNT, first_changed_input_index=changed)
  require(isinstance(calls, list) and len(calls) == COUNT and all(type(t) is int and 0 < t < 60_000_000_000 for t in calls),
          'Missing per-frame CPU time')
  report['bound_cpu_ms'] = dict(first=calls[0]/1e6, mean=sum(calls)/COUNT/1e6, maximum=max(calls)/1e6,
                                over_50ms=sum(t > 50_000_000 for t in calls))
  if 'main_queue_ns' in info:
    report['jetson_main_queue'] = queue_summary(info['main_queue_ns'], calls)
  report['different_output_indices'] = np.flatnonzero((expected.view('<u2') != actual.view('<u2')).any(axis=1)).tolist()
  if 'panel_window' in info:
    report['cpu_hud'] = hud_writes(info['panel_window'])
  require(comparison['different_values'] == 0, 'CPU output drift')
  require(not changed, 'CPU input drift')
  report['cpu_bit_exact'] = True
  report['verified_recovery_cases'] = verify_cpu_recovery(info['recovery'], [row.tobytes() for row in expected[:4]])
  require(info['recovery']['binding_cpus'] == cpus and info['recovery']['binding_threads'] == threads, 'CPU changed before recovery')
  report['isolated_recovery_verified'] = True
  require(report.get('parallel_model_frame') and report['cpu_frames'] == COUNT, 'No concurrent local model frame observed')
  report['local_model_overlap_observed'] = True
  if 'host_usb' in info:
    usb = info['host_usb']
    require(isinstance(usb, dict), 'Invalid USB observation')
    if usb.get('status') == 'observed':
      require(all(type(usb.get(k)) is bool for k in ('usb1', 'usbfs_rw', 'superspeed'))
              and type(usb.get('ai_interfaces')) is int and 0 <= usb['ai_interfaces'] <= 255, 'Invalid host USB flags')
      report['host_usb'] = {k: usb[k] for k in ('status', 'usb1', 'usbfs_rw', 'superspeed', 'ai_interfaces')}
      if 'ai3_socket' in usb:
        require(type(usb['ai3_socket']) is bool, 'Invalid AI3 socket observation')
        report['host_usb']['ai3_socket'] = usb['ai3_socket']
      if 'ai3_state' in usb or 'image' in usb:
        access, files = usb.get('ai3_state'), usb.get('image')
        require(access in ('missing', 'unreadable', 'invalid_socket', 'account_mismatch', 'present')
                and usb.get('ai3_socket') is (access == 'present') and isinstance(files, dict)
                and files.keys() == {'program', 'broker', 'unit', 'wants'}
                and all(v in ('missing', 'unreadable', 'unexpected', 'present') for v in files.values()), 'Invalid AI3 image observation')
        uid = usb.get('worker_uid')
        require(type(uid) is int and 0 <= uid < 2**32-1 and (access != 'present' or 1000 <= uid < 65534), 'Bad worker account')
        report['host_usb'].update(ai3_state=access, image=files, worker_uid=uid)
    else:
      require(usb.get('status') == 'unverified', 'Unknown USB observation')
      report['host_usb'] = dict(status='unverified')
    launch = info.get('hud_launch', {'source': 'unverified'})
    require(launch in ({'source': 'unverified'}, {'source': 'no_override'})
            or (isinstance(launch, dict) and set(launch) == {'source', 'fps'} and launch['source'] == 'explicit'
                and type(launch['fps']) is int and 1 <= launch['fps'] <= 120), 'Invalid HUD launch observation')
    report['hud_launch'] = launch
  if report.get('screen_split'):
    verify_split(report, info.get('arm_split'), expected)


def boot_blockers(bulk, host):
  for board, obs, extra in (('comma', bulk, 'opt_in'), ('jetson', host, 'broker')):
    expected = dict.fromkeys(('unit', 'program', 'wants', extra), 'present')
    if obs.get('image') != expected:
      yield board+'_boot_image_unverified'
  uid = host.get('worker_uid')
  if type(uid) is not int or not 1000 <= uid < 65534 or host.get('ai3_state') != 'present':
    yield 'host_ai3_account_unverified'


def boot_environment(root=Path('/')):
  """Non-identifying installation facts. Never authorize activation from this snapshot."""
  import re
  def read(name, limit=4096):
    try:
      with (root/name).open('rb') as src:
        data = src.read(limit+1)
      return data.decode('ascii').strip('\0\n ') if len(data) <= limit else ''
    except (OSError, UnicodeError):
      return ''

  release = re.match(r'# R(\d+) \(release\), REVISION: ([0-9.]+)(?:,|$)', read('etc/nv_tegra_release'))
  model = read('proc/device-tree/model', 128)
  kernel = read('proc/sys/kernel/osrelease', 128)
  try:
    state = json.loads(read('run/carrot-storage.json'))
  except (ValueError, RecursionError):
    state = None
  mounts = {}
  for line in read('proc/self/mountinfo', 524288).splitlines():
    fields = line.split()
    if len(fields) < 10 or '-' not in fields[6:]:
      continue
    sep = fields.index('-', 6)
    if sep+3 >= len(fields):
      continue
    point, flags, fs, source = fields[4], fields[5].split(','), fields[sep+1], fields[sep+2]
    if point in mounts:
      mounts[point] = None  # Stacked mounts cannot establish the effective options.
      continue
    mounts[point] = dict(fs=fs if fs in ('ext4', 'tmpfs', 'overlay', 'squashfs', 'vfat') else 'other',
                         source=source if re.fullmatch(r'/dev/(?:mmcblk\d+|nvme\d+n\d+)(?:p\d+)?', source) else None,
                         mode='ro' if 'ro' in flags else 'rw' if 'rw' in flags else None)
  layout = {}
  for name in ('/', '/etc', '/usr', '/run', '/data', '/run/carrot-data', '/opt/carrot-jetlink', '/var/lib/extensions'):
    nearest = next((str(p) for p in (Path(name), *Path(name).parents) if str(p) in mounts), None)
    layout[name] = dict(own_mount=nearest == name, **(mounts.get(nearest) or {}))
  return dict(model=model if re.fullmatch(r'(?:NVIDIA )?Jetson [A-Za-z0-9 +()._-]+', model) else None,
              l4t='.'.join(release.groups()) if release else None,
              kernel=kernel if re.fullmatch(r'[a-zA-Z0-9.+_-]+', kernel) else None,
              storage_marker=(state.get('state') == 'protected' and state.get('system_read_only') is True)
              if isinstance(state, dict) else None, mounts=layout,
              python3=(root/'usr/bin/python3').is_file(), systemd=(root/'run/systemd/system').is_dir(),
              sysext_unit=(root/'usr/lib/systemd/system/systemd-sysext.service').is_file(),
              sysext_wanted=(root/'etc/systemd/system/sysinit.target.wants/systemd-sysext.service').is_symlink())


def loaded_unit(unit, *, detail=False):
  import subprocess
  # Properties.Get on already loaded units only. Do not ask PID 1 to load a unit.
  path = '/org/freedesktop/systemd1/unit/'+unit.replace('-', '_2d').replace('.', '_2e')
  def get(group, **props):
    args = ['/usr/bin/busctl', '--system', '--auto-start=no', '--json=short', 'get-property',
            'org.freedesktop.systemd1', path, 'org.freedesktop.systemd1.'+group, *props]
    raw = subprocess.check_output(args, timeout=2, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True,
                                  env={'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'})
    values = {}
    for (field, kind), line in zip(props.items(), raw.splitlines(), strict=True):
      record = json.loads(line)
      if not isinstance(record, dict) or record.get('type') != kind:
        raise ValueError('Invalid property type')
      value = record['data']
      if type(value) is not {'as': list, 't': int, 'u': int, 's': str}[kind]:
        raise ValueError('Invalid property')
      values[field] = value
    return values
  values = get('Unit', FragmentPath='s', DropInPaths='as', ActiveState='s', ActiveEnterTimestampMonotonic='t',
               Wants='as', After='as')
  if unit.endswith('.service'):
    extra = dict(Result='s', ExecMainExitTimestampMonotonic='t', User='s') if detail else {}
    values.update(get('Service', MainPID='u', ExecMainStartTimestampMonotonic='t', **extra))
  return values


def registration_requirements(board, root=Path('/')):
  """Report only fixed offline prerequisites. No writes, guest execution or account data."""
  import stat
  vendor = 'usr/lib/systemd/system-generators'
  required = {vendor: 'directory', vendor+'/systemd-fstab-generator': 'program', 'usr/bin/busctl': 'program'}
  result = dict(vendor='unknown', backing='unknown', issues={}, modes={})
  verified = {}
  if board == 'comma':
    if __package__:
      from . import parked_stock
    else:
      import parked_stock
    required['usr/comma'] = 'directory'
    required.update({key: 'program' if mode & 0o100 else 'file' for key, (mode, _, _) in parked_stock.USB.items()})
    try:
      result['stock_layout'] = parked_stock.identities(root)
    except (OSError, ValueError):
      result['stock_layout'] = 'unverified'
    if result['stock_layout'] == 'factory_seven':
      verified = parked_stock.USB
  else:
    service = 'etc/systemd/system/carrot-jetlink-update-apply.service'
    required.update({service: 'file', service+'.d/storage.conf': 'file'})
  for key, kind in required.items():
    path = root/key
    try:
      if any(not stat.S_ISDIR((root/p).lstat().st_mode) for p in reversed(Path(key).parents)):
        result['issues'][key] = 'indirect'
        continue
      item = path.lstat()
      result['modes'][key] = f'{stat.S_IMODE(item.st_mode):04o}'
      factory = (key in verified and item.st_gid == 0 and stat.S_IMODE(item.st_mode) == verified[key][0]
                 and item.st_size == verified[key][1] and item.st_nlink == 1)
      if not (stat.S_ISDIR if kind == 'directory' else stat.S_ISREG)(item.st_mode):
        result['issues'][key] = 'wrong_type'
      elif item.st_uid or (item.st_mode & 0o022 and not factory):
        result['issues'][key] = 'untrusted_metadata'
      elif kind == 'program' and (item.st_mode & 0o6000 or not item.st_mode & 0o100 or not item.st_size):
        result['issues'][key] = 'bad_executable'
      elif key == vendor:
        block = root/f'sys/dev/block/{os.major(item.st_dev)}:{os.minor(item.st_dev)}'
        if block.is_dir():
          result['backing'] = 'mapped' if (block/'dm').exists() else 'partition' if (block/'partition').is_file() else 'other'
        flags = os.statvfs(path).f_flag
        result['vendor'] = 'noexec' if flags & os.ST_NOEXEC else 'ro' if flags & os.ST_RDONLY else 'rw_unproven'
    except FileNotFoundError:
      result['issues'][key] = 'missing'
    except OSError:
      result['issues'][key] = 'unavailable'
  return result


def boot_order(board, root=Path('/')):
  """Positive evidence needs PID 1's loaded fragment, dependency and current activation times."""
  import stat
  import subprocess
  comma = board == 'comma'
  name, parent = ('nexo-fe-parked.service', 'adbd.service') if comma else ('nexo-fe-ai3.socket', 'sockets.target')
  row = dict(verified=False, generators=[], reason='generator_missing')
  try:
    for base in ('etc', 'usr/lib', 'run', 'usr/local/lib'):
      path = root/base/'systemd/system-generators/nexo-fe-boot'
      try:
        info = path.lstat()
      except FileNotFoundError:
        continue
      if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o022 or not info.st_mode & 0o100 or info.st_uid:
        return dict(row, reason='generator_untrusted')
      row['generators'].append(base)
      if base == 'usr/lib':
        # The staged vendor entry is the only persistent origin for this pair.
        # Validate the installed bytes, not just a name and an executable bit.
        if stat.S_IMODE(info.st_mode) != 0o755 or info.st_gid or not 0 < info.st_size <= 65536:
          return dict(row, reason='generator_metadata')
        ancestor = path.parent
        while True:
          st = ancestor.lstat()
          if not stat.S_ISDIR(st.st_mode) or st.st_uid or st.st_mode & 0o022:
            return dict(row, reason='generator_parent')
          if ancestor == root:
            break
          ancestor = ancestor.parent
        with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
          if not os.path.samestat(info, os.fstat(stream.fileno())):
            return dict(row, reason='generator_changed')
          raw = stream.read(65537)
          end = path.lstat()
          if not os.path.samestat(info, end) or end.st_ctime_ns != info.st_ctime_ns or len(raw) != info.st_size:
            return dict(row, reason='generator_changed')
        if not comma:
          uid = os.geteuid()
          if not 1000 <= uid < 65534:
            return dict(row, reason='generator_account')
          for pattern in (br'\nhandoff(%s)\n', br'\nSocketUser=%s\n'):
            tag = pattern % str(uid).encode()
            if raw.count(tag) != 1:
              return dict(row, reason='generator_account')
            raw = raw.replace(tag, pattern % b'<uid>')
        pin = ('a893886ccfd44da00ad62878dbea965acb375527870fa29fd6922d67dd7fdac2' if comma else
               'c341e40fdc98190865d7652a6e7a1c55e3179bf38536af338017d302fb721ee7')
        if hashlib.sha256(raw).hexdigest() != pin:
          return dict(row, reason='generator_mismatch')
        row.update(registration='vendor', registration_ctime_ns=info.st_ctime_ns)
    target = loaded_unit(parent)
    started = int(target['ExecMainStartTimestampMonotonic' if comma else 'ActiveEnterTimestampMonotonic'])
    row.update(target_us=started, target_active=target['ActiveState'] == 'active',
               dependency=name in target['Wants'], after=name in target['After'])
    if not row['generators']:
      # Read only the stock units. A writable overlay or a sysext binary does not
      # establish that it can provide a persistent generator before this target.
      for key, unit in (('stock', 'adb-param-watcher.service' if comma else 'carrot-protected-storage.service'),
                        ('extension', 'systemd-sysext.service')):
        try:
          facts = loaded_unit(unit)
          row[key] = dict(loaded=bool(facts['FragmentPath']), active=facts['ActiveState'] == 'active',
                          start_us=int(facts['ExecMainStartTimestampMonotonic']))
        except (OSError, KeyError, ValueError, subprocess.SubprocessError):
          row[key] = None
      return row
    if len(row['generators']) != 1:
      return dict(row, reason='generator_conflict')
    if row['generators'] != ['usr/lib']:
      return dict(row, reason='vendor_registration_missing')
    unit = loaded_unit(name)
    if (unit['FragmentPath'] != '/run/systemd/generator/'+name or unit['DropInPaths'] or target['DropInPaths']
        or not row['dependency'] or not row['after']):
      return dict(row, reason='wrong_unit_or_order')
    entered = int(unit['ActiveEnterTimestampMonotonic'])
    if unit['ActiveState'] != 'active' or target['ActiveState'] != 'active' or not 0 < entered <= started:
      return dict(row, reason='activation_unconfirmed')
    if comma:
      row['pid'] = int(unit['MainPID'])
      if row['pid'] <= 1:
        return dict(row, reason='owner_not_running')
    return dict(row, verified=True, reason='ordered', unit_us=entered)
  except (OSError, KeyError, ValueError, subprocess.SubprocessError):
    return dict(row, reason='unit_unavailable')


def startup_routes(board, environment, root=Path('/')):
  """Observe the stock loaders. No registry, descriptor or transport authority is derived here."""
  import stat
  import subprocess

  def unit(name):
    try:
      return loaded_unit(name, detail=True)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
      return {}

  def pin(key, expected):
    # Compare only known files. Never import, execute or return updater contents.
    path = root/key
    try:
      for parent in reversed(Path(key).parents):
        if not stat.S_ISDIR((root/parent).lstat().st_mode):
          return 'indirect'
      info = path.lstat()
      # Distinguish a metadata rejection from a content mismatch without
      # opening an unexpected path or exporting its contents.
      if not stat.S_ISREG(info.st_mode):
        return 'not_regular'
      if info.st_mode & 0o002:
        return 'other_writable'
      if info.st_mode & 0o020:
        return 'group_writable'
      if not 0 < info.st_size <= 131072:
        return 'empty' if info.st_size == 0 else 'oversize'
      with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as src:
        if not os.path.samestat(info, os.fstat(src.fileno())):
          return 'changed'
        data = src.read(131073)
        end = path.lstat()
        if not os.path.samestat(info, end) or info.st_ctime_ns != end.st_ctime_ns or info.st_size != len(data):
          return 'changed'
        return 'match' if hashlib.sha256(data).hexdigest() == expected else 'different'
    except FileNotFoundError:
      return 'missing'
    except OSError:
      return 'unavailable'

  def start(u):
    return u.get('ExecMainStartTimestampMonotonic', 0)

  def active(u):
    return u.get('ActiveState') == 'active' and u.get('Result') == 'success' and start(u) > 0

  def storage(path):
    mount = environment['mounts'].get(path, {})
    return mount.get('fs') == 'ext4' and mount.get('mode') == 'rw' and mount.get('own_mount') is True

  def lookup(base):
    # A mount over just this subdirectory can differ from /etc or /usr.
    # Executable rw storage alone is not evidence it persists, or is available to PID 1 early enough.
    directory = root/base/'systemd/system-generators'
    try:
      info = directory.lstat()
      if not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode & 0o022 or directory.resolve(strict=True) != directory:
        return 'unexpected'
      flags = os.statvfs(directory).f_flag
      return 'noexec' if flags & os.ST_NOEXEC else 'read_only' if flags & os.ST_RDONLY else 'rw_unproven'
    except FileNotFoundError:
      return 'absent'
    except OSError:
      return 'unavailable'

  directories = {base: lookup(base) for base in ('etc', 'usr/local/lib', 'usr/lib')}
  if board == 'comma':
    launch, watcher, adb = map(unit, ('comma.service', 'adb-param-watcher.service', 'adbd.service'))
    service = pin('usr/lib/systemd/system/comma.service', 'eb5b82d979b5e94cdf2f089736a9d72e1b72cd08a465393405fb1c24057248bb')
    script = pin('usr/comma/comma.sh', 'bcba2b336cf0ca852786f8a58bbce407e0e9fe952c26fc5d903f6d9a34b44b4f')
    # tmux starts asynchronously. Neither the unit start nor exit timestamps imply continue.sh is ready.
    known = (active(launch) and active(adb) and 0 < start(watcher) <= start(adb)
             and watcher.get('Result') == 'success' and launch.get('User') == 'comma'
             and launch.get('FragmentPath') in ('/usr/lib/systemd/system/comma.service', '/lib/systemd/system/comma.service')
             and not any(x.get('DropInPaths') for x in (launch, watcher, adb)) and service == script == 'match')
    return dict(generator_dirs=directories, service=service, launcher=script, stock_async=known, data_mount=storage('/data'),
                launch_us=start(launch), watcher_us=start(watcher), adbd_us=start(adb),
                watcher_after_launch='comma.service' in watcher.get('After', ()), adbd_after_launch='comma.service' in adb.get('After', ()),
                watcher_after_data='data.mount' in watcher.get('After', ()))

  app = 'carrot-jetlink-update-apply.service'
  protection = 'carrot-protected-storage.service'
  apply, ncm, hud, server, sockets, storage_unit = map(unit, (app, 'nexo-jetson-ncm.service', 'carrot-jetlink-hud.service',
                                                             'carrot-jetlink.service', 'sockets.target', protection))
  base = 'opt/carrot-jetlink/'
  bridge = {key: pin(base+'updater/'+key, digest) for key, digest in (
    ('update_host.py', '164a987b92c12f94a4f73e0f88a2d0c4f237c7de6e6318e6e547b0b1ab71f6d6'),
    ('nexo_protected.py', 'f1e62cfcbbdb50802b102e241adf3c916aed05eb3393c5a60cecc1ca7b3a27ea'),
    ('nexo_ncm.py', 'ec52c70b93fb386d5333f799b7283a8221e5cc11a105517a4a01d4722beec715'))}
  fragment = 'etc/systemd/system/'+app
  service = pin(fragment, '6016ba1d397dce8fb336a844beb778e51846573cf0f496d5a9d8c562edc0097f')
  override = fragment+'.d/storage.conf'
  storage_pin = pin(override, '0061c8e005589a14985717fd59656020359a089b65f6943061e4de41ff9589d9')
  storage_done = storage_unit.get('ExecMainExitTimestampMonotonic', 0)
  try:
    (root/base/'updates/nexo-install-transaction.json').lstat()
    idle = False
  except FileNotFoundError:
    config = root/base/'updates/nexo-ncm.json'
    idle = config.is_file() and not config.is_symlink()
  except OSError:
    idle = False
  done = apply.get('ExecMainExitTimestampMonotonic', 0)
  sock = sockets.get('ActiveEnterTimestampMonotonic', 0)
  data = storage('/opt/carrot-jetlink')
  observed = (environment.get('storage_marker') is True and environment.get('l4t') == '36.4.7' and data and idle
              and set(bridge.values()) == {'match'} and service == 'match' and apply.get('FragmentPath') == '/'+fragment
              and storage_pin == 'match' and apply.get('DropInPaths') == ['/'+override] and protection in apply['After']
              and active(storage_unit) and 0 < start(storage_unit) <= storage_done <= start(apply) and not ncm.get('DropInPaths')
              and ncm.get('FragmentPath') == '/run/systemd/system/nexo-jetson-ncm.service'
              and all(active(u) for u in (apply, ncm, hud, server)) and app in hud['After'] and app in server['After']
              and 0 < start(apply) <= start(ncm) <= done <= min(start(hud), start(server)))
  return dict(generator_dirs=directories, service=service, bridge=bridge, storage_dropin=storage_pin, storage_exit_us=storage_done,
              data_mount=data, ncm_config_without_transaction=idle, apply_us=start(apply),
              apply_exit_us=done, ncm_us=start(ncm), hud_us=start(hud), server_us=start(server), sockets_us=sock,
              data_restore_observed=observed, sockets_after_apply=app in sockets.get('After', ()),
              sockets_already_active=sockets.get('ActiveState') == 'active' and 0 < sock <= start(apply))


def boot_host_source(*, inventory=False, order=False, routes=False):
  """Read the existing Jetson route and interface only. No model, broker connection or frame input."""
  require(not routes or (inventory and not order), 'Startup routes require a passive inventory')
  return f"""import hashlib, json, os, sys
from pathlib import Path
root = Path({str(ROOT)!r})
release = (root/'current').resolve(strict=True)
sys.path.insert(0, str(release))
{''.join(inspect.getsource(f) for f in (require, v.usb_interface, pinned_boot_file, image_files, ai3_state, host_usb_status, bulk_target))}
iface = usb_interface()
net = Path('/sys/class/net')/iface/'device'
row = host_usb_status(net, {FE_IDS!r})
try:
  row['interface3'] = bulk_target(net, {FE_IDS!r})[2:4] == (1, 3)
except (OSError, ValueError):
  row['interface3'] = False
{inspect.getsource(boot_environment) if inventory else ''}
{'row.update(environment=boot_environment())' if inventory else ''}
{inspect.getsource(loaded_unit) if order or routes else ''}
{inspect.getsource(startup_routes) if routes else ''}
{"row.update(routes=startup_routes('jetson', row['environment']))" if routes else ''}
{inspect.getsource(registration_requirements) if order and inventory else ''}
{"row.update(prerequisites=registration_requirements('jetson'))" if order and inventory else ''}
{inspect.getsource(boot_order) if order else ''}
{"row.update(order=boot_order('jetson'))" if order else ''}
require(usb_interface() == iface and (root/'current').resolve(strict=True) == release, 'Jetson changed')
print(json.dumps(row))
"""


def boot_first(report, owner):
  report['phase'] = 'boot_pair'
  row = report['boot_check'] = dict(ready=False, host_checked=False)
  if not (owner and report['bulk'].get('boot_observed') is True and owner.get('scope') == 'fe_parked_transport_v1'
          and report['bulk'].get('image') == dict.fromkeys(('unit', 'program', 'opt_in', 'wants'), 'present')):
    row['blocked'] = 'comma_boot_or_mapping'
    print('콤마4 부팅 파일 또는 이번 부팅의 AI 전용 매핑이 없습니다. SSH 접속과 촬영 없이 종료합니다.', flush=True)
    raise ValueError('Parked boot owner required')


def boot_peer_command(inventory, order, routes):
  # Only build immutable source on the local reader. Keep the destination,
  # route checks, SSH session and vehicle observations on the controller.
  source = boot_host_source(inventory=inventory, order=order, routes=routes)
  return str(v.ROOT/'venv/bin/python')+' -I -B -c '+shlex.quote(source)


def read_boot_peer(report, row, args, check, pool, *, inventory=False):
  program = guarded_read(report, 'boot_peer_program', check, boot_peer_command, inventory,
                         report.get('roundtrip_requested', False), report.get('routes_requested', False), pool=pool)
  command = args+[program]
  guarded_read(report, 'boot_route', check, probe.require_usb_route, 'usb0', pool=pool)
  row['ncm'] = {}
  with protected_ncm(report['ncm_start'], check, row['ncm'], pool) as guard:
    guard()
    deadline = time.monotonic()+12
    with probe.child(command) as peer:
      if inventory:
        report['ssh_started'] = True
      peer.stdin.close()
      host = finish_peer(peer, guard, deadline)
  require(isinstance(host, dict), 'Malformed boot inventory')
  row['host_checked'] = True
  row['host'] = {key: host.get(key) for key in ('status', 'image', 'ai3_state', 'worker_uid', 'usb1', 'superspeed', 'interface3', 'ai_interfaces')}
  return host


def inspect_boot(report, args, check, pool, owner=None):
  report['phase'] = 'boot_inventory'
  row = report['inventory'] = dict(host_checked=False)
  row['comma'] = guarded_read(report, 'local_environment', check, boot_environment, pool=pool)
  if report.get('routes_requested'):
    row['routes'] = dict(comma=guarded_read(report, 'comma_routes', check, startup_routes, 'comma', row['comma'], pool=pool))
  host = read_boot_peer(report, row, args, check, pool, inventory=True)
  require(isinstance(host.get('environment'), dict) and isinstance(host['environment'].get('mounts'), dict),
          'Missing Jetson environment')
  row['jetson'] = host['environment']
  if report.get('routes_requested'):
    require(isinstance(host.get('routes'), dict) and all(type(host['routes'].get(k)) is bool for k in
            ('data_restore_observed', 'sockets_already_active')), 'Missing route report')
    row['routes']['jetson'] = host['routes']
  row['blocked'] = list(boot_blockers(report['bulk'], host))
  if not report['bulk'].get('boot_observed'):
    row['blocked'].append('comma_mapping_unverified')
  if host.get('interface3') is not True:
    row['blocked'].append('jetson_interface3_unverified')
  if host.get('usb1') is not True or host.get('superspeed') is not True or type(host.get('ai_interfaces')) is not int or host['ai_interfaces'] != 1:
    row['blocked'].append('jetson_usb_unverified')
  guarded_read(report, 'end_route', check, probe.require_usb_route, 'usb0', pool=pool)
  row['kept'] = v.home_preservation(report['ncm_start'], guarded_read(report, 'end_ncm', check, v.home_ncm_snapshot, pool=pool))
  require(row['kept']['same_listener'] and row['kept']['same_usb0'], 'Inventory NCM or 7000 changed')
  require(host.get('status') == 'observed', 'Unverified Jetson USB parent')
  check()
  if report.get('roundtrip_requested'):
    order = row['order'] = dict(comma=guarded_read(report, 'comma_order', check, boot_order, 'comma', pool=pool),
                                jetson=host.get('order'))
    if report.get('registration_only') or (host.get('prerequisites') and not all(
        isinstance(o, dict) and o.get('verified') is True for o in order.values())):
      row['prerequisites'] = dict(comma=guarded_read(report, 'local_prerequisites', check, registration_requirements, 'comma', pool=pool),
                                  jetson=host.get('prerequisites'))
      require(isinstance(row['prerequisites']['jetson'], dict), 'Missing Jetson prerequisite report')
    if report.get('registration_only'):
      # Never promote a missing local registration into transfer authority in the same invocation.
      row['blocked'].append('comma_registration_missing_at_start')
    for board, value in order.items():
      if not isinstance(value, dict) or value.get('verified') is not True:
        row['blocked'].append(board+'_boot_order_unverified')
    if not owner or order['comma'].get('pid') != owner.get('pid'):
      row['blocked'].append('owner_pid_unverified')
    if host.get('ai3_socket') is not True:
      row['blocked'].append('ai3_socket_unverified')
    if row['jetson'].get('storage_marker') is not True or row['jetson'].get('l4t') != '36.4.7':
      row['blocked'].append('protected_jetson_unverified')
    if row['blocked']:
      report.update(status='boot_roundtrip_blocked', phase='boot_order')
      return
    return boot_roundtrip(report, owner, args, check, pool)
  report.update(status='inventory_observed', phase='complete')


def answer_boot_challenge(link, key):
  from openpilot.selfdrive.modeld.jetlink.protocol import Msg
  until = time.perf_counter_ns()+OUTAGE_MS*1_000_000
  packet = usb_receive(link, key, Msg.INFER_REQ, 1, 16319, timeout=bulk_remaining(until))
  require(len(packet) == 16319, 'Short boot challenge')
  usb_send(link, key, Msg.INFER_RESP, 1, hashlib.sha256(packet).digest(), timeout=bulk_remaining(until))
  bulk_remaining(until)


def boot_echo_host(expected_uid, expected_activation):
  """Restricted transport only. No model, camera, device reset or socket permission changes."""
  import resource
  import signal
  signal.alarm(12)
  resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
  os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
  with protected_host() as (_, iface, _, check):
    def confirm():
      check()
      order = boot_order('jetson')
      require(order['verified'] and ai3_socket() and usb_interface() == iface and
              set(image_files('jetson', verify=True).values()) == {'present'}, 'Jetson boot changed')
      return order
    order = confirm()
    require(os.geteuid() == expected_uid and order['unit_us'] == expected_activation, 'Jetson changed before AI3 open')
    with bulk_host(FE_IDS) as link:
      require(link.interface == 3, 'Unexpected AI interface')
      key = os.urandom(32)
      check()
      require(os.write(1, b'K'+key) == 33, 'Incomplete boot handshake')
      answer_boot_challenge(link, key+b'fe-boot')
    require(confirm() == order, 'AI socket restarted')
  print(json.dumps(dict(closed=True, interface=3, order=order, uid=os.geteuid())))


def echo_source(uid, activation):
  # Keep the remote program independent of the inference and image upload workers.
  require(type(uid) is int and 1000 <= uid < 65534 and type(activation) is int and activation > 0, 'Missing AI3 identity')
  source = 'import os, sys, json, hashlib, fcntl, time\nfrom pathlib import Path\nfrom contextlib import contextmanager\n'
  source += f'ROOT=Path({str(ROOT)!r})\nMODEL={MODEL!r}\nRESIDENT_MIN={RESIDENT_MIN!r}\n'
  source += f'FE_IDS={FE_IDS!r}\nJETSON_AI_FD=True\nOUTAGE_MS={v.OUTAGE_MS}\n'
  source += '\n'.join(inspect.getsource(f) for f in (
    require, take_research_lock, usb_interface, protected_host, pinned_boot_file, image_files, loaded_unit, boot_order, ai3_state,
    ai3_socket, parked_fd, bulk_target, bulk_host, v.usb_tag, usb_send, usb_receive, v.bulk_remaining, answer_boot_challenge, boot_echo_host))
  return source+f'\nai_usb_fd=parked_fd\nboot_echo_host({uid}, {activation})\n'


def verify_boot_exchange(peer, guard, deadline, evidence, confirm):
  nonce = os.urandom(16319)
  with v.bulk_io(FE_IDS, read_boot_key(peer, guard, deadline)) as exchange:
    confirm()
    guard()
    start = time.perf_counter_ns()
    until = start+min(50_000_000, int((deadline-time.monotonic())*1e9))
    require(until > start, 'Expired boot grant')
    reply = exchange(1, nonce, until)
    require(reply == hashlib.sha256(nonce).digest(), 'Boot echo mismatch')
    elapsed = time.perf_counter_ns()-start
    require(0 < elapsed <= 50_000_000 and time.monotonic() < deadline, 'Late boot reply')
    evidence.update(request_bytes=len(nonce), reply_bytes=len(reply), elapsed_ns=elapsed)
    guard()
  return finish_peer(peer, guard, deadline)


def read_boot_key(peer, guard, deadline):
  frame = read_exact(peer.stdout.fileno(), 33, guard, deadline)
  require(frame[:1] == b'K', 'Missing AI3 readiness')
  return frame[1:]+b'fe-boot'


def boot_roundtrip(report, owner, args, check, pool):
  report['phase'] = 'boot_roundtrip'
  row = report['inventory']
  order = row['order']
  evidence = report['roundtrip'] = dict(interface=3, ncm={}, closed=False)
  def confirm():
    require(v.bulk_gadget() == FE_IDS and transport_identity() == owner, 'Changed AI3 during boot test')
  def mapping():
    current = dict(request_bulk=True, restricted=True, ncm_start=report['ncm_start'])
    require(guarded_read(report, 'boot_mapping', check, parked_mapping, current, pool=pool) == owner,
            'Changed parked boot mapping')
    require(guarded_read(report, 'boot_service', check, boot_order, 'comma', pool=pool) == order['comma'],
            'Changed parked boot service')
    guarded_read(report, 'boot_route', check, probe.require_usb_route, 'usb0', pool=pool)
  source = guarded_read(report, 'boot_program', check, echo_source, row['host']['worker_uid'], order['jetson']['unit_us'], pool=pool)
  command = args+[str(ROOT/'venv/bin/python')+' -I -B -c '+shlex.quote(source)]
  mapping()
  with protected_ncm(report['ncm_start'], check, evidence['ncm'], pool) as guard:
    guard()
    deadline = time.monotonic()+12
    with probe.child(command) as peer:
      peer.stdin.close()
      receipt = verify_boot_exchange(peer, guard, deadline, evidence, confirm)
    require(isinstance(receipt, dict) and receipt.get('closed') is True and receipt.get('order') == order['jetson']
            and receipt.get('uid') == row['host']['worker_uid'] and receipt.get('interface') == 3,
            'Unconfirmed AI3 close or changed Jetson')
  evidence['closed'] = True
  mapping()
  kept = v.home_preservation(report['ncm_start'], guarded_read(report, 'boot_end', check, v.home_ncm_snapshot, pool=pool))
  require(kept['same_usb0'] and kept['same_listener'] and evidence['ncm']['passed'], 'NCM or 7000 changed')
  check()
  evidence['kept'] = kept
  report.update(status='boot_roundtrip_verified', phase='complete', transport='ffs_bulk', roundtrip_verified=True)


def boot_peer(report, owner, args, check, pool):
  """A separate passive inventory cannot authorize the later descriptor or live trial."""
  report['phase'] = 'boot_pair'
  row = report['boot_check']
  host = read_boot_peer(report, row, args, check, pool)
  blockers = list(boot_blockers(report['bulk'], host))
  if not (host.get('status') == 'observed' and host.get('usb1') is True and host.get('ai3_socket') is True
          and host.get('superspeed') is True and type(host.get('ai_interfaces')) is int and host['ai_interfaces'] == 1
          and host.get('interface3') is True):
    blockers.append('jetson_interface_or_socket')
  if blockers:
    row['blocked'] = blockers
    print('Jetson 부팅 파일, 전용 소켓 또는 USB 인터페이스를 확인할 수 없어 촬영 전에 종료합니다.', flush=True)
    raise ValueError('Jetson boot pair required')
  current = dict(request_bulk=True, restricted=True, ncm_start=report['ncm_start'])
  require(guarded_read(report, 'boot_recheck', check, parked_mapping, current, pool=pool) == owner, 'Parked boot mapping changed')
  kept = v.home_preservation(report['ncm_start'], guarded_read(report, 'boot_listener', check, v.home_ncm_snapshot, pool=pool))
  require(kept['same_usb0'] and kept['same_listener'], 'Boot NCM or 7000 listener changed')
  row['ready'] = True
  print('양쪽 부팅 파일과 인터페이스 3을 확인했습니다. 실제 Bulk 왕복은 다음 단계에서 검사합니다.', flush=True)


def verify_windows(report, result, info, trial):
  if trial is None or trial.next == 0:
    require(info.get('bulk_window') is None, 'Unsolicited Bulk window')
    return
  row = trial.row
  require(trial.next == COUNT+1 and row['frames'] == len(row['slot_ms']) == COUNT
          and all(v.valid_peak(t) and 0 < t <= 50 for t in row['slot_ms'])
          and trial.outputs.digest() == hashlib.sha256(result[:ROW_BYTES]).digest(), 'Bulk timing or original output mismatch')
  hud = hud_writes(info['bulk_window'])
  if report.get('restricted'):
    require(trial.owner.get('scope') == 'fe_parked_transport_v1' and row.get('boot_observed') is True
            and report.get('host_usb', {}).get('ai3_socket') is True and not any(boot_blockers(row, report['host_usb'])),
            'Missing restricted boot proof')
    row['ai3_replay_verified'] = True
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
def preflight_cpu(report, sm, *, upload=False, phase=None):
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
      if not upload:
        report['ssh_launched_ms'] = round((time.monotonic_ns()-start)/1e6, 3)
  try:
    yield launched
  finally:
    rows = report[phase or ('upload_cpu' if upload else 'preflight_cpu')] = {}
    for name, path in tasks.items():
      a, b = initial[name], task_sample(path)
      rows[name] = None
      if a and b and a[0] == b[0] and b[1] >= a[1] and b[2] >= a[2]:
        rows[name] = dict(running_ms=round((b[1]-a[1])/1e6, 3), runqueue_ms=round((b[2]-a[2])/1e6, 3))
    rows['elapsed_ms'] = round((time.monotonic_ns()-start)/1e6, 3)


@lru_cache(maxsize=1)
def decode_display(raw):
  # Cache parsing only. Each check still opens and reads the entire bounded
  # record and re-evaluates both clocks, HELLO and Display Only after close.
  from openpilot.tools.jetson.state import decode_json
  return decode_json(raw, 65536)


def display_peer(link):
  """Judge one bounded Display Only record and its last reply at the same instant."""
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator
  from openpilot.tools.jetson.state import finite
  stats = link.setdefault('display', dict(checks=0, updated_during_read=0, max_read_ms=0., max_peer_age_ms=0.))
  stats['checks'] += 1
  started = time.monotonic()
  try:
    with indicator.DISPLAY_STATUS.open('rb') as stream:
      raw = stream.read(65537)
    record = decode_display(raw)
    stats['parses'] = decode_display.cache_info().misses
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
  return peer.copy() if isinstance(peer, dict) else {}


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


def transport_identity():
  # Never fall through to the bench proof when a parked boot request exists.
  try:
    PARKED_RUN.lstat()
  except FileNotFoundError:
    return v.agnos_owner_proof(3)
  proof = v.agnos_owner_proof(3, run=PARKED_RUN)
  stamp = proof.pop('sampled_ns', None)
  require(proof.get('scope') == 'fe_parked_transport_v1' and proof.get('boot_id') == BOOT_ID.read_text().strip()
          and type(stamp) is int and proof['mapped_since_ns'] <= stamp and 0 <= time.monotonic_ns()-stamp < 1_000_000_000
          and type(proof.get('usb0_ifindex')) is int and proof['usb0_ifindex'] > 0
          and isinstance(proof.get('listeners'), list) and proof['listeners']
          and all(type(i) is int and i > 0 for i in proof['listeners']), 'Expired or invalid boot evidence')
  return proof


def boot_link(owner, before):
  if owner and owner.get('scope') == 'fe_parked_transport_v1':
    require(owner['usb0_ifindex'] == before['usb0_ifindex'] and before['carrier'] is True
            and set(owner['listeners']).intersection(before['port7000_listeners']), 'Boot NCM or 7000 listener changed')


def stock_startup(root=Path('/')):
  # Read-only evidence for an absent function. Never infer a working
  # transport from unit links, even if all links resolve correctly.
  result = {}
  for name in ('comma.service', 'adb-param-watcher.service', 'adb-param-watcher.path'):
    link = root/'etc/systemd/system/multi-user.target.wants'/name
    try:
      ok = link.is_symlink() and link.lstat().st_uid == 0 and link.resolve(strict=True) == root/'usr/lib/systemd/system'/name
      result[name] = 'linked' if ok else 'unverified'
    except (OSError, RuntimeError):
      result[name] = 'unverified'
  return result


def parked_mapping(report):
  row = report['bulk'] = dict(status='not_requested', source='parked_camera_replay', simultaneous_sample=False)
  if not report.get('request_bulk'):
    return None
  if report.get('restricted'):
    row['image'] = image_files('comma', verify=True)
    row['agnos'] = v.agnos_profile()
  try:
    ids = v.bulk_gadget()
    if ids is None:
      row.update(status='no_dedicated_function', usb0_present=True, host_access_checked=False,
                 reason='active_g1_missing_ffs_nexo_ai')
      row['prebind'] = prebind_snapshot()
      if report.get('restricted'):
        row['stock_startup'] = stock_startup()
      row['boot'] = dict(owner_dir=PARKED_RUN.is_dir(), mapping_record=(PARKED_RUN/'mapped.json').is_file())
      return None
    require(ids == FE_IDS, 'Unrecognized USB composite')
    if report.get('restricted') and (set(row['image'].values()) != {'present'} or row['agnos'] != dict(
        version='18.4', setup='18.4', watcher='shared', adbd='18.4', bind_sequence='set_adb_after_adbd')):
      row.update(status='boot_image_unverified', host_access_checked=False)
      return None
    row['owner_proof_required'] = True
    owner = transport_identity()
  except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
    row.update(status='mapping_unverified', reason=type(exc).__name__, host_access_checked=False,
               failed_at='agnos_owner_proof' if row.get('owner_proof_required') else 'active_g1')
    return None
  row['status'] = 'mapped_only'
  if owner.get('scope') == 'fe_parked_transport_v1':
    boot_link(owner, report['ncm_start'])
    row['boot_observed'] = True
  return owner


def prebind_snapshot(root=Path('/sys/kernel/config/usb_gadget/g1'), mount=Path('/dev/ffs-nexo-ai')):
  """Diagnose the missing function without changing a live composite."""
  try:
    config = root/'configs/c.1'
    return dict(bound=bool((root/'UDC').read_text().strip()),
                ncm_link=(config/'ncm.0').is_symlink(), adb_link=(config/'ffs.adb').is_symlink(),
                ai_function=(root/'functions/ffs.nexo-ai').is_dir(), ai_link=(config/'ffs.nexo-ai').is_symlink(),
                ep0_present=(mount/'ep0').is_file(), needs_prebind=True)
  except OSError as exc:
    return dict(inspection_error=type(exc).__name__)


@contextmanager
def protected_ncm(before, check, evidence, pool, *, trial=None):
  """Keep checking the initial listener during the SSH-only comparison, with no socket probes."""
  evidence.update(samples=0, max_gap_ns=0, passed=False)
  last = time.monotonic_ns()
  def sample():
    if trial:
      trial.confirm_mapping()
    kept = v.home_preservation(before, v.home_ncm_snapshot())
    require(kept['same_usb0'] and kept['same_listener'], 'NCM or 7000 listener changed')
    return time.monotonic_ns()
  def commit(stamp):
    nonlocal last
    evidence['samples'] += 1
    evidence['max_gap_ns'] = max(evidence['max_gap_ns'], stamp-last)
    last = stamp
    require(evidence['max_gap_ns'] <= 3_000_000_000, 'NCM monitor stalled')
  pending = pool.submit(sample)
  def guard(delay=0):
    nonlocal pending
    check(delay)
    if pending and pending.done():
      commit(pending.result())
      pending = None
    elapsed = time.monotonic_ns()-last
    require(elapsed <= 3_000_000_000, 'NCM monitor stalled')
    if not pending and elapsed >= 1_000_000_000:
      pending = pool.submit(sample)
  def drain(future):
    while not wait([future], timeout=.012).done:
      check()
      require(time.monotonic_ns()-last <= 3_000_000_000, 'NCM monitor stalled')
    commit(future.result())
    check()
  drain(pending)
  pending = None
  yield guard
  if pending:
    drain(pending)
  drain(pool.submit(sample))
  evidence['passed'] = True


@contextmanager
def protected_bulk(trial, check, evidence):
  # The resident interface and listener must survive even when individual
  # endpoint requests or the remote CPU stop making progress.
  if trial.owner.get('scope') == 'fe_parked_transport_v1':
    before = v.home_ncm_snapshot()
    boot_link(trial.owner, before)
    with local_reads() as pool, protected_ncm(before, check, evidence, pool, trial=trial) as guard:
      yield guard
    require(evidence.get('passed') is True, 'Unverified boot owner')
    return
  with v.home_bulk_monitor(trial.owner, lambda: None, evidence) as monitored:
    def guard(wait=0):
      monitored()
      check(wait)
      monitored()
    yield guard
  check()
  require(evidence.get('passed') is True, 'Unverified NCM monitoring')


def live_blockers(report):
  bulk = report['bulk']
  reasons = []
  if not (report.get('cpu_bit_exact') and report.get('compared_values') == COUNT*OUTPUTS
          and report.get('isolated_recovery_verified') and report.get('verified_recovery_cases') == 7
          and report.get('local_model_overlap_observed')):
    reasons.append('reference_or_recovery')
  if bulk['status'] != 'replayed' or not (bulk.get('cpu_replay_20hz') and bulk.get('bit_exact')):
    reasons.append('bulk_'+bulk['status'])
  host = report.get('host_usb', {})
  if report.get('restricted') and not (bulk.get('ai3_replay_verified') is True and bulk.get('boot_observed') is True
                                       and host.get('status') == 'observed' and host.get('ai3_socket') is True):
    reasons.append('restricted_ai3_unverified')
  if report.get('restricted'):
    reasons.extend(boot_blockers(bulk, host))
  if host.get('status') == 'observed':
    if not host['usbfs_rw'] and not report.get('restricted'):
      reasons.append('host_usbfs_access_denied')
    if report.get('restricted') and not host.get('ai3_socket'):
      reasons.append('host_ai3_socket_'+host.get('ai3_state', 'missing'))
    if not host['usb1']:
      reasons.append('host_usb1_missing')
    if host['ai_interfaces'] != 1 or not host['superspeed']:
      reasons.append('host_invalid_ai_interface')
  misses = report.get('bound_cpu_ms', {}).get('over_50ms')
  if report.get('live_requested') and type(misses) is not int:
    reasons.append('cpu_timing_missing')
  elif misses:
    reasons.append('cpu_over_50ms')
  if report.get('screen_split'):
    split = report.get('arm_split', {})
    if split.get('bit_exact') is not True or split.get('measured_frames') != COUNT or type(split.get('over_50ms')) is not int:
      reasons.append('split_unverified')
    elif split['over_50ms']:
      reasons.append('split_over_50ms')
  if not report.get('cpu_hud', {}).get('writes_20fps'):
    reasons.append('vehicle_hud_below_target_or_incomplete')
  if not bulk.get('simultaneous_sample'):
    reasons.append('no_joint_bulk_hud_window')
  return list(dict.fromkeys(reasons))


def live_verdict(row, receipt, digest, threads):
  require(all(type(row.get(k)) is int for k in ('frames', 'aligned', 'camera_span_ns', 'max_eof_to_reply_ns'))
          and type(threads) is int and threads in (1, 2) and type(receipt.get('frames')) is int
          and receipt['frames'] == row['frames'] == row['aligned'] == LIVE_FRAMES
          and receipt.get('model') == MODEL and type(receipt.get('threads')) is int and receipt['threads'] == threads
          and receipt.get('transcript') == digest, 'Live receipt mismatch')
  span = row['camera_span_ns']
  require(abs(span-(LIVE_FRAMES-1)*50_000_000) < 50_000_000 and 0 < row['max_eof_to_reply_ns'] <= 50_000_000,
          'Incomplete live cadence')
  panel = receipt['panel']
  row['hud'] = hud_writes(panel)
  require(row['hud']['writes_20fps'] and panel['samples'] >= LIVE_FRAMES//5+2 and panel['updates'] >= 360
          and panel['writes'] >= LIVE_FRAMES and panel['measured_s'] >= span/1e9, 'Incomplete vehicle HUD coverage')


def live_frames(peer, check, sm, trial, streams, layout, indices, image, row, threads, deadline):
  fd = peer.stdout.fileno()
  require(read_exact(fd, 1, check, deadline) == b'K', 'Live Bulk unavailable')
  key = bytes(read_exact(fd, 32, check, deadline))
  seq = index = 0
  transcript = hashlib.sha256()
  previous, models, stamps = [None, None], set(), []
  def guard(wait=0):
    check(wait)
    model = sm['modelV2']
    models.add((model.frameId, model.frameIdExtra, model.timestampEof))
    require(time.monotonic() < deadline, 'Live sample expired')
  with v.bulk_io(FE_IDS, key) as exchange:
    while True:
      marker = read_exact(fd, 1, guard, deadline)
      if marker == b'R':
        require(index == LIVE_FRAMES+1, 'Early live completion')
        break
      require(marker == b'P', 'Unexpected live response')
      token = read_exact(fd, 5, guard, deadline)
      grant = token[4]
      require(token[:4] == seq.to_bytes(4, 'little') and grant in (0, 1) and (seq or not grant)
              and (not grant or index <= LIVE_FRAMES), 'Invalid live sequence')
      guard()
      require(os.write(peer.stdin.fileno(), token[:4]) == 4, 'Live renewal failed')
      seq += 1
      if not grant:
        continue
      trial.confirm_mapping()
      if not index:
        # Discard the pair queued during model setup, before starting the measured series.
        p.pair(streams, guard, poll_model=True)
        raw = os.urandom(32)
        guard()
        reply = exchange(0, raw, time.perf_counter_ns()+50_000_000)
        require(reply == hashlib.sha256(raw).digest(), 'Live Bulk challenge failed')
        row['status'] = 'streaming'
      else:
        row['attempt'] = index
        views = p.pair(streams, guard, poll_model=True)
        p.copy_pair(views, streams, layout, previous, image, indices, index)
        stamps.append((views[0][1], views[1][1], views[0][3]))
        # Use the older camera EOF, including projection, scheduling, USB and verification.
        eof = min(views[0][3], views[1][3])
        del views
        if index == 1:
          first = eof
        row['camera_span_ns'] = eof-first
        raw = memoryview(image).cast('B')
        guard()
        # Sample the transport clock first. Descheduling between the two
        # clock reads may shorten a budget but must never extend a slot.
        dispatch = time.perf_counter_ns()
        now = time.monotonic_ns()
        remaining = min(eof+50_000_000, first+index*50_000_000)-now
        row['last_before_send_ns'] = now-eof
        require(remaining > 0, 'Late live request')
        try:
          reply = exchange(index, raw, dispatch+remaining)
        finally:
          row['last_stage'] = exchange.stage
          row['last_eof_to_reply_ns'] = time.monotonic_ns()-eof
        require(len(reply) == 2*OUTPUTS and np.isfinite(np.frombuffer(reply, '<f2')).all(), 'Invalid live reply')
      transcript.update(raw)
      transcript.update(reply)
      if index:
        elapsed = time.monotonic_ns()-eof
        row['max_eof_to_reply_ns'] = max(row.get('max_eof_to_reply_ns', 0), elapsed)
        require(0 < elapsed <= 50_000_000 and row['camera_span_ns']+elapsed <= index*50_000_000, 'Late live reply')
        row['frames'] = index
        if index % 600 == 0:
          print(f'P단 실시간 USB {index}/{LIVE_FRAMES}', flush=True)
      index += 1
      guard()
  trial.confirm_mapping()
  end = min(deadline, time.monotonic()+.2)
  while stamps[-1] not in models and time.monotonic() < end:
    guard(10)
  row['aligned'] = sum(stamp in models for stamp in stamps)
  receipt = finish_peer(peer, guard, deadline)
  live_verdict(row, receipt, transcript.hexdigest(), threads)


def live_sample(report, params, sm, trial, check, args, pool):
  row = report['live'] = dict(status='blocked', frames=0, required=LIVE_FRAMES, blockers=live_blockers(report),
                              live_outputs_compared=False, joint_verified=False)
  if row['blockers']:
    if 'comma_boot_image_unverified' in row['blockers'] or 'jetson_boot_image_unverified' in row['blockers']:
      print('연구용 부팅 파일이 없거나 일치하지 않습니다. 현재 구성에서 재검사만으로는 전용 연결을 만들 수 없습니다.', flush=True)
    print('실시간 9,001프레임 검사 보류. 충족하지 못한 조건을 live.blockers에 기록했습니다.', flush=True)
    return
  report['phase'] = 'live_camera_bulk'
  print('24쌍 동시 검사 통과. P단 실시간 9,001프레임 검사를 시작합니다. 시동과 주차 브레이크를 유지해 주세요.', flush=True)
  row['status'] = 'preparing'
  trial.confirm_mapping()
  check()
  streams = p.connect_cameras(params)
  layout = p.camera_layout(streams)
  indices = projection_indices(layout, p.geometry(params, sm, streams), check)
  threads = report['recovery']['binding_threads']
  program = packed_program(True, restricted=True) if report.get('restricted') else packed_program(True)
  source = program+f'\ncpu_host({trial.digest!r}, True, live_threads={threads})\n'
  command = args+[str(v.ROOT/'venv/bin/python')+' -I -B -c '+shlex.quote(source)]
  guarded_read(report, 'live_route', check, probe.require_usb_route, 'usb0', pool=pool)
  image = np.empty((2, PIXELS//2), dtype=np.uint8)
  try:
    check()
    deadline = time.monotonic()+LIVE_SECONDS
    row['ncm_monitor'] = {}
    with protected_bulk(trial, check, row['ncm_monitor']) as guard:
      guard()
      with probe.child(command) as peer:
        live_frames(peer, guard, sm, trial, streams, layout, indices, image, row, threads, deadline)
    trial.confirm_mapping()
    row['status'] = 'awaiting_final_checks'
  finally:
    image.fill(0)


def run(report, params, sm):
  decode_display.cache_clear()
  try:
    with monitor_cores(report), local_reads() as pool:
      run_session(report, params, sm, pool)
  except (Exception, KeyboardInterrupt):
    # Keep the original failure. This passive sample never grants permission
    # for a new request, or turns an aborted comparison into a success.
    if 'ncm_start' in report:
      try:
        report['ncm_on_abort'] = v.home_preservation(report['ncm_start'], v.home_ncm_snapshot())
      except Exception as exc:
        report['ncm_on_abort'] = dict(error=type(exc).__name__)
    raise
  finally:
    decode_display.cache_clear()
    report.pop('ncm_start', None)


def run_session(report, params, sm, pool):
  report['phase'] = 'camera_health'
  report.update(ssh_started=False, jetson_ready=False, upload_complete=False)
  before = report['ncm_start'] = p.ncm_baseline()
  link = report['link'] = {}
  p.shutdown_link(link, before['usb0_ifindex'])
  owner = parked_mapping(report)
  inventory = report.get('inventory_only', False) or report.get('roundtrip_requested', False)
  if inventory:
    report['bulk']['source'] = 'boot_challenge' if report.get('roundtrip_requested') else 'passive_inventory'
  if report.get('boot_first'):
    boot_first(report, owner)
    report['phase'] = 'camera_health'
  require(p.sha256_file(p.NATIVE_MODEL)[0] == v.MODEL, 'Local model changed')
  # Only a not-yet-created proof may be retried. A rejected, stale or
  # inaccessible proof never turns into permission during this invocation.
  pending_owner = report['bulk'].get('failed_at') == 'agnos_owner_proof' and report['bulk'].get('reason') == 'FileNotFoundError'
  codec = upload_codec() if report.get('lossless_requested') else None
  # Prepare only the immutable program. No expensive source inspection after capture.
  with timed_step(report, 'worker_program'):
    if not owner and not inventory:
      packed_program()
      if report.get('restricted') and report['bulk']['status'] == 'no_dedicated_function':
        print('현재 USB에 AI 전용 기능이 없습니다. NCM을 유지하고 24쌍 비교와 격리 복귀만 검사합니다.', flush=True)
    if (owner or pending_owner) and not inventory:
      if report.get('restricted'):
        packed_program(True, restricted=True)
      else:
        packed_program(True)
  sm.admit(params)
  if inventory:
    sm.strict = True
  peers = []
  boot_id = last_stamp = None
  def check(wait=0):
    nonlocal boot_id, last_stamp
    p.parked(params, sm, wait)
    p.shutdown_link(link, before['usb0_ifindex'])
    peer = display_peer(link)
    # Retain only the first known identity and the most recent clock locally.
    # Legacy peers may omit either. Re-reading one status file is normal.
    current, stamp = peer.get('jetson_boot_id'), peer.get('jetson_state_mono')
    if isinstance(current, str) and current:
      if boot_id is not None and current != boot_id:
        link['same_jetson_boot'] = False
        raise ValueError('Jetson boot changed during parked check')
      boot_id = current
    if stamp is not None:
      if not v.valid_peak(stamp) or (last_stamp is not None and stamp < last_stamp):
        link['peer_clock_advanced'] = False
        raise ValueError('Jetson display clock regressed or invalid')
      last_stamp = stamp
    if not peers:
      peers.append(peer)
    p.memory_floor(512)
    return peer
  check()
  # Resolve and pin the management destination for this invocation only.
  # Only the explicit boot inventory may connect before capture. The CPU
  # worker still needs renewed progress and a fresh route check afterwards.
  report['phase'] = 'local_prepare'
  selector = management_selector()
  def transfer_check(wait=0):
    check(wait)
    require(management_selector() == selector, 'Management target changed')
  args = guarded_read(report, 'ssh_config', transfer_check, probe.ssh_command, None, pool=pool)
  if inventory:
    return inspect_boot(report, args, transfer_check, pool, owner)
  if report.get('boot_first'):
    boot_peer(report, owner, args, transfer_check, pool)
  report['phase'] = 'parked_capture'
  ctx = p.multiprocessing.get_context('spawn')
  trace = report['capture_trace'] = {}
  hasher = hashlib.sha256()
  record, batch, _, _ = p.capture(params, sm, ctx, trace, projection=projection_indices, digest=hasher,
                                  prepare_ram=lambda fn: prepare_camera_ram(fn, transfer_check, trace, pool))
  packet = None
  try:
    report['capture'] = record
    require(record['wide'] and record['hud_connected_before'] and record['hud_connected_after']
            and record['frames'] == trace['matched_camera_frames'] == COUNT, 'Incomplete dual-camera capture or HUD link')
    sm.strict = True
    require(len(batch) == BATCH, 'Incomplete projected batch')
    check()
    print('주·광각 24쌍 확보. 시동과 P단을 유지해 주세요. 원본 CPU 비교와 격리 복귀 7종을 검사합니다.', flush=True)
    report['phase'] = 'cpu_preflight'
    wire = report['camera_transfer'] = dict(codec='raw', raw_bytes=BATCH, packed_pairs=0,
                                            available=codec is not None, sent_pairs=0)
    if pending_owner:
      original = report['bulk']
      owner = guarded_read(report, 'late_owner', transfer_check, parked_mapping, report, pool=pool)
      report['bulk']['first_probe'] = original
      if owner:
        snapshot = guarded_read(report, 'late_ncm', transfer_check, p.ncm_baseline, pool=pool)
        kept = v.home_preservation(before, snapshot)
        require(kept['same_usb0'] and kept['same_listener'], 'USB or port 7000 changed during mapping')
    with ExitStack() as stack:
      with preflight_cpu(report, sm) as launched:
        with timed_step(report, 'stream_advance'):
          require_advance(sm, transfer_check, report)
        with timed_step(report, 'bind_digest'):
          digest = hasher.hexdigest()
          restricted = bool(owner and report.get('restricted'))
          require(not restricted or owner.get('scope') == 'fe_parked_transport_v1', 'AI3 requires parked boot owner')
          trial = BulkTrial(report, owner, batch, stack, digest) if owner else None
          source = worker_source(digest, bool(trial), compact=codec is not None, bind_policy=bool(report.get('bind_policy')),
                                 screen_split=bool(report.get('screen_split')), inspect_usb=bool(report.get('request_bulk')),
                                 restricted=restricted, bind_late=bool(report.get('bind_late')), cubes=bool(report.get('cubes')),
                                 tail2=bool(report.get('tail2')))
          command = args+[str(v.ROOT/'venv/bin/python')+' -I -B -c '+shlex.quote(source)]
          report['worker_command_bytes'] = len(command[-1].encode())
        guarded_read(report, 'connect_route', transfer_check, probe.require_usb_route, 'usb0', pool=pool)
        guard = transfer_check
        if trial:
          trial.row['ncm_monitor'] = {}
          guard = stack.enter_context(protected_bulk(trial, transfer_check, trial.row['ncm_monitor']))
          guard()
        elif report.get('request_bulk'):
          report['ncm_monitor'] = {}
          guard = stack.enter_context(protected_ncm(before, transfer_check, report['ncm_monitor'], pool))
        with timed_step(report, 'ssh_launch'):
          require(management_selector() == selector, 'Management target changed')
          launched_at = time.monotonic()
          ready_by = launched_at+25
          peer = stack.enter_context(probe.child(command))
          report['ssh_started'] = True
          launched(peer)
          guard()
          require(time.monotonic() < ready_by, 'Jetson startup expired during SSH launch')
        # Process creation, the first guard, packing and the reply share one budget.
        # No camera bytes go out before the renewed route check.
        if codec is not None:
          with timed_step(report, 'lossless_pack'), preflight_cpu(report, sm, phase='pack_cpu'):
            packet = camera_blocks(batch, codec, guard, wire, framed=True, deadline=ready_by)
        with timed_step(report, 'jetson_ready'):
          ready = read_exact(peer.stdout.fileno(), 6, guard, ready_by)
          require(ready == b'ready\n' or (packet is not None and ready == b'block\n'), 'Jetson not ready')
          if ready == b'block\n':
            wire.update(codec=codec.capability if wire['packed_pairs'] else 'raw_framed')
          elif packet is not None:
            wire['fallback'] = 'host_raw_only'
          report['jetson_ready'] = True
          report['ready_from_launch_ms'] = round((time.monotonic()-launched_at)*1000, 3)
      report['phase'] = 'upload'
      guarded_read(report, 'upload_route', guard, probe.require_usb_route, 'usb0', pool=pool)
      with timed_step(report, 'upload'), preflight_cpu(report, sm, upload=True) as sample:
        sample(peer)
        require(management_selector() == selector, 'Management target changed')
        report['upload_pipe'] = {}
        payload = packet if ready == b'block\n' else batch
        p.upload(peer.stdin.fileno(), payload, guard, stats=report['upload_pipe'])
        wire.update(sent_pairs=COUNT, bytes=len(payload), saved_bytes=BATCH-len(payload))
        report['upload_complete'] = True
      report['phase'] = 'parked_cpu'
      with timed_step(report, 'cpu_and_recovery'), preflight_cpu(report, sm, phase='comparison_cpu'):
        result, info = receive(peer, guard, sm, report, trial)
    report['phase'] = 'verify'
    require(batch_digest(batch, check) == digest, 'Camera batch changed')
    verify(report, result, info, digest)
    verify_windows(report, result, info, trial)
    report.pop('cpu_checkpoint', None)
  finally:
    if packet is not None:
      np.frombuffer(packet, np.uint8).fill(0)
    np.frombuffer(batch, np.uint8).fill(0)
  def boundaries(name):
    report['phase'] = 'final_checks'
    p.vehicle(params)
    require(guarded_read(report, name+'_model', check, p.sha256_file, p.NATIVE_MODEL, pool=pool)[0] == v.MODEL, 'Local model changed')
    after = guarded_read(report, name+'_ncm', check, p.ncm_baseline, pool=pool)
    kept = report['ncm'] = v.home_preservation(before, after)
    require(kept['same_usb0'] and kept['same_listener'], 'USB or port 7000 changed')
    p.verify_peers([*peers, check()], link)
  if report.get('live_requested'):
    if not live_blockers(report):
      boundaries('before_live')
      if report.get('restricted'):
        require(image_files('comma', verify=True) == report['bulk']['image'], 'Parked boot files changed before live sample')
    live_sample(report, params, sm, trial, transfer_check, args, pool)
  boundaries('final')
  report.update(status='parked_cpu_passed', phase='complete')
  if report.get('request_bulk') and not report['bulk']['simultaneous_sample']:
    report['status'] = 'parked_cpu_passed_bulk_unverified'
  if report.get('live_requested'):
    if report['live']['status'] == 'awaiting_final_checks':
      report['live'].update(status='passed', joint_verified=True)
      report.update(status='parked_live_sample_passed', live_inference_measured=True)
    elif report['status'] == 'parked_cpu_passed':
      report['status'] = 'parked_cpu_passed_live_unverified'


def main():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('--parked-fe-no-research', action='store_true', required=True)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument('--allow-parked-camera-cpu-to-jetson', action='store_true')
  mode.add_argument('--inspect-boot-environment', action='store_true')
  mode.add_argument('--inspect-boot-routes', action='store_true')
  mode.add_argument('--check-boot-roundtrip', action='store_true')
  mode.add_argument('--inspect-registration', action='store_true')
  parser.add_argument('--check-existing-bulk', action='store_true', help='Only an already mapped, unprivileged FE interface')
  parser.add_argument('--use-parked-ai3', action='store_true', help='Require parked boot proof and an interface-3-only broker for Bulk')
  parser.add_argument('--require-boot-pair', action='store_true', help='Check both boot images and AI3 before camera capture')
  parser.add_argument('--lossless-upload', action='store_true', help='Negotiate checked image blocks for the initial SSH upload')
  parser.add_argument('--screen-arm-split', action='store_true', help='Compare pinned CPU stages after the reference and recovery')
  parser.add_argument('--bind-arm-policy', action='store_true', help='Prebind 43 verified weights and reuse ARM stage buffers')
  parser.add_argument('--bind-arm-late', action='store_true', help='Reuse the eight pinned large late vision weights in the split comparison')
  parser.add_argument('--screen-arm-cubes', action='store_true', help='Compare 15 pinned widened FP16 cubes in the CPU screen')
  parser.add_argument('--screen-arm-tail2', action='store_true', help='Compare two final policy rows after full attention')
  parser.add_argument('--live-bulk-9001', action='store_true', help='Allow 9001 additional live pairs only after joint P24 proof')
  args = parser.parse_args()
  if not args.allow_parked_camera_cpu_to_jetson and any(value for name, value in vars(args).items()
                                                       if name not in ('parked_fe_no_research', 'inspect_boot_environment',
                                                                       'inspect_boot_routes', 'check_boot_roundtrip', 'inspect_registration')):
    parser.error('Boot checks cannot be combined with any camera trial')
  if args.require_boot_pair and not args.use_parked_ai3:
    parser.error('--require-boot-pair requires --use-parked-ai3')
  if args.use_parked_ai3 and not args.check_existing_bulk:
    parser.error('--use-parked-ai3 requires --check-existing-bulk')
  if args.screen_arm_tail2 and not args.screen_arm_cubes:
    parser.error('--screen-arm-tail2 requires --screen-arm-cubes')
  if args.screen_arm_cubes and not args.bind_arm_late:
    parser.error('--screen-arm-cubes requires --bind-arm-late')
  if args.bind_arm_late and not args.bind_arm_policy:
    parser.error('--bind-arm-late requires --bind-arm-policy')
  if args.bind_arm_policy and not args.screen_arm_split:
    parser.error('--bind-arm-policy requires --screen-arm-split')
  if args.live_bulk_9001 and not args.check_existing_bulk:
    parser.error('--live-bulk-9001 requires --check-existing-bulk')
  report = dict(status='aborted', phase='preflight', model_sha256=v.MODEL, policy='neutral_lhd_reset',
                boot_first=args.require_boot_pair,
                restricted=args.use_parked_ai3, bind_late=args.bind_arm_late, cubes=args.screen_arm_cubes, tail2=args.screen_arm_tail2,
                lossless_requested=args.lossless_upload, live_requested=args.live_bulk_9001, screen_split=args.screen_arm_split,
                request_bulk=args.check_existing_bulk, bind_policy=args.bind_arm_policy, live_inference_measured=False, physical_hud_verified=False,
                transport='ssh_over_usb_ncm', cpu_bit_exact=False, isolated_recovery_verified=False,
                local_model_overlap_observed=False, qcom_output_compared=False, gpu_inference_measured=False,
                vehicle_fallback_verified=False, vehicle_data_published=False, driving_approved=False)
  if args.inspect_boot_environment or args.inspect_boot_routes:
    report.update(inventory_only=True, request_bulk=True, restricted=True, policy=None)
    if args.inspect_boot_routes:
      report.update(routes_requested=True)
  if args.check_boot_roundtrip or args.inspect_registration:
    report.update(registration_only=args.inspect_registration, roundtrip_requested=True, roundtrip_verified=False,
                  request_bulk=True, restricted=True, policy=None)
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
  if report['status'] == 'inventory_observed':
    row = report['inventory']
    print('부팅 환경 조회 완료. USB Bulk 연결과 추론 성능은 미검증입니다.')
    print('Jetson', row['jetson'].get('model'), 'L4T', row['jetson'].get('l4t'), 'UID', row['host']['worker_uid'])
    print('확인하지 못한 항목', ', '.join(row['blocked']) or '없음')
    if 'routes' in row:
      a, b = row['routes']['comma'], row['routes']['jetson']
      print('콤마4 파일 판정', 'comma.service', a['service'], 'comma.sh', a['launcher'])
      print('콤마4 기본 비동기 시작 확인', a['stock_async'], '· USB 연결 전 실행 보장 미확인')
      print('Jetson HUD 시작 전 DATA 복원 관측', b['data_restore_observed'], '· 복원 시작 시 소켓 대상 이미 활성', b['sockets_already_active'])
      print('등록이나 USB 재연결을 실행하지 않았습니다.')
  if report['status'] == 'boot_roundtrip_blocked':
    row = report['inventory']
    for key, title in (('comma', '콤마4'), ('jetson', 'Jetson')):
      state = row['order'].get(key)
      if not isinstance(state, dict):
        state = {}
      print(title, state.get('reason', 'unknown'), '· /usr', row[key]['mounts'].get('/usr', {}).get('mode', 'unknown'))
      if key in row.get('prerequisites', {}):
        detail = row['prerequisites'][key]
        print(title, '생성기 경로', detail.get('vendor'), '· 저장장치', detail.get('backing'))
        for path, reason in detail.get('issues', {}).items():
          print('확인 필요', path, detail.get('modes', {}).get(path, '-'), reason)
    if report.get('registration_only'):
      print('Jetson 접속 UID', row['host']['worker_uid'], '· 전용 계정 승인 여부는 별도 확인이 필요합니다.')
      print('부팅 등록 파일은 변경하지 않았습니다. 등록 및 새 부팅 전에는 왕복을 검사할 수 없습니다.')
    print('전용 부팅 조건이 갖춰지지 않아 USB 전송 전에 중단했습니다.', ', '.join(report['inventory']['blocked']))
  if report['status'] == 'boot_roundtrip_verified':
    echo = report['roundtrip']
    print('전용 인터페이스 3 왕복 확인', echo['request_bytes'], '바이트 송신', echo['reply_bytes'], '바이트 응답',
          round(echo['elapsed_ns']/1e6, 3), 'ms')
    print('검사 표본에서 NCM과 7000번 리스너를 확인했습니다. 실제 HUD 표시와 AI 성능은 미검증입니다.')
  return 0 if report['status'] in ('inventory_observed', 'boot_roundtrip_verified', 'parked_cpu_passed', 'parked_live_sample_passed') else 1


if __name__ == '__main__':
  sys.exit(main())
