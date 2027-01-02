"""FE-only, opt-in numerical experiment. No model installation, control or USB access."""
from contextlib import closing
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import tempfile
import time
from time import thread_time_ns

TRIAL = 'fe_gelu_replay'
CANDIDATE = '53dd704e98270b70d3745dd906b3225ee592386cea51a45edf484e79a9548850'
# Same original FE ONNX contract and frame_skip=4 Jetlink spec on both CPU architectures.
INTERFACE_SHA256 = 'b5e7f8e89b548b3446d4840ad1fbac1d882293558d6c20aca4963079c751c8c9'
FRAMES = 140
L4T_PREFIX = '# R36 (release), REVISION: 4.7,'


def runtime_matches(record):
  """Match Jetlink's CUDA device tag and the same L4T revision as FE preflight."""
  release = record.get('l4t_release')
  return (record.get('device') == 'Orin-sm87' and record.get('trt_version') == '10.3.0'
          and isinstance(release, str) and release.startswith(L4T_PREFIX))


def export(source, directory):
  """Keep the native FE Conv/GELU and all arithmetic intact on both ARM and x86."""
  import onnx
  from openpilot.tools.jetson import onnx_inputs
  from openpilot.tools.jetson.engine_experiments import interfaces
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  from openpilot.tools.jetson.prepare_engine import digest
  if digest(source) != MODEL_SHA:
    raise ValueError('Expected the original FE model')
  directory.mkdir(exist_ok=False)
  # The former explicit FP32 island passed x86 CPU replay but diverged on AArch64.
  # Use only the reviewed image adapter. It checks all 256 UINT8 values before export.
  model = onnx_inputs.adapt_for_export(source)
  interface = interfaces(model)
  path = directory / (TRIAL + '.onnx')
  onnx.save(model, path)
  del model
  if digest(path) != CANDIDATE or digest(source) != MODEL_SHA:
    raise ValueError('Unrecognized FE parser bytes')
  onnx.checker.check_model(str(path), full_check=True)
  return _trial(source, path, interface)


def _trial(source, path, interface):
  return dict(name=TRIAL, onnx=str(path), sha256=CANDIDATE, source=str(source), fp16_flag=False, strict_fp32=True,
              interface=interface, full_model=True, arithmetic_rewrite=False)


def release_unused():
  """Only return this process's unused heap to the OS. RSS and system headroom are separate measurements."""
  import gc
  from openpilot.tools.jetson.engine_experiments import _host_memory
  from openpilot.tools.jetson.nexo_n16_parser_memory import trim_glibc_heap
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes

  def sample():
    rss = meminfo_bytes(Path('/proc/self/status'), ('VmRSS',))['VmRSS_bytes']
    available = _host_memory().get('MemAvailable_bytes')
    if type(rss) is not int or type(available) is not int or min(rss, available) <= 0:
      raise RuntimeError('Missing FE memory observation')
    return rss, available

  before, free = sample()
  gc.collect()
  trim_glibc_heap()
  after, current = sample()
  return dict(rss_before_kib=before >> 10, rss_after_kib=after >> 10, available_before_kib=free >> 10,
              available_after_kib=current >> 10)


class ContinuousBudgetError(TimeoutError):
  """The remaining watchdog window cannot contain one full continuous trial."""


def _cpu_trim(stage, memory=None):
  # The next sample can recover before the supervisor sees either side
  # of a trim. Never start another ORT session or the long CPU history
  # after an observed breach. CPU-only lab hosts can exceed 16 GiB.
  mark = release_unused()
  if memory is not None:
    memory[stage] = mark
  if not isinstance(mark, dict) or any(type(mark.get(k)) is not int or mark[k] < 2 << 20
                                      for k in ('available_before_kib', 'available_after_kib')):
    raise MemoryError('FE CPU reserve below 2 GiB or unknown at ' + stage)


def _cpu_room(check_budget):
  # The child must still leave all paced slots after a trim or memory
  # probe. Checking only inside the runner is too late to avoid ORT setup.
  require_reserve()
  if check_budget is not None:
    check_budget()


def prepare_comparison(source, directory, result, *, run_id=None, check_budget=None):
  """Finish both CPU sessions before importing TensorRT or initialising CUDA in this worker."""
  memory = result['heap'] = {}
  if check_budget is not None:
    check_budget()
  trial = export(source, directory)
  _cpu_trim('export', memory)
  _cpu_room(check_budget)
  guards = {} if check_budget is None else {'check_budget': check_budget}
  baseline = reference(source, memory=memory, **guards)
  if run_id is not None:
    baseline[2]['run_id'] = run_id
  _cpu_trim('reference', memory)
  _cpu_room(check_budget)
  result['cpu_replay'] = cpu_check(trial, baseline=baseline, jetlink=True, **guards)
  _cpu_trim('cpu', memory)
  if not accepted(result['cpu_replay']) or not complete_link(result['cpu_replay']):
    raise ValueError('FE CPU parity failed before TensorRT build')
  _cpu_room(check_budget)
  return trial, baseline


def continuous_module():
  # The checked bench ZIP flattens nexo_usb/fe_continuous.py beside this module.
  from zipimport import zipimporter
  if isinstance(__loader__, zipimporter):
    from openpilot.tools.jetson import fe_continuous
    if Path(fe_continuous.__file__).parent != Path(__file__).parent:
      raise ImportError('Unpinned FE continuous worker')
  else:
    from openpilot.tools.nexo_usb import fe_continuous
  return fe_continuous


def valid_history_cost(cost, rows):
  # A call may complete just as the time or RAM guard rejects its row.
  from openpilot.tools.jetson.fe_study import WATCHDOG_S
  return (type(rows) is int and 0 <= rows <= PACED_FRAMES
          and type(cost) is dict and cost.keys() == {'calls', 'total_ns'}
          and type(cost['calls']) is int and max(1, rows) <= cost['calls'] <= min(PACED_FRAMES, rows + 1)
          and type(cost['total_ns']) is int and cost['calls'] <= cost['total_ns'] <= WATCHDOG_S * 10**9)


def _cpu_payload(stream, source, directory, *, sidecar=False, run_id=None, history=None):
  """Anonymous, bounded handoff. Never pickle objects, inputs or ORT sessions."""
  evidence = {}
  from contextlib import nullcontext
  from openpilot.tools.jetson import fe_ort
  try:
    with fe_ort.cpu_package(directory.parent) if sidecar else nullcontext():
      guards = {} if history is None else {'check_budget': history.check_budget}
      trial, baseline = prepare_comparison(source, directory, evidence, run_id=run_id, **guards)
      contract, spec, reference_info, outputs = baseline
      if sidecar:
        if reference_info.get('version') != fe_ort.VERSION:
          raise ValueError('Unexpected CPU package version')
        evidence['ort_sidecar_loaded'] = True
      if history is not None:
        evidence['continuous_cpu'] = history.write(source, baseline)
  except Exception as error:
    if isinstance(error, ContinuousBudgetError) and history is not None:
      evidence['continuous_budget_lost'] = True
    if isinstance(error, _ReserveError):
      evidence['cpu_low_bytes'] = error.available
    rows = getattr(history, 'rows_written', None)
    if type(rows) is int and 0 <= rows <= PACED_FRAMES and isinstance(error, (ContinuousBudgetError, _ReserveError)):
      evidence['cpu_history_rows'] = rows
      cost = getattr(history, 'cpu_cost', None)
      if valid_history_cost(cost, rows):
        evidence['cpu_history_cost'] = cost
    # Keep CPU mismatches available to the supervisor without exception text or filenames.
    stream.write(json.dumps({'failed': True, **evidence}, allow_nan=False).encode() + b'\n')
    return
  header = dict(trial=trial, contract=contract, spec=spec.to_dict(), reference=reference_info, **evidence)
  stream.write(json.dumps(header, allow_nan=False).encode() + b'\n')
  for i, (group, data) in enumerate(outputs):
    if group != ('static' if i < 8 else 'recurrent') or len(data) != 2576 * 2:
      raise ValueError('Unexpected CPU frame layout')
    stream.write(data)


def _consume_cpu(stream, source, directory, result, *, sidecar=False, run_id=None, history=None, child=None):
  stream.seek(0)
  header = stream.readline(128 << 10)
  if not header.endswith(b'\n'):
    raise ValueError('Invalid CPU handoff')
  record = json.loads(header)
  cpu = record.get('cpu_replay')
  # A low sample during a CPU call can recover before the parent polls.
  # Consume it before checking for a receipt that a failed child cannot produce.
  if 'cpu_history_rows' in record:
    rows = record['cpu_history_rows']
    if (history is None or record.get('failed') is not True or type(rows) is not int or not 0 <= rows <= PACED_FRAMES
        or ('cpu_low_bytes' not in record and record.get('continuous_budget_lost') is not True)):
      raise ValueError('Invalid interrupted CPU history')
    result['cpu_history_rows'] = rows
  if 'cpu_history_cost' in record:
    if not valid_history_cost(record['cpu_history_cost'], record.get('cpu_history_rows')):
      raise ValueError('Invalid interrupted CPU timing')
    result['cpu_history_cost'] = record['cpu_history_cost']
  if 'cpu_low_bytes' in record:
    error = _ReserveError(record['cpu_low_bytes'])
    result['cpu_low_bytes'] = error.available
    raise error
  if history is not None and record.get('failed') is True and record.get('continuous_budget_lost') is True:
    result['continuous_budget_lost'] = True
    raise ContinuousBudgetError('Continuous reference exceeded its preparation budget')
  # A failed preparation has no continuous receipt. Retain the observed
  # low before validating a success-only handoff, even after a CPU match.
  if record.get('failed') is True and isinstance(record.get('heap'), dict):
    from openpilot.tools.jetson.engine_experiments import fe_heap_reserved
    if any(not fe_heap_reserved(mark) for mark in record['heap'].values()):
      result['heap'] = record['heap']
      raise MemoryError('FE CPU reserve below 2 GiB or unknown during preparation')
  # The child never emits either marker on a successful handoff.
  # Do not discard an interruption before validating the history receipt.
  if 'continuous_budget_lost' in record or ('failed' in record and record['failed'] is not True):
    raise ValueError('Inconsistent FE CPU interruption record')
  if ('continuous_cpu' in record) != (history is not None):
    raise ValueError('Missing or unexpected FE continuous reference')
  if not accepted(cpu):
    result.update({key: record[key] for key in ('cpu_replay', 'heap') if key in record})
    raise ValueError('FE CPU preparation or parity failed')
  if (record.get('failed') or not cpu_only(cpu, platform.machine()) or cpu['reference']['run_id'] != run_id
      or record.get('ort_sidecar_loaded', False) is not sidecar):
    raise ValueError('Foreign FE CPU replay')
  if sidecar:
    from openpilot.tools.jetson import fe_ort
    if record.get('ort_sidecar_loaded') is not True or cpu['reference'].get('version') != fe_ort.VERSION:
      raise ValueError('Unverified CPU reference package')
  # A failed child must report its CPU counts even when the vendor package is unavailable.
  from jetlink.spec import ModelSpec
  from openpilot.tools.jetson.prepare_engine import digest
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  trial, contract = record['trial'], record['contract']
  reference_info = record['reference']
  _verified_frames(reference_info)
  # Plain dict equality would silently accept True for a single CPU thread
  # or 0 for the explicit original_gpu_reference=False flag.
  header = {k: v for k, v in reference_info.items() if k != 'frame_hashes'}
  if (json.dumps(cpu['reference'], sort_keys=True, allow_nan=False) != json.dumps(header, sort_keys=True, allow_nan=False)
      or cpu['reference']['interface_sha256'] != INTERFACE_SHA256
      or cpu['reference']['interface_sha256'] != _interface_hash(contract, record['spec'])):
    raise ValueError('FE CPU input contract changed')
  spec = ModelSpec.from_dict(record['spec'])
  candidate = directory / (TRIAL + '.onnx')
  # Reconstruct the entire FE build request from the pinned original
  # contract, without loading ONNX in the TensorRT process. Only the two
  # camera dtypes change; every candidate tensor is FP16. Reject stray
  # builder switches (e.g. halve_workspace) and bool/int substitutions.
  interface = {side: {item['name']: dict(shape=item['shape'], dtype='FLOAT16') for item in contract[side]}
               for side in ('inputs', 'outputs')}
  expected = _trial(source, candidate, interface)
  if (json.dumps(trial, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False)
      or candidate.is_symlink() or not candidate.is_file() or candidate.stat().st_nlink != 1 or digest(candidate) != CANDIDATE
      or spec.frame_skip != 4 or spec.sha256 != MODEL_SHA or contract.get('sha256') != MODEL_SHA or digest(source) != MODEL_SHA):
    raise ValueError('FE CPU handoff identity changed')
  width = 2576 * 2
  # Retain just the immutable frame records. Do not hold a second complete
  # copy of all 762,496 bytes while splitting the child response.
  checksum = hashlib.sha256()
  frames = []
  for i in range(8 + FRAMES):
    frame = stream.read(width)
    if len(frame) != width:
      raise ValueError('Incomplete or altered CPU reference')
    checksum.update(frame)
    frames.append(('static' if i < 8 else 'recurrent', frame))
  if stream.read(1) or not checksum.hexdigest() == cpu['reference_outputs_sha256'] == cpu['candidate_outputs_sha256']:
    raise ValueError('Incomplete or altered CPU reference')
  result.update({key: record[key] for key in ('cpu_replay', 'heap', 'ort_sidecar_loaded') if key in record})
  baseline = (contract, spec, reference_info, tuple(frames))
  if history is not None:
    history.accept(child, baseline, record['continuous_cpu'])
    result['continuous_cpu'] = history.receipt
  return trial, baseline


def isolated_comparison(source, directory, result, *, sidecar=False, history=None):
  """Release the entire CPU allocator and ORT runtime before CUDA, within the guarded worker group."""
  import ctypes
  import os
  import signal
  import sys
  if len(os.listdir('/proc/self/task')) != 1 or any(m in sys.modules for m in ('tensorrt', 'onnxruntime')):
    raise RuntimeError('FE preparation requires a fresh single-thread worker')
  parent = os.getpid()
  # A fresh local generation for each fork, independent of files, boot IDs
  # and other machines with the same architecture. This is not attestation.
  run_id = os.urandom(16).hex()
  with os.fdopen(os.memfd_create('fe-reference', os.MFD_CLOEXEC), 'w+b') as stream:
    child = os.fork()
    if not child:
      # Stay in the worker process group for watchdog cancellation. A fork clears PDEATHSIG.
      try:
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
          os._exit(2)
        _cpu_payload(stream, source, directory, sidecar=sidecar, run_id=run_id, history=history)
        stream.flush()
      except BaseException:
        os._exit(1)
      os._exit(0)
    _, status, usage = os.wait4(child, 0)
    # Linux reports the reaped child's high-water RSS in KiB, not free system RAM.
    result['cpu_peak_kib'] = usage.ru_maxrss
    if status != 0:
      raise RuntimeError('FE CPU process did not exit cleanly')
    trial, baseline = _consume_cpu(stream, source, directory, result, sidecar=sidecar, run_id=run_id, history=history, child=child)
  result['heap']['handoff'] = release_unused()
  require_reserve()
  return trial, baseline


def _frozen_output(data):
  """Expose precisely one immutable FP16 reference row with its original byte owner."""
  import numpy as np
  if type(data) is not bytes or len(data) != 2576 * 2:
    raise ValueError('Invalid FE reference output')
  return {'outputs': np.ndarray((1, 2576), dtype=np.float16, buffer=data)}


def record(report, group, actual, expected):
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  shapes, dtypes = {'outputs': (1, 2576)}, {'outputs': np.float16}
  validate_outputs(actual, shapes, dtypes)
  # Identical FP16 words include signed zero and imply the same finiteness
  # as the validated candidate. Never infer the reference layout from bytes.
  candidate = actual['outputs']
  reference = expected.get('outputs') if type(expected) is dict and len(expected) == 1 else None
  identical = False
  if type(candidate) is type(reference) is np.ndarray and candidate.shape == reference.shape and candidate.dtype == reference.dtype:
    # Jetlink's bounded byte comparison avoids a per-value mask. An offset
    # view or strided tensor must still compare its logical words.
    raw = reference.base
    if type(raw) is bytes and len(raw) == reference.nbytes and reference.flags.c_contiguous and candidate.flags.c_contiguous:
      identical = raw.startswith(candidate)
    else:
      identical = np.array_equal(candidate.view(np.uint16), reference.view(np.uint16))
  if not identical:
    validate_outputs(expected, shapes, dtypes)
  row = report.setdefault(group, dict(frames=0, elements=0, different_values=0, first_difference=None, max_abs_error=0.))
  row['frames'] += 1
  row['elements'] += 2576
  if identical:
    return
  from openpilot.tools.jetson.model_accuracy import SLICES
  a, b = candidate[0], expected['outputs'][0]
  mask = a.view(np.uint16) != b.view(np.uint16)
  if not mask.any():
    return
  row['different_values'] += int(mask.sum())
  row['max_abs_error'] = max(row['max_abs_error'], float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()))
  row['signed_zeros'] = row.get('signed_zeros', 0) + int(np.count_nonzero(mask & (a == b)))
  start, end = SLICES['hidden_state']
  row['hidden_differences'] = row.get('hidden_differences', 0) + int(mask[start:end].sum())
  if row['first_difference'] is None:
    row.update(first_difference=row['frames'], first_index=int(mask.argmax()))


@lru_cache(maxsize=1)
def _image_lut_bytes():
  import numpy as np
  return np.arange(256, dtype=np.uint8).astype(np.float16).tobytes()


@lru_cache(maxsize=1)
def _paired_image_lut():
  """Two adjacent bytes to two FP16 bit patterns in native memory order."""
  import numpy as np
  lut = np.frombuffer(_image_lut_bytes(), np.uint16).astype(np.uint32)
  # Native uint16 indices and uint32 results have the same byte order.
  # Build directly in the backing bytes. CPython can share getvalue()
  # once the writable export is released, avoiding a second 256 KiB table.
  with io.BytesIO() as data:
    data.seek(lut.size ** 2 * np.dtype(np.uint32).itemsize - 1)
    data.write(b'\x00')
    with data.getbuffer() as buf:
      np.bitwise_or(lut[:, None] << 16, lut, out=np.frombuffer(buf, np.uint32).reshape(lut.size, lut.size))
    return np.frombuffer(data.getvalue(), np.uint32)


_CAST_INDICES = 16384
_SHORT_CAST_INDICES = _CAST_INDICES // 4


def _convert_image(value, dest, *, camera=None, checkpoint=None):
  """Use the pinned Jetlink LUT one FE plane at a time for both candidate paths."""
  import numpy as np
  from jetlink.queues import _U8_TO_F16_BITS
  if (value.dtype != np.uint8 or value.shape != dest.shape or dest.dtype != np.float16
      or not value.flags.c_contiguous or not dest.flags.c_contiguous or not dest.flags.writeable
      or np.shares_memory(value, dest)):
    raise ValueError('Unexpected FE camera plane layout')
  # A truncated LUT would silently remap camera bytes under either clip or
  # wrap. With the full uint8 domain every index is in range, so we can
  # use NumPy's faster wrap loop without changing a single index.
  if (type(_U8_TO_F16_BITS) is not np.ndarray or _U8_TO_F16_BITS.dtype != np.uint16 or _U8_TO_F16_BITS.shape != (256,)
      or _U8_TO_F16_BITS.tobytes() != _image_lut_bytes()):
    raise ValueError('Unexpected FE camera conversion table')
  src, bits = value.reshape(-1), dest.reshape(-1).view(np.uint16)
  table = _U8_TO_F16_BITS
  # The Jetlink queue and its fixed inputs share the same 256 KiB. Never
  # reinterpret an unaligned input, an odd tail or a strided plane.
  if camera is not None and src.size % 2 == 0:
    indices, out = src.view(np.uint16), bits.view(np.uint32)
    if indices.flags.aligned and out.flags.aligned:
      src, bits, table = indices, out, _paired_image_lut()
  # np.take expands indices to intp even with out=. Bound the
  # temporary index array to 128 KiB on both arm64 and x86-64.
  block = _CAST_INDICES
  if checkpoint is not None:
    partial = camera + '_cast_offset_ns'
    if checkpoint(partial, 0):
      block = _SHORT_CAST_INDICES
  # The paired LUT is an immutable ndarray. Bind its method once per
  # camera, keeping every block boundary and the unpaired fallback.
  paired_take = table.take if table is not _U8_TO_F16_BITS else None
  for start in range(0, src.size, block):
    if paired_take is None:
      np.take(table, src[start:start+block], out=bits[start:start+block], mode='wrap')
    else:
      # A repeated byte pair needs a single lookup. Prove every word
      # within this checkpoint first, including the short final block.
      part = src[start:start+block]
      target = bits[start:start+block]
      if part[0] == part[-1] and part.min() == part.max():
        target.fill(table[part[0]])
      else:
        paired_take(part, out=target, mode='wrap')
    if checkpoint is not None:
      checkpoint(partial, min(start + block, src.size) * src.itemsize)
  return dest


def _sequence(contract, spec, step, *, original, jetlink=False):
  """Regenerate the deterministic stimulus. Each backend feeds back only its own state."""
  import numpy as np
  from openpilot.tools.jetson import model_accuracy as accuracy
  for i in range(accuracy.CASES):
    feeds = accuracy.feeds_for_case(contract, i, bounded_memory=True, candidate=not original)
    if not original:
      for name in ('img', 'big_img'):
        feeds[name] = _convert_image(feeds[name], np.empty(feeds[name].shape, np.float16), camera=name if jetlink else None)
    step('static', feeds)
    del feeds
  if not jetlink:
    queue, feeds = recurrent_buffers(spec, original=original)
  state = np.zeros(spec.packed_nelem, np.float32)
  reset = True
  # enumerate retains the last yielded tuple across the next camera draw.
  for image, controls in recurrent_stimuli(spec, FRAMES):
    state[:12] = controls
    if jetlink:
      output = step('recurrent', None, stimulus=(image, state, reset))
      reset = False
      del image
    else:
      queue.step_into(image, state, feeds)
      del image
      output = step('recurrent', feeds)
    state[-spec.feat_dim:] = output[0, spec.output_slices['hidden_state']]


def recurrent_stimuli(spec, frames):
  """Only the external stimulus is shared. The calling backend owns its history."""
  import numpy as np
  rng = np.random.default_rng(2019)
  shape = spec.warped_shape
  stride = 0
  for i in range(frames):
    if stride and i % 5 == 0:
      rng.bit_generator.advance(stride)
      image = np.empty(shape, np.uint8)
    elif stride:
      image = rng.bit_generator.random_raw(stride).view(np.uint8).reshape(shape)
    else:
      image = rng.integers(0, 256, shape, dtype=np.uint8)
      # The first image is always overwritten. Before using packed PCG64
      # words for this FE shape, verify the installed NumPy's entire byte
      # stream for that image and its final position, including advance().
      # Compare each packed word directly in 16 KiB blocks. Only this
      # local generator check changes. Replay fingerprints cover all inputs.
      if i == 0 and shape == (2, 6, 128, 256) and type(rng.bit_generator) is np.random.PCG64 and image.flags.c_contiguous:
        words = image.size // 8
        probe = np.random.PCG64(2019)
        matches = all(np.array_equal(row, probe.random_raw(row.size)) for row in image.view(np.uint64).reshape(-1, 2048))
        skip = np.random.PCG64(2019)
        skip.advance(words)
        state = rng.bit_generator.state
        if matches and state['has_uint32'] == 0 and state['state'] == probe.state['state'] == skip.state['state']:
          stride = words
        del probe, skip
    if i % 5 == 0:
      image.fill((i * 17) % 256)
    controls = np.zeros(12, np.float32)
    controls[i % 8] = 1
    controls[8:12] = [1, 0, i / frames, -.125]
    yield image, controls
    del image  # Neither side of the generator needs the previous camera pair during the next draw.


def recurrent_buffers(spec, *, original, image_cast=None, borrow_images=False):
  """Only a synchronous replay can borrow camera windows until the next request."""
  import numpy as np
  from jetlink.queues import PolicyQueues, RingQueue
  cameras = ('img', 'big_img')
  if borrow_images and ((original and image_cast is not None) or spec.frame_skip != 4 or spec.img_buf_shape[:2] != (5, 6)
                        or any(tuple(spec.input_shapes[name]) != (1, 12, *spec.img_buf_shape[2:]) for name in cameras)):
    raise ValueError('Unexpected FE camera history layout')
  queue = PolicyQueues(spec)
  # Keep both histories independent of one another and of the engine's pinned buffers.
  # Every path replaces both default FP16 camera rings. Release them
  # together before allocating destinations or the independent FE histories.
  del queue.img_q, queue.big_img_q
  dest = {name: np.empty(shape, np.uint8 if original and name in cameras else np.float16)
          for name, shape in spec.input_shapes.items() if not (borrow_images and name in cameras)}
  if original and not borrow_images:
    queue.img_q = RingQueue(spec.img_buf_shape, np.uint8)
    queue.big_img_q = RingQueue(spec.img_buf_shape, np.uint8)
    return queue, dest

  convert = _convert_image if image_cast is None else image_cast

  class ImageRing(RingQueue):
    checkpoint = None

    def push(self, value):
      row = self.buf[self.head]
      if borrow_images and image_cast is None and value.size > _CAST_INDICES:
        convert(value, row, camera=self.name, checkpoint=self.checkpoint)
      elif borrow_images and image_cast is not None and self.checkpoint is not None:
        # A native cast has no NumPy block checkpoints. Do not start a
        # late plane or advance the ring if the slot expired in the call.
        partial = self.name + '_cast_offset_ns'
        self.checkpoint(partial, 0)
        convert(value, row)
        self.checkpoint(partial, value.nbytes)
      else:
        convert(value, row)
      super().push(row)

  # The original CPU history stores the unconverted bytes in its own
  # Jetlink ring. Never call the candidate's conversion on the oracle.
  class WindowRing(RingQueue if original else ImageRing):
    checkpoint = None

    # Jetlink samples logical rows 0 and 4 in a five-row ring. Store rows in
    # reverse address order so those two planes are adjacent. Only the wrap
    # needs one mirrored row, once per five requests. Keep the vendor head.
    def __init__(self, shape, name, feeds):
      super().__init__((6, *shape[1:]), np.uint8 if original else np.float16)
      self.name, self.feeds = name, feeds
      self.queued = name + '_queue_offset_ns'
      self.gathered = name + '_gather_offset_ns'
      self.storage = self.buf
      self.buf, self.n = self.storage[4::-1], 5
      # Export exactly one contiguous pair per position. A protected view
      # of the entire ring would force temporary masks for every readback.
      pairs = (self.storage[4-i:6-i].reshape(1, 12, *shape[2:]) for i in range(5))
      self.views = tuple(np.asarray(memoryview(pair).toreadonly()) for pair in pairs)
      feeds[name] = self.views[0]

    def reset(self):
      # Clear the five reversed rows and their mirror in one contiguous
      # pass. All-zero bytes are positive FP16 zero, including the tail.
      self.storage.view(np.uint8).fill(0)
      self.head = 0
      self.feeds[self.name] = self.views[0]

    def push(self, value):
      if self.feeds.get(self.name) is not self.views[self.head]:
        raise ValueError('Changed FE camera destination')
      super().push(value)
      if self.checkpoint is not None:
        self.checkpoint(self.queued)
      self.feeds[self.name] = self.views[self.head]

    def gather(self, step, out):
      view = self.views[self.head]
      if (step != 4 or out.shape != (2, *self.buf.shape[1:]) or out.dtype != self.storage.dtype or out.flags.writeable
          or not out.flags.c_contiguous or out.ctypes.data != view.ctypes.data or self.feeds.get(self.name) is not view):
        raise ValueError('Unexpected FE camera gather')
      if self.head == 0:
        self.storage[5] = self.storage[0]
      if self.checkpoint is not None:
        self.checkpoint(self.gathered)
      return out

  if borrow_images:
    queue.img_q, queue.big_img_q = (WindowRing(spec.img_buf_shape, name, dest) for name in cameras)
  else:
    queue.img_q = ImageRing(spec.img_buf_shape, np.float16)
    queue.big_img_q = ImageRing(spec.img_buf_shape, np.float16)
  return queue, dest


def _interface_hash(contract, spec):
  raw = json.dumps([contract, spec], sort_keys=True, separators=(',', ':'), allow_nan=False)
  return hashlib.sha256(raw.encode()).hexdigest()


@lru_cache(maxsize=16)
def _tensor_header(name, shape):
  # The FE layout repeats across frames. Cache only the immutable JSON
  # metadata, never a tensor, camera buffer or prior digest.
  return json.dumps([name, shape]).encode()


def _hash_block_bytes(narrow):
  return (64 if narrow else 256) * 1024


def _reference_workspace():
  """Private to one synchronous UINT8 oracle, never the Jetlink candidate."""
  import numpy as np
  table = np.arange(256, dtype=np.float16).view(np.uint16)
  if table.shape != (256,):
    raise ValueError('Incomplete FE reference camera table')
  table.flags.writeable = False
  # Bound conversion and intp indices to 60 KiB on 64-bit. A full
  # lookup overwrites the indices before use, including on the next row.
  scratch = np.empty(6144, np.uint16)
  index_bytes = bytearray(scratch.size * np.dtype(np.intp).itemsize)
  indices = np.ndarray(scratch.size, np.intp, buffer=index_bytes)
  # A full view and the short tail must share the same ndarray base.
  return table, table.take, scratch, index_bytes, indices[:]


def _input_hash(feeds, *, original=False, hash_progress=None, check_budget=None, workspace=None):
  """Hash every tensor as supplied to the candidate, before it can be overwritten."""
  import numpy as np
  digest = hashlib.sha256()
  if original:
    table, lookup, scratch, index_bytes, indices = _reference_workspace() if workspace is None else workspace
  for name, value in sorted(feeds.items()):
    image = original and name in ('img', 'big_img')
    if not value.flags.c_contiguous or value.dtype != (np.uint8 if image else np.float16):
      raise ValueError('Unexpected FE replay input format')
    digest.update(_tensor_header(name, value.shape))
    # The CPU reference has a separate watchdog reserve, including the
    # normalization work before the next ORT call. Keep its digest order
    # and 60 KiB scratch bound independent of the paced Jetlink checks.
    if check_budget is not None:
      check_budget()
    if image:
      # Only the two UINT8 inputs differ in the reviewed export. Limit
      # temporary conversion to 64 KiB instead of copying whole images.
      flat = value.reshape(-1)
      # Both FE cameras consist of whole blocks. Reuse the two views
      # across the pair and slice only for a short final block.
      complete = flat.size - flat.size % scratch.size
      uniform = False
      for part in flat[:complete].reshape(-1, scratch.size):
        # Only an exact byte match may reuse the previous FP16 block.
        # A lookup overwrites the indices, so invalidate before using it.
        if not uniform or not index_bytes.startswith(part):
          uniform = part[0] == part[-1] and part.min() == part.max()
          if uniform:
            scratch.fill(table[part[0]])
            memoryview(index_bytes)[:part.size] = part
          else:
            indices[:] = part
            lookup(indices, out=scratch, mode='wrap')
        digest.update(scratch)
        if check_budget is not None:
          check_budget()
      if complete < flat.size:
        part = flat[complete:]
        index = indices[:part.size]
        index[:] = part
        digest.update(lookup(index, out=scratch[:part.size], mode='wrap'))
        if check_budget is not None:
          check_budget()
    elif hash_progress is not None and name in ('big_img', 'img'):
      # A header or the intervening state tensors can consume the rest of
      # the slot before the next camera starts. Check before touching it.
      # The caller can shorten updates as the budget shrinks. Never
      # predict a failure or skip digest bytes.
      narrow = hash_progress()
      if value.nbytes <= 64 * 1024:
        digest.update(value)
        hash_progress(name, value.nbytes)
      else:
        data = memoryview(value).cast('B')
        start = 0
        while start < len(data):
          block = _hash_block_bytes(narrow)
          part = data[start:start + block]
          digest.update(part)
          start += len(part)
          # Equal-sized blocks can lose one check and repeat the next.
          # Report the end position within this camera, not a byte count.
          narrow = hash_progress(name, start)
    else:
      # A check after the header must precede even a short state read.
      # Otherwise a late header can be masked by a subsequent clock reversal.
      if hash_progress is not None:
        hash_progress(name, 0)
      digest.update(value)
      if check_budget is not None:
        check_budget()
      if hash_progress is not None:
        hash_progress(name, value.nbytes)
  return digest.hexdigest()


def _history_hash(frames):
  return hashlib.sha256(''.join(frames).encode('ascii')).hexdigest()


def _sha(value):
  return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _verified_frames(evidence):
  frames = evidence.get('frame_hashes') if isinstance(evidence, dict) else None
  # Compare every cycle with the same immutable sequence we actually verified.
  frames = tuple(frames) if type(frames) is list and len(frames) == 8 + FRAMES else ()
  if (not frames or not all(_sha(v) for v in frames)
      or evidence.get('machine') != platform.machine() or evidence.get('inputs_sha256') != _history_hash(frames)):
    raise ValueError('Incomplete or foreign FE input history')
  return frames


def _verified_baseline(baseline):
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  contract, spec, evidence, outputs = baseline
  if (contract['sha256'] != MODEL_SHA or spec.sha256 != MODEL_SHA
      or type(outputs) not in (list, tuple) or len(outputs) != 8 + FRAMES):
    raise ValueError('Incomplete FE baseline')
  # The paced digest covers only the first cycle. Freeze row references
  # without duplicating the 762,496 output bytes or accepting mutable buffers.
  outputs = tuple(outputs)
  if any(type(row) is not tuple or len(row) != 2 or type(row[1]) is not bytes or len(row[1]) != 5152 for row in outputs):
    raise ValueError('Invalid FE reference output')
  return contract, spec, evidence, outputs, _verified_frames(evidence)


def checked_cpu_runner(cpu, images, version, *, check_budget=None, call_cost=None, check_stamp=None):
  """Bind FE comparison to the original CPU session and bounded allocator settings."""
  session = cpu.session
  last_end = 0

  def check(bound_options=None):
    if check_budget is not None:
      check_budget()
    if (cpu.session is not session or session.get_providers() != ['CPUExecutionProvider']
        or not isinstance(version, str) or not version.strip() or cpu.evidence.get('version') != version
        or cpu.evidence.get('graph_optimization') != 'disabled' or cpu.fp16_images != images):
      raise ValueError('Unexpected ONNX Runtime CPU backend')
    options = session.get_session_options()
    # ORT set_providers() can rebuild the native session without replacing
    # its wrapper or changing provider names. Pin the live options object
    # returned by the public API, without holding another native session.
    if ((bound_options is not None and options is not bound_options)
        or options.intra_op_num_threads != 1 or options.inter_op_num_threads != 1
        or int(options.graph_optimization_level) != 0  # ORT_DISABLE_ALL
        or options.enable_cpu_mem_arena is not False or options.enable_mem_pattern is not False):
      raise ValueError('Unexpected ONNX Runtime CPU backend settings')
    return options

  def run(feeds):
    nonlocal last_end
    check(initial_options)
    # Provider and option queries may consume the remaining replay reserve.
    # Keep this guard outside the measured model call.
    if check_budget is not None:
      check_budget()
    if call_cost is not None:
      start = time.monotonic_ns()
      if type(start) is not int or start < last_end:
        raise ContinuousBudgetError('Invalid FE CPU call start')
      if check_stamp is not None:
        check_stamp(start)
    result = cpu.run(feeds)
    if call_cost is not None:
      # A later guard sample cannot repair a reversed model interval.
      # Count a completed late call, but never write its output to history.
      last_end = time.monotonic_ns()
      if type(last_end) is not int or last_end <= start:
        raise ContinuousBudgetError('Invalid FE CPU call interval')
      call_cost['total_ns'] += last_end - start
      call_cost['calls'] += 1
      if check_stamp is not None:
        check_stamp(last_end)
    check(initial_options)  # An in-call fallback or replacement invalidates even the last prediction.
    return result

  initial_options = check()
  return run


def reference(source, *, check_budget=None, memory=None):
  """Close ORT before the second session or TRT. Keep 762,496 output bytes, no images."""
  import numpy as np
  from jetlink.onnx_meta import OnnxMeta
  from jetlink.spec import sha256_file, spec_from_meta
  from openpilot.tools.jetson import model_accuracy as accuracy
  from openpilot.tools.jetson.onnx_contract import inspect_model, validate_outputs
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  contract = inspect_model(source, MODEL_SHA)
  # Both the contract scan and the independent full-file hash can
  # consume the remaining replay reserve before the next ORT session.
  _cpu_room(check_budget)
  # Use Jetlink's metadata entry point with the verified original interface.
  # Keep its independent file hash without a second full ONNX parser/allocator.
  digest, size = sha256_file(str(source))
  if digest != MODEL_SHA or size != contract['nbytes']:
    raise ValueError('FE source changed during contract inspection')
  _cpu_room(check_budget)
  meta = OnnxMeta(inputs={v['name']: tuple(v['shape']) for v in contract['inputs']},
                  outputs={v['name']: tuple(v['shape']) for v in contract['outputs']},
                  props=contract['metadata'])
  spec = spec_from_meta(meta, digest, size, frame_skip=4)
  if spec.sha256 != MODEL_SHA or spec.nbytes != size:
    raise ValueError('Unexpected FE queue specification')
  require_reserve()
  _cpu_trim('reference', memory)
  _cpu_room(check_budget)
  outputs = []
  frames = []
  with closing(accuracy.CPUReference(source, threads=1, bounded_memory=True)) as original:
    run = checked_cpu_runner(original, set(), original.evidence.get('version'), check_budget=check_budget)

    # Like the long oracle, this synchronous session needs one private
    # normalization buffer, not another allocation per frame.
    workspace = _reference_workspace()

    def step(group, inputs):
      frames.append(_input_hash(inputs, original=True, check_budget=check_budget, workspace=workspace))
      expected = run(_readonly_feeds(inputs))
      validate_outputs(expected, {'outputs': (1, 2576)}, {'outputs': np.float16})
      outputs.append((group, expected['outputs'].tobytes()))
      return expected['outputs']
    _sequence(contract, spec, step, original=True)
    evidence = dict(original.evidence, intra_op_threads=1, machine=platform.machine(), frame_hashes=frames,
                    inputs_sha256=_history_hash(frames), interface_sha256=_interface_hash(contract, spec.to_dict()))
    return contract, spec, evidence, tuple(outputs)


def _exchange(link, stimulus, execute):
  # Keep the original FP32 words outside the transport. A one-bit change
  # to feedback can disappear in both FP16 queues and the final output.
  _, state, _ = stimulus
  words = state.tobytes()

  def checked(feeds):
    if state.tobytes() != words:
      raise ValueError('FE packed state changed before launch')
    return execute(feeds)

  # The worker can lose the remainder of the slot between waking and
  # snapshotting the FP32 feedback. Check again before entering Jetlink.
  if link.request_checkpoint is not None:
    link.request_checkpoint('send_start_offset_ns')
  result = link.exchange(*stimulus, checked)
  if state.tobytes() != words:
    raise ValueError('FE packed state changed after reply')
  return result


def compare(baseline, run, *, audit=None, timings=None, jetlink=False):
  import numpy as np
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  contract, spec, evidence, outputs, frames = _verified_baseline(baseline)
  link = None
  if jetlink:
    from openpilot.tools.jetson.fe_jetlink import Replay
    link = Replay(spec)
  report = dict(machine=platform.machine(), source_sha256=MODEL_SHA, candidate_sha256=CANDIDATE, synthetic=True,
                vehicle_approved=False, production_cache_published=False,
                reference={k: v for k, v in evidence.items() if k != 'frame_hashes'})
  inputs, input_times = [], []
  durations = []
  reference_hash = hashlib.sha256()
  candidate_hash = hashlib.sha256()
  output_times, link_times, call_times = [], [], []
  previous_end = None

  def step(group, feeds, *, stimulus=None):
    nonlocal previous_end
    label, data = outputs[len(durations)]
    if label != group:
      raise ValueError('FE frame order changed')
    expected = _frozen_output(data)
    start = time.perf_counter_ns()
    checked = hash_start = backend_end = start

    def execute(prepared):
      nonlocal checked, hash_start, backend_end
      if stimulus is not None:
        hash_start = time.perf_counter_ns()
      inputs.append(_input_hash(prepared))
      checked = time.perf_counter_ns()
      if (link is not None or timings is not None) and inputs[-1] != frames[len(durations)]:
        raise ValueError('FE replay input history changed')
      values = run(prepared)
      backend_end = time.perf_counter_ns()
      return values

    actual = execute(feeds) if stimulus is None else _exchange(link, stimulus, execute)
    returned = time.perf_counter_ns()
    record(report, group, actual, expected)
    reference_hash.update(data)
    candidate_hash.update(actual['outputs'].tobytes())
    end = time.perf_counter_ns()
    # A single reversed interval can disappear in both p95 and the maximum.
    # Verify each synchronized call against its own outer clock first.
    if (previous_end is not None and start < previous_end) or not start <= hash_start <= checked < backend_end <= returned <= end:
      raise ValueError('FE replay clock reversed or stalled')
    if timings is not None:
      if len(timings) != len(durations) + 1 or len(timings[-1]) != 4:
        raise ValueError('Incomplete FE GPU clock samples')
      setup, launch, synced, verified = timings[-1]
      if not checked <= setup <= launch < synced <= verified <= backend_end:
        raise ValueError('FE GPU clock outside the measured call')
    previous_end = end
    durations.append((end - start) / 1e6)
    input_times.append((checked - hash_start) / 1e6)
    call_times.append((backend_end - checked) / 1e6)
    output_times.append((end - returned) / 1e6)
    if stimulus is not None:
      link_times.append(((hash_start - start) + (returned - backend_end)) / 1e6)
    # Only independent control runs fall outside the measured frame.
    if audit is not None:
      audit(report, feeds if stimulus is None else link.inputs, actual)
    return actual['outputs']

  if link is None:
    _sequence(contract, spec, step, original=False)
  else:
    _sequence(contract, spec, step, original=False, jetlink=True)
    if link.completed != FRAMES or link.resets != 1:
      raise ValueError('Incomplete FE Jetlink history')
    report.update(jetlink_frames=link.completed, jetlink_resets=link.resets)
  if len(durations) != len(outputs):
    raise ValueError('Incomplete FE replay')
  report['candidate_call_ms'] = dict(samples=len(durations), maximum=max(durations), p95=float(np.percentile(durations, 95)),
                                     at_least_50_ms=sum(v >= 50 for v in durations))
  for name, values in (('input_hash_ms', input_times), ('output_check_ms', output_times),
                       ('backend_call_ms', call_times), ('jetlink_ms', link_times)):
    if values:
      report[name] = dict(samples=len(values), maximum=max(values), p95=float(np.percentile(values, 95)))
  report.update(reference_outputs_sha256=reference_hash.hexdigest(), candidate_outputs_sha256=candidate_hash.hexdigest())
  report['inputs_sha256'] = _history_hash(inputs)
  report['bit_exact'] = (report['inputs_sha256'] == report['reference']['inputs_sha256']
                         and reference_hash.digest() == candidate_hash.digest()
                         and all(report[key]['different_values'] == 0 for key in ('static', 'recurrent')))
  return report


def cpu_check(trial, *, baseline=None, jetlink=False, check_budget=None):
  from openpilot.tools.jetson.model_accuracy import CPUReference
  from openpilot.tools.jetson.prepare_engine import digest
  path = Path(trial['onnx'])
  if digest(path) != CANDIDATE:
    raise ValueError('FE candidate changed before reference check')
  if baseline is None:
    baseline = reference(Path(trial['source']), check_budget=check_budget)
  if check_budget is not None:
    _cpu_room(check_budget)
  with closing(CPUReference(path, threads=1, bounded_memory=True)) as candidate:
    run = checked_cpu_runner(candidate, {'img', 'big_img'}, baseline[2].get('version'), check_budget=check_budget)
    return compare(baseline, lambda inputs: run(_readonly_feeds(inputs)), jetlink=jetlink)


class _ReserveError(MemoryError):
  def __init__(self, available):
    super().__init__('FE experiment requires 2 GiB available host memory')
    self.available = available if type(available) is int and 0 <= available < 2 << 30 else None


def require_reserve():
  # No CUDA initialization in the supervisor. Preserve headroom for the resident display.
  from openpilot.tools.jetson.engine_experiments import _host_memory
  available = _host_memory().get('MemAvailable_bytes')
  if type(available) is not int or available < 2 << 30:
    raise _ReserveError(available)


def reset_gpu_buffers(engine, expected=None, checkpoint=None):
  import numpy as np
  # FE bindings are checked before warmup. A full D2H copy can still carry a
  # stale result if the device failed to rewrite any output. Queue the same
  # sentinel before graph launch or raw enqueue on Jetlink's synchronized stream.
  from jetlink.server.backends.trt import cudart
  # Use Carrot's stream-ordered memset on the disposable FE bindings only.
  # A skipped H2D must fail even when consecutive frames have the same bits.
  # 0xffff is a NaN for every reviewed FE FP16 input.
  output = engine.outputs['outputs']
  if expected is not None and (not isinstance(expected, bytes) or len(expected) != output.nbytes):
    raise ValueError('Invalid FE pinned output reference')
  mask = getattr(engine, 'fe_reset_mask', None)
  for name, binding in engine.inputs.items():
    base = int(binding.device_ptr)
    if name == 'features_buffer' and mask is not None:
      # Jetlink synchronizes this stream before the host mask is reused.
      # Fill 0xffXX (NaN) with every low byte inverted. One upload even
      # when many low bytes in the 24-frame history are 0xff.
      np.bitwise_and(binding.host.view(np.uint16), 0xff, out=mask)
      np.bitwise_not(mask, out=mask)
      if checkpoint is not None:
        checkpoint(name)
      cudart.memcpy_h2d_async(base, mask.ctypes.data, binding.nbytes, engine.stream)
      continue
    if checkpoint is not None:
      checkpoint(name)
    cudart.check(cudart._rt.cudaMemsetAsync(base, 0xff, binding.nbytes, engine.stream))
    # Neither byte of any UINT8 pixel expanded to FP16 can be 0xff.
    # Keep byte corrections on small inputs and engines without a mask.
    if name not in ('img', 'big_img'):
      for offset in np.flatnonzero(binding.host.view(np.uint8) == 0xff):
        if checkpoint is not None:
          checkpoint(name, int(offset))
        cudart.check(cudart._rt.cudaMemsetAsync(base + int(offset), 0xfe, 1, engine.stream))
  if expected is None:  # Warm-up has no original CPU frame.
    output.host.fill(float('nan'))
  else:
    # A fixed FP16 NaN (0x7e00) lets a skipped low byte look like +0.
    # Preserve a quiet NaN high byte and complement every original low
    # byte. Neither byte can now match a finite reference by omission.
    bits = output.host.view(np.uint16).reshape(-1)
    np.bitwise_and(np.frombuffer(expected, dtype=np.uint16), 0xff, out=bits)
    np.bitwise_xor(bits, 0x7eff, out=bits)
  if checkpoint is not None:
    checkpoint('outputs')
  cudart.memcpy_h2d_async(output.device_ptr, output.host_ptr, output.nbytes, engine.stream)
  return output.host


def gpu_snapshot(engine, runner, stages=None, expected=None, before_launch=None):
  try:
    host = reset_gpu_buffers(engine, expected, getattr(before_launch, 'reset_checkpoint', None))
    if before_launch is not None:
      before_launch()
    if stages is not None:
      stages.append(time.perf_counter_ns())  # Guard time belongs to setup, still inside the full call.
  except BaseException:
    # A partial reset may already have enqueued asynchronous reads of the
    # pinned mask. Complete them before releasing or reusing these buffers.
    from jetlink.server.backends.trt import cudart
    cudart.stream_sync(engine.stream)
    raise
  values = runner()
  if stages is not None:
    stages.append(time.perf_counter_ns())
  if not isinstance(values, dict) or set(values) != {'outputs'} or values['outputs'] is not host:
    raise ValueError('FE replay lost the pinned output binding')
  return {'outputs': host.copy()}


def _check_reset_sources(engine, feeds):
  mask = getattr(engine, 'fe_reset_mask', None)
  if mask is not None:
    import numpy as np
    if any(np.shares_memory(mask, source) for source in feeds.values()):
      raise ValueError('FE feed overlaps reset mask')


def checked_warm(engine, feeds, *, verify):
  """Check both synchronized startup outputs inside the pinned Jetlink warm sequence."""
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  run = engine.run
  outputs = []
  graph = None

  def checked():
    nonlocal graph
    graph = engine.graph_exec
    # The first call must be plain, the optional second call a graph replay.
    if len(outputs) >= 2 or (graph is not None) != bool(outputs):
      raise ValueError('Unexpected FE warm sequence')
    verify()
    _check_reset_sources(engine, feeds)
    verify_pinned_inputs(engine, feeds)
    values = gpu_snapshot(engine, run, expected=outputs[0] if outputs else None, before_launch=verify)
    if engine.graph_exec is not graph:
      raise ValueError('FE graph changed during a warm inference')
    verify_device_inputs(engine, feeds, verify, snapshot=values['outputs'], checkpoint=getattr(verify, 'readback_checkpoint', None))
    validate_outputs(values, {'outputs': (1, 2576)}, {'outputs': np.float16})
    outputs.append(values['outputs'].tobytes())
    if outputs[-1] != outputs[0]:
      raise ValueError('FE first graph output differs from plain warm run')
    return values

  # Only instrument this disposable worker instance. Preserve the vendor's
  # capture and fallback behavior, and restore inherited method lookup on exit.
  local = 'run' in vars(engine)
  if '_fe_capture_guard' in vars(engine):
    raise ValueError('FE warmup already in progress')
  engine.run = checked
  try:
    engine._fe_capture_guard = verify
    mode = engine.warm()
  finally:
    vars(engine).pop('_fe_capture_guard', None)
    if local:
      engine.run = run
    else:
      del engine.run
  if engine.graph_exec is not graph or len(outputs) != 1 + int(graph is not None):
    raise ValueError('Incomplete FE warm sequence')
  verify()
  verify_pinned_inputs(engine, feeds)
  # The benchmark takes its baseline from this pinned host after warm() returns.
  if engine.outputs['outputs'].host.tobytes() != outputs[0]:
    raise ValueError('FE benchmark baseline changed after warm inference')
  return mode


def binding_guard(engine):
  """Pin the context, stream and registered tensor addresses before graph capture."""
  if not hasattr(engine, 'outputs') or set(engine.outputs) != {'outputs'}:
    raise ValueError('Missing FE pinned bindings')
  context, stream = engine.context, engine.stream
  # Retain references, not copies of images. Comparing only graph availability
  # or comparing two aliases of the same mutable Binding misses replacements.
  buffers = [(name, b, b.host, b.host_ptr, b.device_ptr, b.nbytes, b.host.shape, b.host.dtype)
             for side in (engine.inputs, engine.outputs) for name, b in side.items()]

  mask = getattr(engine, 'fe_reset_mask', None)
  if mask is not None:
    import numpy as np
    address = mask.ctypes.data
    feature_shape = engine.inputs['features_buffer'].host.shape
    if any(np.shares_memory(mask, host) for _, _, host, *_ in buffers):
      raise ValueError('FE reset mask overlaps pinned storage')

  def verify():
    if (getattr(engine, 'fe_reset_mask', None) is not mask or
        (mask is not None and (engine._fe_reset_ptr != address or mask.ctypes.data != address
                               or mask.shape != feature_shape or mask.dtype != np.uint16
                               or not mask.flags.c_contiguous or not mask.flags.writeable))):
      raise ValueError('FE pinned reset mask changed')
    if engine.context is not context or engine.stream != stream or len(engine.inputs) != len(buffers) - 1 or len(engine.outputs) != 1:
      raise ValueError('FE pinned replay context, stream or binding count changed')
    for name, binding, host, ptr, device, size, shape, dtype in buffers:
      is_input = name != 'outputs'
      current = (engine.inputs if is_input else engine.outputs).get(name)
      if (current is not binding or current.host is not host or current.host_ptr != ptr or host.ctypes.data != ptr
          or current.device_ptr != device or context.get_tensor_address(name) != device
          or current.nbytes != size or host.nbytes != size
          or host.shape != shape or host.dtype != dtype or not host.flags.c_contiguous or not host.flags.writeable
          or (is_input and engine.host_input(name) is not host)):
        raise ValueError('FE pinned replay binding changed')
  return verify


def verify_pinned_inputs(engine, feeds):
  """Check synchronized host inputs before a subsequent copy can hide changed bits."""
  import numpy as np
  from openpilot.tools.jetson.engine_candidates import same_input_bits
  # Verify coverage again after synchronization. A missing source would
  # otherwise skip its device comparison, including on the final frame.
  if feeds.keys() != engine.inputs.keys():
    raise ValueError('FE pinned input set changed during inference')
  for name, value in feeds.items():
    host = engine.inputs[name].host
    if (host.dtype != np.float16 or value.dtype != np.float16 or host.shape != value.shape
        or not host.flags.c_contiguous or not value.flags.c_contiguous
        or np.shares_memory(host, value) or not same_input_bits(name, host, value)):
      raise ValueError(f'FE pinned input changed during inference: {name}')


def verify_device_inputs(engine, feeds, verify, *, snapshot=None, checkpoint=None):
  """Read back all FE inputs and the output in one stream synchronization."""
  import numpy as np
  from jetlink.server.backends.trt import cudart
  # Audit the exact snapshot passed to the comparator. A late write to
  # both the device and pinned host can otherwise agree with itself.
  verify()
  verify_pinned_inputs(engine, feeds)
  output = engine.outputs['outputs'].host
  reply = (snapshot if snapshot is not None else output).tobytes()
  if snapshot is not None and output.tobytes() != reply:
    raise ValueError('FE pinned output changed before device readback')
  # The inference stream is synchronized. Invert each host bit before the
  # copy so even a missing byte of D2H cannot preserve the expected value.
  # A partial output copy can leave a finite, apparently correct FP16
  # value (the low byte of the NaN sentinel is zero). Save the original
  # 5,152-byte reply, then independently audit the device output too.
  if checkpoint is not None:
    checkpoint('readback_start_offset_ns')
  stream = engine.stream
  try:
    for index, binding in enumerate((*engine.inputs.values(), engine.outputs['outputs']), 1):
      bits = binding.host.view(np.uint16)
      np.bitwise_not(bits, out=bits)
      if checkpoint is not None:
        checkpoint('readback_ready_offset_ns')
      cudart.memcpy_d2h_async(binding.host_ptr, binding.device_ptr, binding.nbytes, stream)
      if checkpoint is not None:
        checkpoint('readback_submit_offset_ns', index)
  finally:
    # Even a failed enqueue or an expired slot can leave earlier D2H
    # operations writing into pinned storage. Drain the original stream.
    cudart.stream_sync(stream)
  if checkpoint is not None:
    checkpoint('readback_sync_offset_ns')
  verify()
  verify_pinned_inputs(engine, feeds)
  if output.tobytes() != reply:
    raise ValueError('FE pinned output differs from device readback')


def pinned_replay(engine, *, verify_buffers=None):
  """Bind both FE replay phases to the buffers used for Jetlink graph capture."""
  from openpilot.tools.jetson.engine_candidates import load_verified_inputs
  if verify_buffers is None:
    verify_buffers = binding_guard(engine)
  graph = engine.graph_exec
  checked = 0

  def verify():
    if engine.graph_exec is not graph:
      raise ValueError('FE pinned replay graph changed')
    verify_buffers()

  def run(feeds, *, raw=False, stages=None, expected=None, before_launch=None):
    nonlocal checked
    if stages is not None:
      stages.append(time.perf_counter_ns())
    verify()
    _check_reset_sources(engine, feeds)
    load_verified_inputs(engine, feeds)
    before_reset = getattr(before_launch, 'before_reset', None)
    if before_reset is not None:
      before_reset()
    value = gpu_snapshot(engine, engine.run_without_graph if raw else engine.run, stages, expected, before_launch)
    checkpoint = getattr(before_launch, 'readback_checkpoint', None)
    if checkpoint is not None:
      checkpoint('engine_done_offset_ns')
    verify_device_inputs(engine, feeds, verify, snapshot=value['outputs'], checkpoint=checkpoint)
    checked += 1
    if stages is not None:
      stages.append(time.perf_counter_ns())
    return value

  run.targeted_reset = True
  run.io_readbacks = lambda: checked
  return run, verify


def _readonly_feeds(feeds):
  """Give the executor no writable handle to the already fingerprinted queue."""
  from types import MappingProxyType
  import numpy as np
  return MappingProxyType({name: np.asarray(memoryview(value).toreadonly()) for name, value in feeds.items()})


def _readback_counter(run):
  # Keep the audit tied to the original runner throughout the replay.
  counter = getattr(run, 'io_readbacks', None)
  if counter is None:
    return None

  def read():
    if getattr(run, 'io_readbacks', None) != counter:
      raise ValueError('FE readback source changed')
    return counter()

  return read


def _readback_delta(readbacks, before, calls):
  current = readbacks()
  if type(current) is not int or current != before + calls:
    raise ValueError(f'FE readback count changed at call {calls}')
  return current - before


def gpu_check(trial, engine, *, baseline=None, replay=None, jetlink=False, check_room=None):
  import numpy as np
  run = replay if replay is not None else pinned_replay(engine)[0]
  wanted = tuple(_verified_frames(baseline[2])) if baseline is not None else None
  timings = []
  readbacks = _readback_counter(run)
  if readbacks is None:
    raise ValueError('Missing FE readback source')
  before = readbacks()
  if type(before) is not int or before < 0:
    raise ValueError('Invalid FE initial readback count')
  calls = 0

  def audited(feeds, **options):
    nonlocal calls
    # The measured, raw and repeat calls all precede the paced trial.
    # Protect its remaining slots and the memory floor even if a reset
    # blocks and the transient dip recovers before the next readback.
    if check_room is not None:
      check_room()
      options['before_launch'] = check_room
    output = run(_readonly_feeds(feeds), **options)
    if check_room is not None:
      check_room()
    calls += 1
    _readback_delta(readbacks, before, calls)
    return output

  def measured(feeds):
    # Jetlink's synchronized run includes the engine's own transfers. Do
    # not describe this host interval as CUDA kernel time or subtract it.
    stamps = []
    expected = baseline[3][len(timings)][1] if baseline is not None else None
    output = audited(feeds, stages=stamps, expected=expected)
    timings.append(stamps)
    return output

  def audit(report, feeds, actual):
    # Account for only the first, synchronized inference in candidate_call_ms.
    # Use the same inputs for both controls, never advance the recurrent queues.
    captured = engine.graph_exec is not None
    if report.setdefault('cuda_graph_captured', captured) != captured:
      raise ValueError('GPU replay mode changed')
    expected = baseline[3][len(timings) - 1][1] if baseline is not None else None
    for group, raw in (('raw_vs_replay', True), ('repeat_vs_replay', False)):
      # The queue remains writable between calls. A changed source and
      # its device readback may agree even when the CPU input differed.
      if wanted is not None and _input_hash(feeds) != wanted[len(timings) - 1]:
        raise ValueError(f'FE GPU input history changed before {group}')
      record(report, group, audited(feeds, raw=raw, expected=expected), actual)

  report = compare(baseline, measured, audit=audit, timings=timings, jetlink=jetlink)
  report['io_readbacks'] = _readback_delta(readbacks, before, calls)
  for name, samples in zip(('input_setup_ms', 'engine_sync_ms', 'readback_check_ms'),
                           np.diff(np.asarray(timings, dtype=np.int64), axis=1).T / 1e6, strict=True):
    report[name] = dict(samples=len(samples), maximum=float(samples.max()), p95=float(np.percentile(samples, 95)))
  report['bit_exact'] &= all(report[name]['different_values'] == 0 for name in ('raw_vs_replay', 'repeat_vs_replay'))
  return report


PACED_FRAMES = 9001
PERIOD_NS = 50_000_000
_REQUEST_PARTIAL = {'send_copy_offset_ns': 'send_offset_ns',
                    'img_cast_offset_ns': 'img_queue_offset_ns', 'big_img_cast_offset_ns': 'big_img_queue_offset_ns'}
_PREPARE_TIMES = ('stimulus_offset_ns', 'history_read_offset_ns', 'stimulus_hash_offset_ns')
_REQUEST_TIMES = ('send_start_offset_ns', 'client_start_offset_ns', 'send_offset_ns', 'request_header_offset_ns',
                  'input_first_plane_offset_ns', 'input_image_checked_offset_ns', 'input_checked_offset_ns',
                  'queue_start_offset_ns', 'img_queue_offset_ns', 'big_img_queue_offset_ns',
                  'img_gather_offset_ns', 'big_img_gather_offset_ns', 'queue_end_offset_ns')
_REPLY_TIMES = ('reply_copy_offset_ns', 'reply_copied_offset_ns', 'reply_ready_offset_ns',
                'reply_received_offset_ns', 'reply_decode_offset_ns')
TIMING_FAILURE_KEYS = ('timing_failure_frame', 'early_setup_ns', 'ready_offset_ns', 'wait_offset_ns', 'dispatch_offset_ns',
                       'copy_begin_offset_ns', 'copy_image_offset_ns', 'copy_second_offset_ns', 'copy_state_offset_ns', 'copy_end_offset_ns',
                       'copy_thread_ns', 'compare_thread_ns', 'terminal_offset_ns',
                       *_PREPARE_TIMES, 'history_read_thread_ns', 'stimulus_hash_thread_ns',
                       *_REQUEST_TIMES, *_REPLY_TIMES, 'request_thread_ns', 'hash_thread_ns',
                       'send_copy_offset_ns', 'img_cast_offset_ns', 'big_img_cast_offset_ns',
                       'cast_peak_ns', 'cast_peak_thread_ns', 'cast_peak_camera', 'cast_peak_bytes',
                       'hash_peak_ns', 'hash_peak_thread_ns', 'hash_peak_camera', 'hash_peak_bytes',
                       'action_t_hash_offset_ns', 'desire_pulse_hash_offset_ns', 'features_buffer_hash_offset_ns', 'traffic_convention_hash_offset_ns',
                       'hash_start_offset_ns', 'big_img_hash_offset_ns', 'img_hash_offset_ns', 'camera_hashed_bytes', 'hash_offset_ns',
                       'reset_offset_ns', 'reset_progress_offset_ns', 'reset_submitted',
                       'launch_offset_ns', 'engine_done_offset_ns', 'readback_start_offset_ns',
                       'readback_ready_offset_ns', 'readback_submit_offset_ns', 'readback_submitted', 'readback_sync_offset_ns',
                       'finished_offset_ns', 'returned_offset_ns', 'audited_offset_ns', 'compared_offset_ns', 'end_offset_ns')


def panel_sample(path=Path('/dev/shm/nexo-jetson/hud-status.json')):
  """Only read the existing renderer. Never acquire a display or send it test frames."""
  import os
  import stat
  try:
    with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK | os.O_NOFOLLOW)) as stream:
      info = os.fstat(stream.fileno())
      if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 65536:
        return None
      panel = json.loads(stream.read(info.st_size))
    trace = panel['hud_pipeline_trace']
    stamp = trace['last_write_mono']
    counters = tuple(trace[k] for k in ('completed_writes', 'vehicle_writes', 'panel_interval_over_50ms', 'panel_interval_over_100ms'))
    if (type(stamp) in (int, float) and 0 < stamp <= 1e10 and stamp == panel['updated'] == panel['last_panel_send_mono']
        and type(panel['pid']) is int and panel['pid'] > 0 and all(type(n) is int and 0 <= n < 1 << 63 for n in counters)
        and counters[1] <= counters[0] and counters[3] <= counters[2] < counters[0]):
      point = (round(stamp * 1e9), panel['pid'], *counters)
      # Preserve reports with just the two fixed buckets. Never infer
      # the number of 150 ms gaps from them, or mix old and new samples.
      if not any(k in trace for k in ('panel_gap_count', 'panel_gap_threshold_s', 'clock_generation')):
        return point
      generation, gaps = trace['clock_generation'], trace['panel_gap_count']
      if (trace['panel_gap_threshold_s'] == .15 and type(generation) is int and 0 <= generation < 1 << 63
          and type(gaps) is int and 0 <= gaps <= counters[3]):
        return *point, gaps, generation
  except (OSError, KeyError, ValueError, TypeError, RecursionError):
    pass
  return None


def panel_overlap(samples, start, end):
  """Use the Jetson monotonic clock of the paced worker. Do not extrapolate across either boundary."""
  points = []
  for now, value in samples:
    if not value or len(value) not in (6, 8) or not 0 <= now - value[0] < 2_000_000_000:
      return None
    if start <= value[0] <= end:
      points.append(value)
  if len(points) < 2 or points[0][0] - start > 2_000_000_000 or end - points[-1][0] > 2_000_000_000:
    return None
  for a, b in zip(points, points[1:], strict=False):
    writes, vehicle, over50, over100 = (y-x for x, y in zip(a[2:6], b[2:6], strict=True))
    if (a[1] != b[1] or len(a) != len(b) or not 0 < b[0] - a[0] <= 2_000_000_000 or not 0 <= vehicle <= writes
        or not 0 <= over100 <= over50 <= writes or writes == 0):
      return None
    if len(a) == 8:
      over150 = b[6] - a[6]
      if a[7] != b[7] or not 0 <= over150 <= over100:
        return None
      # Consecutive samples must fit all four interval buckets, even if
      # their overall totals are plausible. Allow 1 ns per rounded gap.
      lower = (over50 + over100 + over150) * 50_000_000
      upper = ((writes - over50) * 50_000_000 + (over50 - over100) * 100_000_000
               + (over100 - over150) * 150_000_000 + over150 * 2_000_000_000)
      if not lower <= b[0] - a[0] <= upper + writes:
        return None
  elapsed = points[-1][0] - points[0][0]
  writes, vehicle, over50, over100 = (b-a for a, b in zip(points[0][2:6], points[-1][2:6], strict=True))
  result = dict(observed_ms=elapsed/1e6, writes=writes, vehicle=vehicle, over50=over50, over100=over100,
                write_hz=round(writes * 1e9 / elapsed, 3))
  if len(points[0]) == 8:
    result['over150'] = points[-1][6] - points[0][6]
  return result


def reference_binding(reference):
  """Keep the CPU run identity and input history private in the terminal summary."""
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  identity = [MODEL_SHA, CANDIDATE, {k: v for k, v in reference.items() if k != 'frame_hashes'}]
  return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def paced_binding(reference, outputs_sha256, plan_sha256, *, expected_identity=None):
  """Three fixed-width digests, also checked by the standalone terminal."""
  identity = reference_binding(reference)
  if expected_identity is not None and identity != expected_identity:
    raise ValueError('Changed FE replay reference')
  return hashlib.sha256((identity + plan_sha256 + outputs_sha256).encode('ascii')).hexdigest()


def paced_replay(baseline, run, *, plan_sha256, clock=time.monotonic_ns, sleep=time.sleep, observe=None, jetlink=False):
  """Repeat independent FE cases at fixed deadlines. Never reuse a late slot or hide a dropped frame."""
  contract, spec, evidence, outputs, frames = _verified_baseline(baseline)
  identity = reference_binding(evidence)
  if not _sha(plan_sha256):
    raise ValueError('Missing FE paced plan identity')

  def repeat(step):
    count = 0

    def submit(group, feeds, *, stimulus=None):
      nonlocal count
      index = count % len(outputs)
      label, data = outputs[index]
      if label != group:
        raise ValueError('FE frame order changed')
      count += 1
      return step(feeds, frames[index], data, stimulus=stimulus)

    # Recreate queues and RNG at each 148-frame boundary, just as the baseline did.
    for _ in range((PACED_FRAMES + len(outputs) - 1) // len(outputs)):
      if jetlink:
        _sequence(contract, spec, submit, original=False, jetlink=True)
      else:
        _sequence(contract, spec, submit, original=False)

  result, output_hash = _paced_frames(spec, run, repeat, len(outputs), clock=clock, sleep=sleep, observe=observe, jetlink=jetlink)
  if output_hash is not None:
    result['replay_sha256'] = paced_binding(evidence, output_hash, plan_sha256, expected_identity=identity)
  return result


def _slot_waiter(clock, sleep):
  """Use absolute monotonic slots on Linux. Leave injected clocks and sleepers together."""
  if (sleep is not time.sleep or getattr(clock, 'source', clock) is not time.monotonic_ns
      or platform.system() != 'Linux'):
    return None
  import ctypes
  import errno
  if ctypes.sizeof(ctypes.c_long) != 8:
    return None
  try:
    pause = ctypes.CDLL(None).clock_nanosleep
  except (AttributeError, OSError):
    return None
  # Linux LP64 struct timespec. TIMER_ABSTIME uses the same clock as monotonic_ns.
  stamp = (ctypes.c_long * 2)()
  pause.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_long), ctypes.c_void_p)
  pause.restype = ctypes.c_int

  def until(slot):
    stamp[0], stamp[1] = divmod(slot, 1_000_000_000)
    while True:
      status = pause(time.CLOCK_MONOTONIC, 1, stamp, None)
      if status == 0:
        return
      if status != errno.EINTR:
        raise OSError(status, 'FE monotonic slot wait failed')
      # An interrupt never grants a fresh interval or changes the target.

  return until


@lru_cache(maxsize=8)
def _readback_steps(inputs):
  steps = [('engine_done_offset_ns', None), ('readback_start_offset_ns', None)]
  for i in range(1, inputs + 2):  # Include the output.
    steps.extend((('readback_ready_offset_ns', None), ('readback_submit_offset_ns', i)))
  steps.append(('readback_sync_offset_ns', None))
  return tuple(steps)


def _paced_frames(spec, run, drive, history_size, *, clock, sleep, observe, jetlink, image_cast=None, independent=False):
  """Share the slot clock, engine checks and output comparison across independent history protocols."""
  import numpy as np

  def tick():
    value = clock()
    if type(value) is not int or not 0 <= value < 1 << 63:
      raise ValueError('Invalid FE replay clock')
    return value

  digest = hashlib.sha256()
  result = dict(physical_hud_verified=False, vehicle_fallback_verified=False, late=0, max_slot_ns=0, max_work_ns=0, max_gap_ns=0)
  previous = wait_offset = copy_interval = cast_peak = hash_peak = None
  prepared = {}
  prepare_cpu = []
  copy_marks = {}
  reply_stamps = []
  wait_until = _slot_waiter(clock, sleep)
  panel = []
  count = 0
  requests = resets = 0

  class Finished(Exception):
    pass

  def record_work(elapsed, early):
    # Sum work from the same frame. Independent maxima need not coincide.
    result['max_slot_ns'] = max(result['max_slot_ns'], elapsed)
    result['max_work_ns'] = max(result['max_work_ns'], early + elapsed)

  def stop_incomplete(elapsed, early):
    # A deadline miss proves at least this much work. A
    # backward clock does not. Neither is a completion or a completion gap.
    if early + elapsed >= PERIOD_NS:
      record_work(elapsed, early)
    raise Finished

  # Only the pinned GPU runner can supply the device audit count. A plain
  # CPU callable can exercise the schedule but cannot prove GPU execution.
  readbacks = _readback_counter(run)
  targeted_reset = getattr(run, 'targeted_reset', False) is True
  # CPU probes have neither hook. The direct control and Jetlink replay
  # must both check the sentinel and launch deadline before counting D2H.
  if targeted_reset != (readbacks is not None):
    raise ValueError('FE replay has incomplete GPU checks')

  link = None
  if jetlink:
    from jetlink import protocol as P
    from openpilot.tools.jetson.fe_jetlink import Replay
    link = Replay(spec) if image_cast is None else Replay(spec, image_cast=image_cast)
    # Validate byte positions, not just totals. A duplicate after a skipped
    # boundary would otherwise leave the same number of timing samples.
    plane_bytes = int(np.prod(spec.warped_shape[1:]))
    casts = short_casts = ()
    if image_cast is not None:
      casts = (0, plane_bytes)
    elif plane_bytes > _CAST_INDICES:
      # The aligned FE planes use two source bytes per paired LUT index.
      casts = (*range(0, plane_bytes, 2 * _CAST_INDICES), plane_bytes)
      short_casts = (*range(0, plane_bytes, 2 * _SHORT_CAST_INDICES), plane_bytes)
    body = P.HEADER_SIZE + P.INFER_REQ_SIZE
    boundaries = {'send_offset_ns': (0, body, body + plane_bytes, body + spec.warped_nbytes, P.HEADER_SIZE + spec.infer_req_nbytes),
                  'img_queue_offset_ns': casts, 'big_img_queue_offset_ns': casts}

  def prepare(key):
    # No slot wait has happened yet. Charge everything since the preceding
    # comparison, even when a file read straddles the next scheduled start.
    i = len(prepared)
    if i >= len(_PREPARE_TIMES) or key != _PREPARE_TIMES[i]:
      raise ValueError('Unexpected FE input preparation order')
    # As for the camera conversion probes, sample CPU first so that any
    # preemption during the sample is charged to the same wall deadline.
    prepare_cpu.append(thread_time_ns())
    stamp = tick()
    slot = start + count * PERIOD_NS
    origin = start if previous is None else previous
    last = origin if i == 0 else slot + prepared[_PREPARE_TIMES[i - 1]]
    prepared[key] = stamp - slot
    if stamp < last or stamp - origin >= PERIOD_NS:
      result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=max(0, min(stamp, slot) - origin))
      stop_incomplete(max(0, stamp - slot), result['early_setup_ns'])

  def step(feeds, wanted, data, *, stimulus=None):
    nonlocal previous, count, requests, resets, wait_offset, copy_interval, cast_peak, hash_peak
    if independent and len(prepared) != len(_PREPARE_TIMES):
      raise ValueError('Missing FE input preparation checkpoint')
    # One bounded status read per second in the worker, counted against the
    # same budget as queue preparation. The safety supervisor never waits for it.
    observed = None
    if observe is not None and count % 20 == 0:
      point = observe()
      observed = tick()
      panel.append((observed, point))
    slot = start + count * PERIOD_NS
    now = tick()
    # _sequence may prepare this input immediately after the preceding
    # comparison. Charge the part before the slot too, excluding the planned
    # wait. All work after the slot (including oversleep) is already charged.
    early = 0 if previous is None else max(0, min(now, slot) - previous)
    # A backward sample can otherwise disappear inside the next sleep.
    earliest = start if previous is None else previous
    if independent:
      earliest = slot + prepared[_PREPARE_TIMES[-1]]
    if now < earliest or (observed is not None and not earliest <= observed <= now):
      result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot)
      raise Finished
    checked = now
    if now < slot:
      # A descheduled worker may already have reached its slot since "now".
      # Never sleep the old remainder or shift any later frame.
      checked = tick()
      wait_offset = checked - slot
      if checked < now:
        result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot)
        raise Finished
      # Only the requested wait is free. Preemption before this recheck
      # can consume some or all of the slack without sleeping at all.
      # After the slot, elapsed time is already charged by the end stamp.
      early += min(checked, slot) - now
      if checked < slot:
        if wait_until is not None:
          wait_until(slot)
        else:
          sleep((slot - checked) / 1e9)
    deadline = slot + PERIOD_NS - early
    dispatched = tick()
    if dispatched < checked or not slot <= dispatched < deadline:
      result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                    dispatch_offset_ns=dispatched - slot)
      # A failed dispatch has no completion. Keep the measured lower
      # bound, including a late pre-sleep check even if the clock recedes.
      stop_incomplete(max(0, max(checked, dispatched) - slot), early)
    hash_start = launched = hashed = finished = last_io = None
    request_times = {}
    last_request = dispatched
    copy_started = cast_cpu = None
    partials = 0
    narrow_cast = False

    def checkpoint(key, processed=None):
      nonlocal last_request, partials, copy_interval, cast_peak, copy_started, cast_cpu, narrow_cast
      # A thread-time sample may resume after the slot. Read wall time
      # last, before publishing the request or advancing the image ring.
      if processed is not None and (key != 'send_copy_offset_ns' or processed in (0, boundaries['send_offset_ns'][-1])):
        cpu_stamp = thread_time_ns()
      stamp = tick()
      if finished is not None:
        # CUDA has finished. Preserve every output for the bit audit, but
        # never accept a late or reversed reply as on-time feedback.
        index = len(reply_stamps)
        if processed is not None or index >= len(_REPLY_TIMES) or key != _REPLY_TIMES[index]:
          raise ValueError('Unexpected FE Jetlink reply timing')
        reply_stamps.append(stamp)
        return
      keys = _REQUEST_TIMES
      index = len(request_times)
      # Partial copies and casts never count as a completed step.
      expected = _REQUEST_PARTIAL.get(key, key)
      partial = expected != key
      required = boundaries.get(expected, ())
      if index >= len(keys) or expected != keys[index]:
        raise ValueError('Unexpected FE Jetlink request timing')
      # If setup and dispatch have already used half the slot, check
      # NumPy conversion every 8 KiB instead of 32 KiB. Bind the exact
      # positions for this plane, even if a later block is inexpensive.
      if required and expected != 'send_offset_ns':
        if partial and not partials:
          narrow_cast = bool(short_casts) and early + stamp - slot >= deadline - stamp
        if narrow_cast:
          required = short_casts
      if partial:
        if partials >= len(required) or type(processed) is not int or processed != required[partials]:
          raise ValueError('Unexpected FE Jetlink request timing')
        # Reuse the two monotonic samples bracketing the actual block.
        # Setup before the first check is not camera conversion time.
        if key == 'send_copy_offset_ns':
          # Measure this thread separately from time spent off CPU. The
          # receive cursor is still unpublished at the final mark.
          if not processed:
            copy_started = stamp, cpu_stamp
          elif processed == required[1]:
            copy_marks['copy_image_offset_ns'] = stamp - slot
          elif processed == required[2]:
            copy_marks['copy_second_offset_ns'] = stamp - slot
          elif processed == required[-2]:
            copy_marks['copy_state_offset_ns'] = stamp - slot
          elif processed == required[-1] and stamp >= last_request:
            began, cpu = copy_started
            copy_interval = began - slot, stamp - slot, cpu_stamp - cpu
        else:
          # Pair CPU with the longest elapsed block, not the busiest
          # block or the full queue. Each camera starts at byte zero.
          elapsed = stamp - last_request
          if processed and elapsed >= 0 and (cast_peak is None or elapsed > cast_peak[0]):
            cast_peak = (elapsed, 1 if key == 'img_cast_offset_ns' else 2, processed, cpu_stamp - cast_cpu)
          cast_cpu = cpu_stamp
        partials += 1
      elif partials != len(required) or processed is not None:
        raise ValueError('Unexpected FE Jetlink request timing')
      else:
        partials = 0
      in_time = last_request <= stamp < deadline
      last_request = stamp
      if not partial or not in_time:
        request_times[key] = stamp - slot
      if not in_time:
        result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                      dispatch_offset_ns=dispatched - slot, request_thread_ns=thread_time_ns() - request_cpu)
        stop_incomplete(stamp - slot, early)
      return narrow_cast

    def execute(feeds):
      nonlocal hash_start, hashed, launched, finished
      # Jetlink validates and queues the request before reaching this point.
      # Do not pay for hashing either camera if the request itself expired.
      # Diagnostic CPU deltas never extend the monotonic slot. They
      # include this thread only, not GPU work or time waiting to run.
      hash_cpu = thread_time_ns()
      hash_start = tick() if stimulus is not None else dispatched
      if stimulus is not None and 'queue_end_offset_ns' not in request_times:
        raise ValueError('Missing FE Jetlink request timing')
      if not slot + request_times.get('queue_end_offset_ns', dispatched - slot) <= hash_start < deadline:
        result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                      dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot)
        stop_incomplete(hash_start - slot, early)

      last_hash_cpu = hash_cpu

      def check_hash_time(camera=None, nbytes=0, *, state=None):
        nonlocal hashed, hash_peak, last_hash_cpu
        cpu = thread_time_ns()
        previous_hash = hash_start if hashed is None else hashed
        hashed = tick()
        if state is not None:
          request_times[state + '_hash_offset_ns'] = hashed - slot
        elapsed = hashed - previous_hash
        if camera is not None:
          if elapsed >= 0 and (hash_peak is None or elapsed > hash_peak[0]):
            hash_peak = (elapsed, 1 if camera == 'img' else 2, position, cpu - last_hash_cpu)
          request_times[camera + '_hash_offset_ns'] = hashed - slot
          request_times['camera_hashed_bytes'] = request_times.get('camera_hashed_bytes', 0) + nbytes
        last_hash_cpu = cpu
        if not previous_hash <= hashed < deadline:
          result['hash_thread_ns'] = cpu - hash_cpu
          result.update(request_times)
          result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                        dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot, hash_offset_ns=hashed - slot)
          stop_incomplete(hashed - slot, early)
        # As for conversion, shorten blocks once half the budget is used.
        # The cumulative charge includes setup, both cameras and queueing.
        return early + hashed - slot >= deadline - hashed

      # A matching final digest alone cannot attest the two camera
      # headers and their intervening bounded deadline checks.
      plane, position, size, block = None, 0, 0, 0
      # Bind every checkpoint to the canonical digest order, including
      # equal-sized action and traffic inputs on either side of both images.
      pending = iter(sorted(feeds)) if jetlink else None
      active_state = None

      def input_progress(name=None, end=0):
        nonlocal plane, position, size, block, active_state
        if type(end) is not int or (active_state is not None and name != active_state):
          raise ValueError('Unexpected FE camera hash timing')
        if name is None:
          if position != size or plane == 'img' or end:
            raise ValueError('Unexpected FE camera hash timing')
          plane = 'big_img' if plane is None else 'img'
          if next(pending, None) != plane:
            raise ValueError('Unexpected FE camera hash timing')
          position, size = 0, feeds[plane].nbytes
        elif name not in ('img', 'big_img'):
          if active_state is None:
            if position != size or next(pending, None) != name or end != 0:
              raise ValueError('Unexpected FE camera hash timing or state input order')
            active_state = name
            return check_hash_time()
          if end != feeds[name].nbytes:
            raise ValueError('Unexpected FE camera hash timing or state input length')
          active_state = None
          return check_hash_time(state=name)
        elif name != plane or position == size or end != min(size, position + block):
          raise ValueError('Unexpected FE camera hash timing')
        nbytes, position = end - position, end
        # A late header can require a smaller next block. Matching total
        # bytes alone cannot establish that this checkpoint was honored.
        narrow = check_hash_time(name, nbytes)
        block = _hash_block_bytes(narrow)
        return narrow

      # The last check still covers the complete six-tensor digest.
      if hashed is not None:
        raise ValueError('Duplicate FE paced input check')
      received = _input_hash(feeds, hash_progress=input_progress) if jetlink else _input_hash(feeds)
      if jetlink and (plane != 'img' or position != size or active_state is not None or next(pending, None) is not None):
        raise ValueError('Incomplete FE camera hash timing')
      if received != wanted:
        raise ValueError('FE paced input history changed')
      check_hash_time()

      last_reset, submitted = None, 0

      def before_reset():
        nonlocal last_reset
        # Binding validation and pinned copies can exhaust the slot before
        # even the first asynchronous reset. Do not issue GPU work then.
        if 'reset_offset_ns' in request_times or launched is not None:
          raise ValueError('Unexpected FE reset check')
        last_reset = tick()
        request_times['reset_offset_ns'] = last_reset - slot
        if not hashed <= last_reset < deadline:
          result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                        dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot, hash_offset_ns=hashed - slot)
          result.update(request_times)
          stop_incomplete(last_reset - slot, early)

      def reset_checkpoint(name, offset=None):
        # Check before every asynchronous submission, including single-byte
        # corrections. Only preceding commands have been submitted so far.
        nonlocal last_reset, submitted, current_input
        if last_reset is None or launched is not None or 'outputs' in reset_names:
          raise ValueError('Unexpected FE reset submission')
        # TensorRT binding order can vary. A per-byte correction on one
        # input must never take the place of another input or the output.
        if offset is not None:
          if (current_input is None or name != current_input or type(offset) is not int
              or not 0 <= offset < feeds[name].nbytes):
            raise ValueError('Unexpected FE reset correction')
        elif name == 'outputs':
          if reset_names != feeds.keys():
            raise ValueError('Incomplete FE input reset checkpoints')
          reset_names.add(name)
        else:
          if name not in feeds or name in reset_names:
            raise ValueError('Unexpected FE input reset checkpoint')
          reset_names.add(name)
          current_input = name
        stamp = tick()
        if not last_reset <= stamp < deadline:
          result.update(request_times)
          result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                        dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot, hash_offset_ns=hashed - slot,
                        reset_progress_offset_ns=stamp - slot, reset_submitted=submitted)
          stop_incomplete(stamp - slot, early)
        last_reset = stamp
        submitted += 1

      def before_launch():
        nonlocal launched
        # Copies, binding checks and stream resets can exhaust the rest of
        # the slot after hashing. Never launch an inference for an expired slot.
        if launched is not None or 'reset_offset_ns' not in request_times or 'outputs' not in reset_names:
          raise ValueError('Duplicate FE launch check or missing reset check')
        launched = tick()
        if not last_reset <= launched < deadline:
          result.update(request_times)
          result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                        dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot, hash_offset_ns=hashed - slot,
                        launch_offset_ns=launched - slot)
          stop_incomplete(launched - slot, early)

      def readback_checkpoint(key, submitted=None):
        nonlocal last_io, io_index
        if (launched is None or io_index >= len(required_io) or (submitted is not None and type(submitted) is not int)
            or (key, submitted) != required_io[io_index]):
          raise ValueError('Unexpected FE readback checkpoint')
        io_index += 1
        prior = launched if last_io is None else last_io
        last_io = tick()
        request_times[key] = last_io - slot
        if submitted is not None:
          request_times['readback_submitted'] = submitted
        # Once the final sync returns there are no further GPU requests.
        # Still compare the completed bytes and charge the entire slot.
        if last_io < prior or (last_io >= deadline and key != 'readback_sync_offset_ns'):
          result.update(request_times)
          result.update(late=1, timing_failure_frame=count + 1, early_setup_ns=early, ready_offset_ns=now - slot,
                        dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot, hash_offset_ns=hashed - slot,
                        launch_offset_ns=launched - slot)
          stop_incomplete(last_io - slot, early)

      if targeted_reset:
        reset_names, current_input = set(), None
        required_io = _readback_steps(len(feeds))
        io_index = 0
        before_launch.before_reset = before_reset
        before_launch.reset_checkpoint = reset_checkpoint
        before_launch.readback_checkpoint = readback_checkpoint
        actual = run(_readonly_feeds(feeds), expected=data, before_launch=before_launch)
        if launched is None:
          raise ValueError('FE replay omitted the engine launch check')
        if io_index != len(required_io):
          raise ValueError('Incomplete FE readback checkpoints')
      else:
        actual = run(feeds)
      finished = tick()
      return actual

    if stimulus is None:
      actual = execute(feeds)
    else:
      request_cpu = thread_time_ns()
      link.request_checkpoint = checkpoint
      try:
        actual = _exchange(link, stimulus, execute)
      except Finished:
        result.update(request_times)
        raise
      finally:
        link.request_checkpoint = None
    returned = tick()
    reply_ordered = True
    if stimulus is not None:
      if len(reply_stamps) != len(_REPLY_TIMES):
        raise ValueError('Incomplete FE Jetlink reply timing')
      copying, copied, ready, received, decoded = reply_stamps
      reply_ordered = finished <= copying <= copied <= ready <= received <= decoded <= returned
      requests += 1
      resets += int(stimulus[2])
      if (type(link.completed) is not int or link.completed != requests
          or type(link.resets) is not int or link.resets != resets):
        raise ValueError(f'Incomplete FE Jetlink history at frame {count + 1}')
    if readbacks is not None:
      # A missing copy in one frame cannot be offset by two in another.
      _readback_delta(readbacks, before, count + 1)
    audited = tick()
    compare_cpu = thread_time_ns()
    expected = _frozen_output(data)
    record(result, 'outputs', actual, expected)
    compare_cpu = thread_time_ns() - compare_cpu
    compared = tick()
    # Bind the complete reference history once, inside the existing deadline.
    if count < history_size:
      digest.update(data)
    # A terminal check after the timestamp would give frame 9,001 a
    # longer budget than its predecessors. In continuous replay the final
    # digest update and counter audit must not mask each other's clock.
    before_terminal = compared
    if count + 1 == PACED_FRAMES and readbacks is not None:
      before_terminal = tick()
      result['io_readbacks'] = _readback_delta(readbacks, before, count + 1)
    end = tick()
    count += 1
    record_work(end - slot, early)
    if previous is not None:
      result['max_gap_ns'] = max(result['max_gap_ns'], end - previous)
    previous = end
    if not (reply_ordered and finished is not None and dispatched < end < deadline and (last_io is None or last_io <= finished)
            and (hashed if launched is None else launched) < finished <= returned <= audited <= compared <= before_terminal <= end):
      # A reversed final sample must not erase a deadline already reached.
      record_work(max(last_io or 0, finished, returned, audited, compared, before_terminal, *reply_stamps) - slot, early)
      if reply_stamps:
        result.update((key, stamp - slot) for key, stamp in zip(_REPLY_TIMES, reply_stamps, strict=True))
      result.update(late=1, timing_failure_frame=count, early_setup_ns=early, ready_offset_ns=now - slot,
                    dispatch_offset_ns=dispatched - slot, hash_start_offset_ns=hash_start - slot, hash_offset_ns=hashed - slot,
                    finished_offset_ns=finished - slot, returned_offset_ns=returned - slot, audited_offset_ns=audited - slot,
                    compared_offset_ns=compared - slot, compare_thread_ns=compare_cpu, end_offset_ns=end - slot)
      if count == PACED_FRAMES and readbacks is not None:
        result['terminal_offset_ns'] = before_terminal - slot
      result.update(request_times)
      if launched is not None:
        result['launch_offset_ns'] = launched - slot
    if count == PACED_FRAMES or result['late'] or result['outputs']['different_values']:
      raise Finished
    # Preparation can fail before the next step is called. Retire this frame's marks here.
    prepared.clear()
    prepare_cpu.clear()
    wait_offset = copy_interval = cast_peak = hash_peak = None
    copy_marks.clear()
    reply_stamps.clear()
    return actual['outputs']

  before = readbacks() if readbacks is not None else 0
  if type(before) is not int or before < 0:
    raise ValueError('Invalid FE readback count')
  # Include first-frame input generation in the same 50 ms budget as subsequent slots.
  start = tick()
  try:
    if independent:
      drive(step, prepare)
    else:
      drive(step)
  except Finished:
    if result['late']:
      result.update(prepared)
      # A missing checkpoint leaves no complete interval. CPU deltas
      # describe the failed frame only and never change the wall verdict.
      for i, key in enumerate(('history_read_thread_ns', 'stimulus_hash_thread_ns'), 1):
        if i < len(prepare_cpu) and prepare_cpu[i] >= prepare_cpu[i-1]:
          result[key] = prepare_cpu[i] - prepare_cpu[i-1]
      if wait_offset is not None:
        result['wait_offset_ns'] = wait_offset
      # Export only the failed frame. A later stage can cross the deadline
      # even if one camera consumed most of the available time earlier.
      result.update(copy_marks)
      if copy_interval is not None:
        result['copy_begin_offset_ns'], result['copy_end_offset_ns'], result['copy_thread_ns'] = copy_interval
      for kind, peak in (('cast', cast_peak), ('hash', hash_peak)):
        if peak is not None:
          result[kind + '_peak_ns'], result[kind + '_peak_camera'], result[kind + '_peak_bytes'] = peak[:3]
          result[kind + '_peak_thread_ns'] = peak[3]
  if link is not None:
    result.update(jetlink_frames=link.completed, jetlink_resets=link.resets)
  if 'io_readbacks' not in result:
    result['io_readbacks'] = _readback_delta(readbacks, before, count) if readbacks is not None else 0
  if count == PACED_FRAMES and panel:
    result['panel'] = panel_overlap(panel, start, previous)
  return result, digest.hexdigest() if count == PACED_FRAMES else None


def _exact_row(row, frames):
  """Reject inconsistent diagnostics, including a signed zero with zero absolute error."""
  return (isinstance(row, dict)
          and all(type(row.get(k)) is int and row[k] == v for k, v in (
            ('frames', frames), ('elements', frames * 2576), ('different_values', 0)))
          and type(row.get('max_abs_error')) in (int, float) and row['max_abs_error'] == 0
          and row.get('first_difference', -1) is None and 'first_index' not in row
          and all(k not in row or (type(row[k]) is int and row[k] == 0) for k in ('signed_zeros', 'hidden_differences')))


def paced_passed(result, *, require_jetlink=False):
  if not isinstance(result, dict) or not isinstance(result.get('outputs'), dict):
    return False
  if require_jetlink or 'jetlink_frames' in result or 'jetlink_resets' in result:
    # 60 complete 8 + 140 cycles, then 8 direct and 113 recurrent frames.
    if not all(type(result.get(k)) is int and result[k] == v for k, v in (('jetlink_frames', 8513), ('jetlink_resets', 61))):
      return False
  return _sha(result.get('replay_sha256')) and _paced_checks(result)


def _paced_checks(result):
  row = result.get('outputs')
  return (result.get('physical_hud_verified') is False and result.get('vehicle_fallback_verified') is False
          and type(result.get('io_readbacks')) is int and result['io_readbacks'] == PACED_FRAMES
          and type(result.get('late')) is int and result['late'] == 0
          and not any(k in result for k in TIMING_FAILURE_KEYS)
          and type(result.get('max_slot_ns')) is int and 0 < result['max_slot_ns'] < PERIOD_NS
          and type(result.get('max_work_ns')) is int and result['max_slot_ns'] <= result['max_work_ns'] < PERIOD_NS
          # Completion i is i*period + delay_i with 0 < delay_i <= max_slot.
          # Bound both the longest gap and the average over the complete window.
          and type(result.get('max_gap_ns')) is int and result['max_gap_ns'] < PERIOD_NS + result['max_slot_ns']
          and (PERIOD_NS - result['max_gap_ns']) * (PACED_FRAMES - 1) < result['max_slot_ns']
          and _exact_row(row, PACED_FRAMES))


def complete_link(report):
  return (isinstance(report, dict) and type(report.get('jetlink_frames')) is int and report['jetlink_frames'] == FRAMES
          and type(report.get('jetlink_resets')) is int and report['jetlink_resets'] == 1)


def cpu_only(report, machine):
  return (accepted(report) and complete_link(report) and report.get('machine') == machine
          and isinstance(report['reference'].get('run_id'), str) and re.fullmatch('[a-f0-9]{32}', report['reference']['run_id']) is not None
          and not any(key in report for key in ('io_readbacks', 'cuda_graph_captured', 'raw_vs_replay', 'repeat_vs_replay', 'replay_sha256',
                                                'input_setup_ms', 'engine_sync_ms', 'readback_check_ms')))


def valid_reference(report):
  if not isinstance(report, dict):
    return False
  ref = report.get('reference')
  return (isinstance(ref, dict) and ref.get('backend') == 'onnxruntime' and ref.get('provider') == 'CPUExecutionProvider'
          and report.get('machine') in ('x86_64', 'aarch64') and ref.get('machine') == report['machine']
          and type(ref.get('intra_op_threads')) is int and ref['intra_op_threads'] == 1
          and isinstance(ref.get('version'), str) and bool(ref['version'].strip()) and _sha(ref.get('interface_sha256'))
          and ref['interface_sha256'] == INTERFACE_SHA256
          and _sha(ref.get('inputs_sha256')) and ref['inputs_sha256'] == report.get('inputs_sha256')
          and ref.get('checked_uint8_to_fp16_images') == []
          and ref.get('graph_optimization') == 'disabled' and ref.get('original_gpu_reference') is False)


def accepted(report, require_timing=False, *, require_gpu=False):
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  if (not isinstance(report, dict) or report.get('source_sha256') != MODEL_SHA or report.get('candidate_sha256') != CANDIDATE
      or report.get('bit_exact') is not True or report.get('vehicle_approved') is not False
      or report.get('production_cache_published') is not False or report.get('synthetic') is not True):
    return False
  digest = report.get('reference_outputs_sha256')
  if not _sha(digest) or report.get('candidate_outputs_sha256') != digest:
    return False
  if not valid_reference(report):
    return False
  groups = {'static': 8, 'recurrent': FRAMES}
  if require_timing or require_gpu:
    if report.get('machine') != 'aarch64' or type(report.get('cuda_graph_captured')) is not bool:
      return False
    if type(report.get('io_readbacks')) is not int or report['io_readbacks'] != 3 * (8 + FRAMES):
      return False
    groups.update(raw_vs_replay=8 + FRAMES, repeat_vs_replay=8 + FRAMES)
  if not all(_exact_row(report.get(name), count) for name, count in groups.items()):
    return False
  if not require_timing:
    return True
  clock = report.get('candidate_call_ms')
  if (not isinstance(clock, dict) or type(clock.get('at_least_50_ms')) is not int or clock['at_least_50_ms'] != 0
      or any(type(clock.get(k)) not in (int, float) for k in ('p95', 'maximum'))
      or not 0 < clock['p95'] <= clock['maximum'] < 50):
    return False
  # Each component is contained in its own full call. Its order statistics
  # cannot exceed those of that same 148-call series. Never add percentiles.
  for name in ('candidate_call_ms', 'input_hash_ms', 'backend_call_ms', 'output_check_ms',
               'input_setup_ms', 'engine_sync_ms', 'readback_check_ms'):
    part = report.get(name)
    outer = report['backend_call_ms'] if name in ('input_setup_ms', 'engine_sync_ms', 'readback_check_ms') else clock
    if (not isinstance(part, dict) or type(part.get('samples')) is not int or part['samples'] != 8 + FRAMES
        or any(type(part.get(k)) not in (int, float) or not 0 <= part[k] <= outer[k] for k in ('p95', 'maximum'))
        or (name in ('backend_call_ms', 'engine_sync_ms') and part['p95'] <= 0)
        or part['p95'] > part['maximum']):
      return False
  if 'jetlink_frames' in report:
    # Only the 140 recurrent frames use Jetlink. The p95 of this subset
    # may exceed the p95 of the whole run, but not its maximum.
    part = report.get('jetlink_ms')
    if (not isinstance(part, dict) or type(part.get('samples')) is not int or part['samples'] != FRAMES
        or any(type(part.get(k)) not in (int, float) for k in ('p95', 'maximum'))
        or not 0 <= part['p95'] <= part['maximum'] <= clock['maximum']):
      return False
  return True


def main():
  from openpilot.tools.jetson.prepare_engine import MODEL
  with tempfile.TemporaryDirectory() as tmp:
    trial = export(Path(__file__).resolve().parents[3] / MODEL, Path(tmp) / 'models')
    report = cpu_check(trial, jetlink=True)
    print(json.dumps(report, allow_nan=False))
    return 0 if accepted(report) else 1


if __name__ == '__main__':
  raise SystemExit(main())
