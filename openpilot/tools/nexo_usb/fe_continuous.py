"""Independent FE histories. CPU-only CLI and isolated replay diagnostics. No vehicle data or transport endpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import hashlib
import io
from itertools import pairwise
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from time import thread_time_ns
from typing import NamedTuple

from openpilot.tools.jetson import fe_gelu as fe
from openpilot.tools.jetson.model_accuracy import CPUReference, SLICES
from openpilot.tools.jetson.prepare_engine import MODEL, digest
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA


def queued_inputs(queue, image, state, *, original):
  """Retain the allocating step() as an independent check of the optimized replay."""
  import numpy as np
  feeds = queue.step(image, state)
  if original:
    for name in ('img', 'big_img'):
      feeds[name] = feeds[name].astype(np.uint8)
  return feeds


_PHASES = ('between', 'stimulus', 'queue', 'reference_hash', 'submit', 'request',
           'candidate_hash', 'candidate', 'reply', 'reference_wait', 'output_check')


def _timing_summary(samples, linked, on_slow):
  """Report correlated slow frames after replay. Never add independent percentiles."""
  import numpy as np
  phases = dict(zip(_PHASES, samples.T, strict=True))
  total = samples.sum(axis=1)
  late = np.flatnonzero(total >= fe.PERIOD_NS)
  result = dict(pairs_at_least_50_ms=len(late), elapsed_s=int(total.sum()) / 1e9)
  if on_slow is None:
    result['slow_pairs_ns'] = []
  for index in late:
    row = dict(frame=int(index) + 1, pair=int(total[index]))
    row.update(zip(_PHASES, samples[index].tolist(), strict=True))
    if on_slow is None:
      result['slow_pairs_ns'].append(row)
    else:
      on_slow(row)
  if linked:
    phases['jetlink'] = phases['request'] + phases['reply']
  phases['pair'] = total
  for name, values in phases.items():
    result[name + '_ms'] = dict(samples=len(values), maximum=int(values.max()) / 1e6, p95=float(np.percentile(values, 95)) / 1e6)
  return result


def _contract(spec, frames):
  if (spec.sha256 != MODEL_SHA or spec.frame_skip != 4 or spec.packed_nelem != 524 or spec.feat_dim != 512
      or spec.output_slices['hidden_state'] != slice(*SLICES['hidden_state'])
      or type(frames) is not int or not 1 <= frames <= fe.PACED_FRAMES):
    raise ValueError('Unexpected FE replay contract')


def _stimuli(spec, frames):
  stimuli = iter(fe.recurrent_stimuli(spec, frames))
  for i in range(1, frames + 1):
    try:
      image, controls = next(stimuli)
    except StopIteration as exc:
      raise ValueError(f'Missing FE stimulus at frame {i}') from exc
    image.flags.writeable = False
    if i == frames:
      # Check the terminal count inside the last input budget. The paced
      # driver stops at the last reply; checking afterwards hides late work.
      exhausted = object()
      if next(stimuli, exhausted) is not exhausted:
        raise ValueError('Extra FE stimulus')
    yield image, controls
    del image


_ROW_BYTES = 64 + 2576 * 2


class _FileRows:
  """One anonymous CPU history. Only immutable per-row fingerprints stay on the worker heap."""

  def __init__(self, history):
    self.history = history
    self.checks = b''

  def _read(self, index, frames):
    # Avoid buffered read-ahead returning stale bytes. Include the EOF
    # check in the final slot as well as the full preflight scan.
    row = os.pread(self.history.stream.fileno(), _ROW_BYTES + int(index == frames - 1), _ROW_BYTES * index)
    if len(row) != _ROW_BYTES:
      raise ValueError('Unexpected FE continuous history length')
    return row

  def bind(self, digest, frames):
    self.history.stream.flush()
    self.history.check_budget()
    checks = io.BytesIO()
    for index in range(frames):
      if index % 32 == 0:
        self.history.check_room()
      row = self._read(index, frames)
      # The file and its digests must still leave room for all 9,001 slots.
      # Do not read another row after a slow read or checksum.
      self.history.check_budget()
      digest.update(row)
      self.history.check_budget()
      checks.write(hashlib.sha256(row).digest())
      self.history.check_budget()
    # Publish only after all rows (including the final EOF check) have been checked.
    data = checks.getvalue()
    self.history.check_room()
    self.checks = data
    return digest.digest()

  def __getitem__(self, index):
    frames = len(self.checks) // 32
    if type(index) is not int or not 0 <= index < frames:
      raise IndexError(index)
    row = self._read(index, frames)
    if hashlib.sha256(row).digest() != self.checks[index * 32:(index + 1) * 32]:
      raise ValueError('Changed FE continuous history row')
    return row


class _Reference(NamedTuple):
  # Process-local only. No loader, external reference or serialized ORT session.
  rows: tuple[bytes, ...] | _FileRows
  binding: bytes


def _binding_digest(spec, frames, owner):
  import numpy as np
  from openpilot.tools.jetson.fe_ort import VERSION
  identity = [owner, platform.machine(), np.__version__, VERSION, MODEL_SHA, fe.CANDIDATE, frames]
  return hashlib.sha256(fe._interface_hash(identity, spec.to_dict()).encode('ascii'))


def _binding(spec, frames, rows):
  h = _binding_digest(spec, frames, os.getpid())
  if type(rows) is _FileRows and not rows.checks:
    return rows.bind(h, frames)
  if type(rows) is not tuple or len(rows) != frames:
    raise ValueError('Incomplete FE reference')
  for row in rows:
    if type(row) is not bytes or len(row) != _ROW_BYTES:
      raise ValueError('Invalid FE reference row')
    h.update(row)
  return h.digest()


def _stimulus_hash(image, packed):
  # Include all camera bytes and the original FP32 words, even those the
  # frame-skip queues discard or round to the same FP16 value.
  h = hashlib.sha256(image)
  h.update(packed)
  return h.digest()


def _feedback(spec):
  # Only this driver writes controls and feedback. Neither the reference
  # queue nor a view held across the slot wait may change a hashed word.
  import numpy as np
  state = np.zeros(spec.packed_nelem, np.float32)
  return state, np.asarray(memoryview(state).toreadonly())


def _records(spec, frames, run, *, check_budget=None):
  """Advance only the original UINT8 queues. Store two digests and one complete FP16 output per frame."""
  import numpy as np
  from openpilot.tools.jetson.onnx_contract import validate_outputs
  _contract(spec, frames)
  # Only this synchronous consumer borrows until the next step. The short
  # reference and parallel comparison retain their materialized camera feeds.
  source, inputs = fe.recurrent_buffers(spec, original=True, borrow_images=True)
  state, packed = _feedback(spec)
  workspace = fe._reference_workspace()
  for image, controls in _stimuli(spec, frames):
    state[:12] = controls
    # The original image digest also checks each normalization block.
    # Don't start another full-image operation after the budget was lost.
    if check_budget is not None:
      check_budget()
    raw = _stimulus_hash(image, packed)
    if check_budget is not None:
      check_budget()
    source.step_into(image, packed, inputs)
    del image
    if check_budget is not None:
      check_budget()
    normalized = bytes.fromhex(fe._input_hash(inputs, original=True, check_budget=check_budget, workspace=workspace))
    expected = run(fe._readonly_feeds(inputs))
    validate_outputs(expected, {'outputs': (1, 2576)}, {'outputs': np.float16})
    # Freeze the exact words used for feedback before yielding a reusable backend buffer.
    row = b''.join((raw, normalized, np.ascontiguousarray(expected['outputs'])))
    del expected
    state[12:] = np.frombuffer(row, np.float16, offset=64)[spec.output_slices['hidden_state']]
    yield row
    del row


def _capture(spec, frames, run):
  rows = tuple(_records(spec, frames, run))
  return _Reference(rows, _binding(spec, frames, rows))


class ContinuousHistory:
  """Single-use CPU child -> supervised GPU worker. No pathname, published cache or external loader."""

  def __init__(self, directory, deadline_ns):
    from openpilot.tools.jetson.fe_study import WATCHDOG_S
    # The limit is fixed for this history. Avoid an import per camera block.
    self._watchdog_ns = WATCHDOG_S * 10**9
    self.deadline_ns = deadline_ns
    self.owner = os.getpid()
    self.last_check_ns = 0
    self.receipt = None
    self.check_budget()
    # Keep the 44.8 MiB of outputs and hashes off the TensorRT builder heap.
    self.stream = tempfile.TemporaryFile(dir=directory)

  def close(self):
    self.stream.close()

  def check_budget(self):
    self._check_stamp(time.monotonic_ns())

  def _check_stamp(self, now):
    # Model and guard samples must form one monotone sequence.
    if (type(now) is not int or now < self.last_check_ns or type(self.deadline_ns) is not int
        or not fe.PACED_FRAMES * fe.PERIOD_NS < self.deadline_ns - now <= self._watchdog_ns):
      raise fe.ContinuousBudgetError('Insufficient FE time for a continuous replay')
    self.last_check_ns = now

  def check_room(self):
    fe.require_reserve()
    self.check_budget()

  def write(self, source, baseline):
    from openpilot.tools.jetson.fe_ort import VERSION
    _, spec, identity, _ = baseline
    if os.getppid() != self.owner or identity.get('version') != VERSION or digest(source) != MODEL_SHA:
      raise ValueError('Unexpected continuous CPU source')
    self.rows_written = 0
    self.cpu_cost = dict(calls=0, total_ns=0)
    self.check_room()
    with closing(CPUReference(source, threads=1, bounded_memory=True)) as cpu:
      run = fe.checked_cpu_runner(cpu, set(), VERSION, check_budget=self.check_room, call_cost=self.cpu_cost,
                                  check_stamp=self._check_stamp)
      receipt = self._transfer(spec, identity, os.getpid(), _records(spec, fe.PACED_FRAMES, run, check_budget=self.check_budget))
    self.check_room()
    self.stream.flush()
    self.check_room()
    if digest(source) != MODEL_SHA:
      raise ValueError('Continuous CPU model changed')
    self.check_room()
    return receipt

  def _transfer(self, spec, identity, child, records=None):
    # The same verified spec, library versions and run_id must survive the fork.
    # Hash exactly the bytes generated in the child and re-read them in the parent.
    reference = _binding_digest(spec, fe.PACED_FRAMES, self.owner)
    outputs = hashlib.sha256()
    if records is None:
      self.stream.seek(0)
    width = _ROW_BYTES
    for i in range(fe.PACED_FRAMES):
      self.check_budget()
      if i % 32 == 0:
        # A slow memory probe can exhaust the preparation budget. Stop
        # before drawing the next CPU input or reading the parent's row.
        self.check_room()
      row = self.stream.read(width) if records is None else next(records, None)
      if type(row) is not bytes or len(row) != width:
        raise ValueError('Incomplete FE continuous history')
      if i == fe.PACED_FRAMES - 1:
        self.check_budget()
        fe.require_reserve()
      self.check_budget()
      if records is not None:
        if self.stream.write(row) != width:
          raise OSError('Short continuous reference write')
        self.rows_written = i + 1
        self.check_budget()
      reference.update(row)
      self.check_budget()
      outputs.update(memoryview(row)[64:])
      del row
    # The last output has no next iteration to check its timestamp.
    # Stop before probing EOF or building a receipt after an expired read.
    self.check_budget()
    extra = self.stream.read(1) if records is None else next(records, None)
    self.check_budget()
    if extra != (b'' if records is None else None):
      raise ValueError('Extra FE continuous history')
    receipt = dict(worker_pid=self.owner, cpu_pid=child, source_sha256=fe.reference_binding(identity),
                   reference_sha256=reference.hexdigest(), output_sha256=outputs.hexdigest())
    self.check_room()
    return receipt

  def accept(self, child, baseline, receipt):
    from openpilot.tools.jetson.fe_ort import VERSION
    _, spec, identity, _ = baseline
    if (self.owner != os.getpid() or self.receipt is not None or type(child) is not int or child <= 0 or child == self.owner
        or identity.get('version') != VERSION or not isinstance(receipt, dict)
        or type(receipt.get('cpu_pid')) is not int or type(receipt.get('worker_pid')) is not int
        or receipt != self._transfer(spec, identity, child)):
      raise ValueError('Foreign or damaged FE continuous history')
    self.receipt = receipt.copy()

  def replay(self, baseline, run, row):
    # Load only after the 148-frame numerical, readback and timing checks.
    _, spec, identity, _ = baseline
    if (self.owner != os.getpid() or self.receipt is None or row['fe_deadline_ns'] != self.deadline_ns
        or self.receipt['source_sha256'] != fe.reference_binding(identity)):
      raise ValueError('Unexpected continuous GPU worker')
    self.check_budget()
    fe.require_reserve()
    # Re-bind all rows before Jetlink starts. Each immutable read is also
    # checked inside its own 50 ms budget, before the corresponding request.
    saved = _Reference(_FileRows(self), bytes.fromhex(self.receipt['reference_sha256']))
    with closing(self):
      result = paced_continuous(spec, saved, run, plan_sha256=row['plan_sha256'], deadline_ns=self.deadline_ns, observe=fe.panel_sample)
    row['paced_remaining_ns'] = result['paced_remaining_ns']
    return result


def continuous_passed(record, receipt, plan):
  if not isinstance(record, dict) or not isinstance(receipt, dict) or not fe._sha(plan):
    return False
  reference, output = receipt.get('reference_sha256'), receipt.get('output_sha256')
  return (fe._sha(reference) and fe._sha(output)
          and record.get('continuous_checks_passed') is True and 'replay_sha256' not in record
          and record.get('driving_approved') is False and record.get('gpu_verified') is False
          and record.get('synthetic') is True and record.get('native_cast') is False
          and record.get('continuous_reference_sha256') == reference and record.get('continuous_output_sha256') == output
          and record.get('continuous_sha256') == _continuous_digest(reference, plan, output)
          and type(record.get('jetlink_frames')) is int and record['jetlink_frames'] == fe.PACED_FRAMES
          and type(record.get('jetlink_resets')) is int and record['jetlink_resets'] == 1 and fe._paced_checks(record))


def _continuous_digest(reference, plan, output):
  return hashlib.sha256(b'FE-continuous-v1' + bytes.fromhex(reference + plan + output)).hexdigest()


def _trial_cast(enabled):
  if enabled is False:
    return None
  if enabled is not True:
    raise ValueError('Invalid FE image cast option')
  from openpilot.tools.nexo_usb.fe_input_cast import native_u8_to_f16
  return native_u8_to_f16()


def paced_continuous(spec, reference, run, *, plan_sha256, deadline_ns, sleep=time.sleep, observe=None, native_cast=False):
  """Diagnostic only. The caller owns the supervised runner, plan and absolute watchdog deadline.

  Reuse the pinned runner's sentinel uploads and six input readbacks. No device
  launcher or approval here. This history cannot replace the 61-reset control.
  """
  from openpilot.tools.jetson import engine_experiments, fe_study
  frames = fe.PACED_FRAMES
  _contract(spec, frames)
  if (not fe._sha(plan_sha256) or getattr(run, 'targeted_reset', None) is not True
      or not callable(getattr(run, 'io_readbacks', None))):
    raise ValueError('Missing FE plan or continuous runner checks')
  budget = dict(fe_deadline_ns=deadline_ns)
  clock = engine_experiments._fe_paced_clock(budget)
  if budget['paced_remaining_ns'] > fe_study.WATCHDOG_S * 10**9:
    raise ValueError('Invalid FE watchdog deadline')
  if type(reference) is not _Reference or _binding(spec, frames, reference.rows) != reference.binding:
    raise ValueError('Changed or foreign FE reference')
  stimuli = _stimuli(spec, frames)

  def uninterrupted(step, prepare):
    # _capture owns the original queue and saved output history. Never
    # inject those predictions into this candidate's packed feedback.
    state, packed = _feedback(spec)
    for index in range(frames):
      image, controls = next(stimuli)
      state[:12] = controls
      prepare('stimulus_offset_ns')
      saved = reference.rows[index]
      prepare('history_read_offset_ns')
      fingerprint = _stimulus_hash(image, packed)
      prepare('stimulus_hash_offset_ns')
      if fingerprint != saved[:32]:
        raise ValueError(f'FE stimulus changed at frame {index + 1}')
      output = step(None, saved[32:64].hex(), saved[64:], stimulus=(image, packed, index == 0))
      del image
      state[12:] = output[0, spec.output_slices['hidden_state']]

  result, output_hash = fe._paced_frames(spec, run, uninterrupted, frames, clock=clock, sleep=sleep, observe=observe,
                                         jetlink=True, image_cast=_trial_cast(native_cast), independent=True)
  result.update(gpu_verified=False, driving_approved=False, synthetic=True, native_cast=native_cast, paced_remaining_ns=budget['paced_remaining_ns'])
  if output_hash is not None:
    result.update(continuous_reference_sha256=reference.binding.hex(), continuous_output_sha256=output_hash,
                  continuous_sha256=_continuous_digest(reference.binding.hex(), plan_sha256, output_hash))
  result['continuous_checks_passed'] = (output_hash is not None and result['jetlink_frames'] == frames
                                        and result['jetlink_resets'] == 1 and fe._paced_checks(result))
  return result


def compare(spec, queue_type, reference, candidate, frames, progress=None, *, link=None, clock=time.monotonic_ns, on_slow=None):
  """Keep one pair in flight and no previous image/output list. Never reset on mismatch."""
  import numpy as np
  _contract(spec, frames)
  staged = isinstance(reference, _Reference)
  if staged and (link is None or _binding(spec, frames, reference.rows) != reference.binding):
    raise ValueError('Changed or foreign FE reference')
  if link is None:
    queues = (queue_type(spec), queue_type(spec))
  else:
    if link.completed or link.resets:
      raise ValueError('Expected a fresh FE Jetlink session')
    if not staged:
      source, original = fe.recurrent_buffers(spec, original=True)
  # Keep disjoint rows in one zeroed buffer. Compare the complete second
  # row to its prefix without allocating a per-word mask twice per frame.
  state_bytes = bytearray(2 * spec.packed_nelem * np.dtype(np.float32).itemsize)
  states = np.frombuffer(state_bytes, np.float32).reshape(2, spec.packed_nelem)
  before, after = hashlib.sha256(), hashlib.sha256()
  result = dict(synthetic=True, gpu_verified=False, physical_hud_verified=False, driving_approved=False)
  # At most 9001 x 11 signed nanosecond deltas. No retained tensors, no
  # per-frame logging on the measured path, even if every pair is late.
  samples = np.empty((frames, len(_PHASES)), np.int64)
  # Jetlink reports its own queue interval in the response. It overlaps
  # request time and must not be added to the measured pair duration.
  queue_us = np.empty(frames, np.uint32) if link is not None else None
  history = hashlib.sha256()
  slow_hash_thread_ns = {}
  verified = 0
  previous = clock()
  with (nullcontext() if staged else ThreadPoolExecutor(max_workers=1)) as worker:
    stimuli = _stimuli(spec, frames)
    for i in range(1, frames + 1):
      drawing = clock()
      image, controls = next(stimuli)
      states[:, :12] = controls
      drawn = clock()
      if staged:
        saved = reference.rows[i - 1]
        queued = clock()
        if _stimulus_hash(image, states[0]) != saved[:32]:
          raise ValueError(f'FE stimulus changed at frame {i}')
        expected_inputs = saved[32:64].hex()
        hashed = clock()
      elif link is None:
        original = queued_inputs(queues[0], image, states[0], original=True)
        trial = queued_inputs(queues[1], image, states[1], original=False)
        queued = hashed = clock()
      else:
        # This queue sees only reference predictions. Never use the session's
        # assembled tensors as their own oracle, even after frame 148.
        source.step_into(image, states[0], original)
        queued = clock()
        expected_inputs = fe._input_hash(original, original=True)
        hashed = clock()
      if not staged:
        pending = worker.submit(reference, fe._readonly_feeds(original) if link is not None else original)
      sent = clock()
      if link is None:
        entered = launched = sent
        observed = candidate(trial)
        finished = clock()
      else:
        entered = launched = finished = hash_cpu = None

        def execute(prepared, *, frame=i, wanted=expected_inputs):
          nonlocal entered, launched, finished, verified, hash_cpu
          entered = clock()
          hash_started = thread_time_ns()
          # A changed FP32 control or feedback word may round to the same
          # FP16 queue value. The reference state never crosses the wire.
          if not state_bytes.startswith(states[1]):
            raise ValueError(f'FE packed state changed at frame {frame}')
          if verified != frame - 1 or fe._input_hash(prepared) != wanted:
            raise ValueError(f'FE Jetlink input history changed at frame {frame}')
          history.update(wanted.encode('ascii'))
          verified += 1
          hash_cpu = thread_time_ns() - hash_started
          launched = clock()
          outputs = candidate(fe._readonly_feeds(prepared))
          finished = clock()
          return outputs

        observed = link.exchange(image, states[1], i == 1, execute)
        queue_us[i - 1] = link.client.last_timings[1]
        if not state_bytes.startswith(states[1]):
          raise ValueError(f'FE packed state changed after reply at frame {i}')
        if (verified != i or type(link.completed) is not int or link.completed != i
            or type(link.resets) is not int or link.resets != 1):
          raise ValueError(f'Incomplete FE Jetlink history at frame {i}')
      del image
      returned = clock()
      if staged:
        expected = {'outputs': np.frombuffer(saved, dtype=np.float16, offset=64).reshape(1, 2576)}
      else:
        expected = pending.result()
      checking = clock()
      fe.record(result, 'recurrent', observed, expected)
      for state, output, evidence in zip(states, (expected, observed), (before, after), strict=True):
        values = output['outputs']
        state[12:] = values[0, spec.output_slices['hidden_state']]
        evidence.update(values.tobytes())
      end = clock()
      ticks = (previous, drawing, drawn, queued, hashed, sent, entered, launched, finished, returned, checking, end)
      if (any(type(t) is not int or not 0 <= t < 1 << 63 for t in ticks)
          or launched >= finished or any(a > b for a, b in pairwise(ticks))):
        raise ValueError('FE continuous replay clock reversed or stalled')
      samples[i - 1] = [b - a for a, b in pairwise(ticks)]
      if link is not None and end - previous >= fe.PERIOD_NS:
        # This thread's CPU time overlaps candidate_hash. Do not add it
        # to elapsed time or subtract it when deciding the 50 ms limit.
        slow_hash_thread_ns[i] = hash_cpu
      previous = end
      if progress and (i % 500 == 0 or i == frames):
        progress(i, result['recurrent']['different_values'])
      if link is not None and result['recurrent']['different_values']:
        # The reference history can no longer attest the next candidate input.
        break
  row = result.get('recurrent', {})
  if link is not None:
    result.update(jetlink_frames=link.completed, jetlink_resets=link.resets, verified_inputs=verified, inputs_sha256=history.hexdigest())
    result['server_queue_ms'] = dict(samples=i, maximum=int(queue_us[:i].max()) / 1000, p95=float(np.percentile(queue_us[:i], 95)) / 1000)
    result['slow_frame_candidate_hash_thread_ns'] = slow_hash_thread_ns
    result['slow_frame_queue_us'] = {int(j) + 1: int(queue_us[j]) for j in np.flatnonzero(samples[:i].sum(axis=1) >= fe.PERIOD_NS)}
  # Unpaced, paired CPU work. Include the next stimulus, both histories and
  # reference waits in the total. These diagnostics cannot approve GPU timing.
  result.update(_timing_summary(samples[:i], link is not None, on_slow))
  result.update(reference_precomputed=staged, reference_outputs_sha256=before.hexdigest(),
                candidate_outputs_sha256=after.hexdigest(),
                bit_exact=fe._exact_row(row, frames) and before.digest() == after.digest())
  result['within_pair_budget'] = i == frames and result['pairs_at_least_50_ms'] == 0
  return result


def run_cpu(source, candidate, spec, frames, *, separate=False, progress=None, on_slow=None, native_cast=False, weight_trial=False):
  """Build the reference locally. Never accept a cache, another machine's outputs or a GPU verdict."""
  from openpilot.tools.jetson.fe_jetlink import Replay
  from openpilot.tools.jetson.fe_ort import VERSION

  def check_models():
    if digest(source) != MODEL_SHA or digest(candidate) != fe.CANDIDATE:
      raise ValueError('FE replay model changed')

  if weight_trial and (not separate or platform.machine() != 'x86_64'):
    raise ValueError('FE CPU weight trial requires a serial workstation replay')

  def play(reference, model=candidate, **options):
    with closing(CPUReference(model, threads=1, bounded_memory=True, **options)) as test:
      link = Replay(spec) if cast is None else Replay(spec, image_cast=cast)
      return compare(spec, None, reference, fe.checked_cpu_runner(test, {'img', 'big_img'}, VERSION), frames,
                     progress, link=link, on_slow=on_slow)

  _contract(spec, frames)
  check_models()
  start = time.monotonic_ns()
  cast = _trial_cast(native_cast)
  with closing(CPUReference(source, threads=1, bounded_memory=True)) as ref:
    # Do not hold the runner (and its session) across the serial handoff.
    if separate:
      saved = _capture(spec, frames, fe.checked_cpu_runner(ref, set(), VERSION))
    else:
      report = play(fe.checked_cpu_runner(ref, set(), VERSION))
  if separate:
    prepared = time.monotonic_ns()
    check_models()
    if weight_trial:
      from openpilot.tools.nexo_usb.fe_cpu_weights import weight_trial as expanded
      with expanded(candidate) as (model, metadata):
        ready = time.monotonic_ns()
        report = play(saved, model, disable_prepacking=True)
        report.update(cpu_weight_trial=True, cpu_prepacking=False, plan_prepare_s=(ready - prepared) / 1e9, **metadata)
    else:
      report = play(saved)
    report.update(reference_prepare_s=(prepared - start) / 1e9, reference_payload_bytes=sum(map(len, saved.rows)))
  report['cpu_total_s'] = (time.monotonic_ns() - start) / 1e9
  check_models()
  report.update(native_cast=native_cast, machine=platform.machine(), ort_version=VERSION, source_sha256=MODEL_SHA)
  report['base_candidate_sha256' if weight_trial else 'candidate_sha256'] = fe.CANDIDATE
  return report


def main():
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--separate', action='store_true', help='Close the original CPU session before loading the candidate')
  parser.add_argument('--native-cast', action='store_true', help='Test the pinned Jetlink C camera conversion on Linux')
  parser.add_argument('--cpu-weight-trial', action='store_true', help='Use a temporary ORT plan for the separate workstation candidate')
  args = parser.parse_args()
  if args.cpu_weight_trial and not args.separate:
    parser.error('--cpu-weight-trial requires --separate')
  if platform.machine() != 'x86_64':
    raise RuntimeError('Workstation CPU test only')
  from importlib.util import find_spec
  from openpilot.tools.jetson.fe_study import verify_vendor_files
  vendor = find_spec('jetlink')
  if vendor is None or not vendor.origin:
    raise RuntimeError('Pinned Jetlink package required')
  verify_vendor_files(Path(vendor.origin).parent)
  from jetlink.spec import spec_from_onnx
  source = Path(__file__).resolve().parents[3] / MODEL
  with tempfile.TemporaryDirectory() as tmp:
    trial = fe.export(source, Path(tmp) / 'models')
    spec = spec_from_onnx(str(source), frame_skip=4)
    def progress(n, differences):
      print(json.dumps(dict(completed=n, differences=differences)), flush=True)

    def slow_pair(row):
      print(json.dumps(dict(slow_pair_ns=row)))

    report = run_cpu(source, Path(trial['onnx']), spec, fe.PACED_FRAMES, separate=args.separate, progress=progress, on_slow=slow_pair,
                     native_cast=args.native_cast, weight_trial=args.cpu_weight_trial)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report['bit_exact'] and report['within_pair_budget'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
