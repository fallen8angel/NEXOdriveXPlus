"""Workstation FE CPU parity with uninterrupted histories. No vehicle data, network, USB or GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from itertools import pairwise
import json
from pathlib import Path
import platform
import tempfile
import time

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


def compare(spec, queue_type, reference, candidate, frames, progress=None, *, link=None, clock=time.monotonic_ns, on_slow=None):
  """Keep one pair in flight and no previous image/output list. Never reset on mismatch."""
  import numpy as np
  if (spec.sha256 != MODEL_SHA or spec.frame_skip != 4 or spec.packed_nelem != 524 or spec.feat_dim != 512
      or spec.output_slices['hidden_state'] != slice(*SLICES['hidden_state'])
      or type(frames) is not int or not 1 <= frames <= fe.PACED_FRAMES):
    raise ValueError('Unexpected FE replay contract')
  if link is None:
    queues = (queue_type(spec), queue_type(spec))
  else:
    if link.completed or link.resets:
      raise ValueError('Expected a fresh FE Jetlink session')
    source, original = fe.recurrent_buffers(spec, original=True)
  states = np.zeros((2, spec.packed_nelem), np.float32)
  before, after = hashlib.sha256(), hashlib.sha256()
  result = dict(synthetic=True, gpu_verified=False, physical_hud_verified=False, driving_approved=False)
  # At most 9001 x 11 signed nanosecond deltas. No retained tensors, no
  # per-frame logging on the measured path, even if every pair is late.
  samples = np.empty((frames, len(_PHASES)), np.int64)
  history = hashlib.sha256()
  verified = 0
  previous = clock()
  with ThreadPoolExecutor(max_workers=1) as worker:
    stimuli = iter(fe.recurrent_stimuli(spec, frames))
    for i in range(1, frames + 1):
      drawing = clock()
      try:
        image, controls = next(stimuli)
      except StopIteration as exc:
        raise ValueError(f'Missing FE stimulus at frame {i}') from exc
      image.flags.writeable = False
      states[:, :12] = controls
      drawn = clock()
      if link is None:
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
      pending = worker.submit(reference, original)
      sent = clock()
      if link is None:
        entered = launched = sent
        observed = candidate(trial)
        finished = clock()
      else:
        entered = launched = finished = None

        def execute(prepared, *, frame=i, wanted=expected_inputs):
          nonlocal entered, launched, finished, verified
          entered = clock()
          # A changed FP32 control or feedback word may round to the same
          # FP16 queue value. The reference state never crosses the wire.
          if not np.array_equal(states[0].view(np.uint32), states[1].view(np.uint32)):
            raise ValueError(f'FE packed state changed at frame {frame}')
          if verified != frame - 1 or fe._input_hash(prepared) != wanted:
            raise ValueError(f'FE Jetlink input history changed at frame {frame}')
          history.update(wanted.encode('ascii'))
          verified += 1
          launched = clock()
          outputs = candidate(prepared)
          finished = clock()
          return outputs

        observed = link.exchange(image, states[1], i == 1, execute)
        if not np.array_equal(states[0].view(np.uint32), states[1].view(np.uint32)):
          raise ValueError(f'FE packed state changed after reply at frame {i}')
        if (verified != i or type(link.completed) is not int or link.completed != i
            or type(link.resets) is not int or link.resets != 1):
          raise ValueError(f'Incomplete FE Jetlink history at frame {i}')
      del image
      returned = clock()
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
      previous = end
      if progress and (i % 500 == 0 or i == frames):
        progress(i, result['recurrent']['different_values'])
      if link is not None and result['recurrent']['different_values']:
        # The reference history can no longer attest the next candidate input.
        break
    else:
      exhausted = object()
      if next(stimuli, exhausted) is not exhausted:
        raise ValueError('Extra FE stimulus')
  row = result.get('recurrent', {})
  if link is not None:
    result.update(jetlink_frames=link.completed, jetlink_resets=link.resets, verified_inputs=verified, inputs_sha256=history.hexdigest())
  # Unpaced, paired CPU work. Include the next stimulus, both histories and
  # reference waits in the total. These diagnostics cannot approve GPU timing.
  result.update(_timing_summary(samples[:i], link is not None, on_slow))
  result.update(reference_outputs_sha256=before.hexdigest(),
                candidate_outputs_sha256=after.hexdigest(),
                bit_exact=fe._exact_row(row, frames) and before.digest() == after.digest())
  return result


def main():
  if platform.machine() != 'x86_64':
    raise RuntimeError('Workstation CPU test only')
  from importlib.util import find_spec
  from openpilot.tools.jetson.fe_study import verify_vendor_files
  vendor = find_spec('jetlink')
  if vendor is None or not vendor.origin:
    raise RuntimeError('Pinned Jetlink package required')
  verify_vendor_files(Path(vendor.origin).parent)
  from openpilot.tools.jetson.fe_jetlink import Replay
  from jetlink.queues import PolicyQueues
  from jetlink.spec import spec_from_onnx
  from openpilot.tools.jetson.fe_ort import VERSION
  source = Path(__file__).resolve().parents[3] / MODEL
  with tempfile.TemporaryDirectory() as tmp:
    trial = fe.export(source, Path(tmp) / 'models')
    spec = spec_from_onnx(str(source), frame_skip=4)
    def progress(n, differences):
      print(json.dumps(dict(completed=n, differences=differences)), flush=True)

    def slow_pair(row):
      print(json.dumps(dict(slow_pair_ns=row)))

    with (closing(CPUReference(source, threads=1, bounded_memory=True)) as ref,
          closing(CPUReference(trial['onnx'], threads=1, bounded_memory=True)) as test):
      for backend in (ref, test):
        if backend.session.get_providers() != ['CPUExecutionProvider'] or backend.evidence['version'] != VERSION:
          raise ValueError('Unexpected ONNX Runtime CPU backend')
      report = compare(spec, PolicyQueues, ref.run, test.run, fe.PACED_FRAMES, progress, link=Replay(spec), on_slow=slow_pair)
    if digest(source) != MODEL_SHA or digest(Path(trial['onnx'])) != fe.CANDIDATE:
      raise ValueError('FE replay model changed')
    report.update(machine=platform.machine(), ort_version=VERSION, source_sha256=MODEL_SHA, candidate_sha256=fe.CANDIDATE)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report['bit_exact'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
