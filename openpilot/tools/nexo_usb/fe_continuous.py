"""Workstation FE CPU parity with uninterrupted histories. No vehicle data, network, USB or GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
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


def compare(spec, queue_type, reference, candidate, frames, progress=None):
  """Keep one pair in flight and no previous image/output list. Never reset on mismatch."""
  import numpy as np
  if (spec.sha256 != MODEL_SHA or spec.frame_skip != 4 or spec.packed_nelem != 524 or spec.feat_dim != 512
      or spec.output_slices['hidden_state'] != slice(*SLICES['hidden_state'])
      or type(frames) is not int or not 1 <= frames <= fe.PACED_FRAMES):
    raise ValueError('Unexpected FE replay contract')
  queues = (queue_type(spec), queue_type(spec))
  states = np.zeros((2, spec.packed_nelem), np.float32)
  before, after = hashlib.sha256(), hashlib.sha256()
  result = dict(synthetic=True, gpu_verified=False, physical_hud_verified=False, driving_approved=False)
  started = time.monotonic()
  with ThreadPoolExecutor(max_workers=1) as worker:
    for i, (image, controls) in enumerate(fe.recurrent_stimuli(spec, frames), 1):
      image.flags.writeable = False
      states[:, :12] = controls
      original = queued_inputs(queues[0], image, states[0], original=True)
      trial = queued_inputs(queues[1], image, states[1], original=False)
      pending = worker.submit(reference, original)
      observed = candidate(trial)
      expected = pending.result()
      fe.record(result, 'recurrent', observed, expected)
      for state, output, evidence in zip(states, (expected, observed), (before, after), strict=True):
        values = output['outputs']
        state[12:] = values[0, spec.output_slices['hidden_state']]
        evidence.update(values.tobytes())
      if progress and (i % 500 == 0 or i == frames):
        progress(i, result['recurrent']['different_values'])
  row = result.get('recurrent', {})
  result.update(elapsed_s=time.monotonic() - started, reference_outputs_sha256=before.hexdigest(),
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
  from jetlink.queues import PolicyQueues
  from jetlink.spec import spec_from_onnx
  from openpilot.tools.jetson.fe_ort import VERSION
  source = Path(__file__).resolve().parents[3] / MODEL
  with tempfile.TemporaryDirectory() as tmp:
    trial = fe.export(source, Path(tmp) / 'models')
    spec = spec_from_onnx(str(source), frame_skip=4)
    def progress(n, differences):
      print(json.dumps(dict(completed=n, differences=differences)), flush=True)

    with (closing(CPUReference(source, threads=1, bounded_memory=True)) as ref,
          closing(CPUReference(trial['onnx'], threads=1, bounded_memory=True)) as test):
      for backend in (ref, test):
        if backend.session.get_providers() != ['CPUExecutionProvider'] or backend.evidence['version'] != VERSION:
          raise ValueError('Unexpected ONNX Runtime CPU backend')
      report = compare(spec, PolicyQueues, ref.run, test.run, fe.PACED_FRAMES, progress)
    if digest(source) != MODEL_SHA or digest(Path(trial['onnx'])) != fe.CANDIDATE:
      raise ValueError('FE replay model changed')
    report.update(machine=platform.machine(), ort_version=VERSION, source_sha256=MODEL_SHA, candidate_sha256=fe.CANDIDATE)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report['bit_exact'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
