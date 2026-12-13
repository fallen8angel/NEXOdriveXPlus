"""Synthetic whole N16 comparison. Called only by the guarded display bench worker."""
from __future__ import annotations

import os
from types import SimpleNamespace

from openpilot.tools.jetson.nexo_n16_cpu_precision import FRAMES, compare_sequence, cpu_session
from openpilot.tools.jetson.nexo_n16_cpu_workers import ReferenceReplay, write_reference
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
from openpilot.tools.jetson.nexo_n16_split_gpu import GpuSession

JOURNAL = 'whole-gpu.xz'


class WholeSession(GpuSession):
  """Use Carrot's actual pinned bindings without parsing another 800 MB ONNX."""
  def __init__(self, engine):
    def describe(bindings):
      types = {'float16': 'float16', 'float32': 'float', 'uint8': 'uint8', 'int32': 'int32', 'bool': 'bool'}
      return {name: SimpleNamespace(name=name, shape=list(b.shape), type='tensor(' + types[str(b.dtype)] + ')')
              for name, b in bindings.items()}
    self.engine, self.times = engine, []
    self.inputs, self.outputs = describe(engine.inputs), describe(engine.outputs)


def capture(engine, stage, spec, status):
  import numpy as np
  if not (status['whole_plan_built'] is True and status['identical_refit']['completed'] is True
          and status['gpu_inference_verified'] is True and status['samples'] == 3):
    raise RuntimeError('Requires successful stripped whole-plan smoke test')
  session = WholeSession(engine)
  def mark(frame):
    status.update(phase='whole_gpu_frame_' + str(frame))
    if frame % 10 == 0:
      save_json(stage / 'result.json', status)
  status.update(state='running', whole_smoke_verified=True, gpu_parity_verified=False)
  record = write_reference(session, spec, stage / JOURNAL, mark)
  times = session.times
  if len(times) != FRAMES or min(times) <= 0 or not np.isfinite(times).all():
    raise RuntimeError('Incomplete whole GPU timings')
  status.update(phase='whole_gpu_recorded', gpu_record=record,
                input_copy_and_synchronized_engine_ms={'mean': float(np.mean(times)), 'p95': float(np.percentile(times, 95)),
                                                       'p99': float(np.percentile(times, 99)), 'max': max(times)})


def compare(original, stage, spec, mark):
  # Treat the sealed GPU journal as the candidate, including its own state chain.
  # The unmodified ONNX CPU session is still the reference.
  replay = ReferenceReplay(stage / JOURNAL, spec)
  try:
    comparison = compare_sequence(original, replay, None, spec, mark, whole_candidate=True)
    replay.finish()
  finally:
    replay.close()
  return {k: comparison[k] for k in ('frames_completed', 'stateful_140_frames_verified', 'distinct_image_frames',
          'failure_counts_by_output', 'policy', 'first_frame_output_max_abs_error', 'later_frames_output_max_abs_error',
          'max_abs_error_by_output', 'failed_output_count', 'failed_outputs')}


def cpu_worker(stage):
  from openpilot.tools.jetson.nexo_n16_registry import load_registry
  from openpilot.tools.jetson.nexo_n16_trt_trial import N16_SOURCE, MODEL_SHA, digest
  os.setsid()
  os.nice(5)
  target = stage / 'result.json'
  status = read_report(target)
  def mark(frame):
    if frame % 10 == 0:
      status.update(phase='whole_cpu_frame_' + str(frame))
      save_json(target, status)
  try:
    spec, _ = load_registry()
    if (status.get('phase') != 'whole_gpu_recorded' or status['gpu_record']['frames'] != FRAMES
        or status['model_sha256'] != spec['sha256'] or N16_SOURCE.is_symlink() or digest(N16_SOURCE) != MODEL_SHA):
      raise ValueError('GPU record or original N16 identity changed')
    status.update(phase='whole_cpu_loading')
    save_json(target, status)
    metrics = compare(cpu_session(N16_SOURCE), stage, spec, mark)
    status.update(whole_comparison=metrics, phase='whole_comparison_complete',
                  state='passed' if metrics['stateful_140_frames_verified'] else 'failed',
                  note='Offline whole-model synthetic comparison only. Never publish or activate.')
    if status['state'] != 'passed':
      status['error'] = 'N16 whole CPU/GPU numerical parity failed'
  except Exception as error:
    status.update(state='failed', error=f'{type(error).__name__}: {error}'[:500])
  save_json(target, status)
