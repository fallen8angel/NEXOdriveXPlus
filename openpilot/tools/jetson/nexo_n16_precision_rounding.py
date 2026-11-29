"""Synthetic CPU-only attribution on observed first-frame boundary operands."""
import math

PRESET = ('precision-rounding',)
PHASE = 'offline_cpu_precision_rounding_complete'


def attribute(a, b, observed, op):
  """Independent binary64 reference; explicit half storage, not GPU arithmetic."""
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array
  if any(v.dtype != np.float32 or not np.isfinite(v).all() for v in (a, b, observed)):
    raise ValueError('Expected finite FP32 observed operands')
  if not 0 < observed.size <= 131072:
    raise ValueError('Unexpected output size')
  if op == 'Add':
    if not a.shape == b.shape == observed.shape:
      raise ValueError('Unexpected Add geometry')
  elif op == 'MatMul':
    if (a.ndim < 2 or b.ndim != 2 or not 0 < b.shape[0] <= 4096
        or a.shape[-1] != b.shape[0] or a.shape[:-1] + (b.shape[1],) != observed.shape
        or a.size > 524288 or b.size > 4194304):
      raise ValueError('Unexpected MatMul geometry')
  else:
    raise ValueError('Unsupported operation')

  def half(v):
    with np.errstate(over='ignore', invalid='ignore'):
      narrowed = v.astype(np.float16).astype(np.float64)
    if not np.isfinite(narrowed).all():
      raise ValueError('FP16 storage overflow')
    return narrowed

  # Choose coordinates using CPU output rounding, not GPU errors; retain a
  # separate uniform cohort so sparse errors do not bias both summaries.
  rounded = half(observed)
  error = np.abs(rounded - observed).ravel()
  cohorts = {
    'uniform': np.linspace(0, observed.size - 1, min(64, observed.size), dtype=np.int64),
    'largest_final_rounding': np.argsort(-error, kind='stable')[:64].astype(np.int64),
  }
  result = {}
  for label, indices in cohorts.items():
    original, first, second, both = [], [], [], []
    for flat in indices:
      index = np.unravel_index(flat, observed.shape)
      if op == 'Add':
        x, y = np.asarray(a[index], dtype=np.float64), np.asarray(b[index], dtype=np.float64)
        def exact(u, v):
          return math.fsum((float(u), float(v)))
      else:
        x, y = a[index[:-1]].astype(np.float64), b[:, index[-1]].astype(np.float64)
        def exact(u, v):
          return math.fsum(float(i) * float(j) for i, j in zip(u, v, strict=True))
      xh, yh = half(x), half(y)
      original.append(exact(x, y))
      first.append(exact(xh, y))
      second.append(exact(x, yh))
      both.append(exact(xh, yh))
    ref, first_ref, second_ref, both_ref = (np.asarray(v, dtype=np.float64)
                                           for v in (original, first, second, both))
    narrowed_out = half(both_ref)
    actual = observed.ravel()[indices].astype(np.float64)
    components = (first_ref - ref, second_ref - ref,
                  both_ref - first_ref - second_ref + ref, narrowed_out - both_ref, ref - actual)
    reconstruction = sum(components)
    if not np.allclose(reconstruction, narrowed_out - actual, atol=1e-9, rtol=1e-12):
      raise ValueError('Rounding attribution failed reconstruction')
    zero = np.zeros_like(ref)
    labels = ('first_operand_rounding', 'second_operand_rounding', 'interaction',
              'local_output_rounding', 'reference_minus_observed_cpu')
    result[label] = {
      'indices': indices.tolist(), 'sampled_elements': int(indices.size),
      'components': {name: compare_array(zero, delta, name)
                     for name, delta in zip(labels, components, strict=True)},
      'combined_counterfactual_vs_observed': compare_array(actual, narrowed_out, op),
      'reference_vs_observed': compare_array(ref, actual, op),
      'output_only_vs_observed': compare_array(actual, rounded.ravel()[indices], op),
      'reconstruction_max_abs': float(np.max(np.abs(reconstruction - (narrowed_out - actual)))),
    }
  return {'scope': 'local_cpu_observed_operands_only', 'op': op, 'output_elements': observed.size,
          'cohorts': result, 'native_fp16_execution_verified': False,
          'upstream_accumulation_measured': False, 'production_activation_allowed': False}


def rounding_worker(source, stage):
  """Run only in the existing guarded isolated worker; no engine or device IO."""
  import os
  from pathlib import Path
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  from openpilot.tools.jetson.nexo_n16_gpu_trace import DEFAULT_TARGETS, trace_cpu
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays
  from openpilot.tools.jetson.nexo_n16_trt_trial import MODEL_BYTES, MODEL_SHA
  source, stage = Path(source), Path(stage)
  try:
    nice = os.nice(5)
    if source.is_symlink() or source.stat().st_size != MODEL_BYTES or digest(source) != MODEL_SHA:
      raise ValueError('Pinned original ONNX identity changed')
    save_json(stage / 'phase.json', {'phase': 'precision_rounding_cpu_trace'})
    trace = trace_cpu(stage, DEFAULT_TARGETS, patched=False, original_ops_only=True)
    if len(trace['boundary_errors']) != 9 or any(trace['boundary_errors'].values()):
      raise ValueError('CPU trace did not preserve all nine boundary arrays')
    arrays = load_arrays(stage / 'trace-original.npz')
    results = {}
    for target, op in zip(DEFAULT_TARGETS, ('Add', 'MatMul'), strict=True):
      node = trace['producers'][target]
      if node['op'] != op or len(node['operands']) != 2 or arrays[target].size != 131072:
        raise ValueError('Pinned boundary contract changed')
      save_json(stage / 'phase.json', {'phase': 'precision_rounding_' + op})
      results[target] = {'operands': node['operands'],
                         **attribute(*(arrays[name] for name in node['operands']), arrays[target], op)}
    save_json(stage / 'rounding-result.json', {
      'source_sha256': MODEL_SHA, 'trace_boundary_errors': trace['boundary_errors'],
      'worker_nice': nice, 'outputs': results, 'gpu_inference_verified': False,
      'actual_kernel_precision_measured': False, 'production_activation_allowed': False})
  except BaseException as error:
    save_json(stage / 'rounding-failure.json', {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
