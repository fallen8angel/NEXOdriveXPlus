"""CPU-only residual-chain storage sensitivity on pinned observed operands.

No graph precision rewrite, TensorRT build, vehicle I/O or acceptance decision.
"""
import math

PRESET = ('precision-accumulation',)
PHASE = 'offline_cpu_precision_accumulation_complete'


def compare_storage_cases(operations, feeds, observed):
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array
  from openpilot.tools.jetson.nexo_n16_residual import MAX_ELEMENTS, TARGETS

  if (len(operations) != 3 or tuple(row[0] for row in operations)[-1] != TARGETS[-1]
      or {row[0]: row[1] for row in operations} != dict(zip(TARGETS, ('Add', 'Mul', 'Add'), strict=True))
      or len(feeds) not in range(1, 5) or set(observed) != set(TARGETS)
      or set(feeds) & set(observed)):
    raise ValueError('Invalid residual sensitivity contract')
  if any(v.dtype != np.float32 or not 0 < v.size <= MAX_ELEMENTS or v.ndim > 4
         or not np.isfinite(v).all() for v in (*feeds.values(), *observed.values())):
    raise ValueError('Invalid residual sensitivity arrays')

  def storage(a):
    with np.errstate(over='ignore', invalid='ignore'):
      out = a.astype(np.float16).astype(np.float32)
    if not np.isfinite(out).all():
      raise ValueError('FP16 storage overflow')
    return out

  def replay(gates):
    values = {n: storage(a) if n in gates else a for n, a in feeds.items()}
    outputs = {}
    for target, op, inputs in operations:
      if target in values or len(inputs) != 2 or any(n not in values for n in inputs):
        raise ValueError('Invalid residual topology')
      a, b = (values[n] for n in inputs)
      if math.prod(np.broadcast_shapes(a.shape, b.shape)) > MAX_ELEMENTS:
        raise ValueError('Residual broadcast exceeds bound')
      out = a + b if op == 'Add' else a * b
      if out.shape != observed[target].shape or not np.isfinite(out).all():
        raise ValueError('Invalid residual result geometry')
      values[target] = outputs[target] = storage(out) if target in gates else out
    return outputs

  baseline = replay(set())
  anchor = {n: compare_array(observed[n], baseline[n], n) for n in observed}
  # No tolerance relaxation: report a mismatch as a failed diagnostic rather
  # than attributing an already divergent baseline to half storage.
  if not all(m['passed'] for m in anchor.values()):
    raise ValueError('Residual FP32 replay differs from observed CPU')
  gates = (*feeds, *(row[0] for row in operations))
  cases = {'all_half_storage': set(gates), 'leaf_half_storage_only': set(feeds),
           'node_half_storage_only': set(observed)}
  for i, gate in enumerate(gates):
    cases[f'only_{i}'] = {gate}
    cases[f'except_{i}'] = set(gates) - {gate}
  all_half = replay(set(gates))
  results = {}
  for label, active in cases.items():
    values = replay(active)
    results[label] = {
      'rounded_storage_ports': [n for n in gates if n in active],
      'vs_fp32_replay': {n: compare_array(baseline[n], values[n], n) for n in observed},
      'vs_observed_cpu': {n: compare_array(observed[n], values[n], n) for n in observed},
      'vs_all_half_storage': {n: compare_array(all_half[n], values[n], n) for n in observed},
    }
  return {'scope': 'three_node_residual_cpu_storage_counterfactual',
          'operations': operations, 'storage_ports': gates, 'baseline_vs_observed': anchor,
          'baseline_exact': all(m['max_abs_error'] == 0 for m in anchor.values()),
          'cases': results, 'native_fp16_execution_verified': False,
          'earlier_encoder_accumulation_measured': False, 'production_activation_allowed': False}


def accumulation_worker(source, stage):
  import os
  from pathlib import Path
  import numpy as np
  import onnx
  from onnx import TensorProto as T, numpy_helper
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  from openpilot.tools.jetson.nexo_n16_gpu_trace import trace_cpu, read_fp16_initializer
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays
  from openpilot.tools.jetson.nexo_n16_residual import PRESET as RESIDUAL_PRESET, TARGETS, MAX_ELEMENTS, residual_contract
  from openpilot.tools.jetson.nexo_n16_trt_trial import MODEL_BYTES, MODEL_SHA

  source, stage = Path(source), Path(stage)
  try:
    nice = os.nice(5)
    if source.is_symlink() or source.stat().st_size != MODEL_BYTES or digest(source) != MODEL_SHA:
      raise ValueError('Pinned original ONNX identity changed')
    save_json(stage / 'phase.json', {'phase': 'precision_accumulation_cpu_trace'})
    trace = trace_cpu(stage, RESIDUAL_PRESET, patched=False, original_ops_only=True)
    if len(trace['boundary_errors']) != 9 or any(trace['boundary_errors'].values()):
      raise ValueError('CPU trace did not preserve all nine boundary arrays')
    arrays = load_arrays(stage / 'trace-original.npz')
    model = onnx.load(stage / 'left.onnx', load_external_data=False)
    operations, leaves = residual_contract(model.graph)
    constants = {v.name: v for v in model.graph.initializer}
    feeds = {}
    for name in leaves:
      if name in arrays:
        a = arrays[name]
      elif name in constants:
        value = constants[name]
        if math.prod(value.dims) > MAX_ELEMENTS or value.data_type not in (T.FLOAT, T.FLOAT16):
          raise ValueError('Unsupported residual constant')
        if value.data_location == T.EXTERNAL:
          a = read_fp16_initializer(value, external_dir=stage)
        else:
          a = numpy_helper.to_array(value)
      else:
        raise ValueError('Missing residual operand: ' + name)
      if a.dtype not in (np.float16, np.float32):
        raise ValueError('Unsupported residual operand dtype')
      feeds[name] = a.astype(np.float32)
    observed = {name: arrays[name] for name in TARGETS}
    del model, constants, arrays
    if any(a.shape != (1, 1024, 8, 16) for a in observed.values()):
      raise ValueError('Pinned residual output geometry changed')
    save_json(stage / 'phase.json', {'phase': 'precision_accumulation_storage_cases'})
    result = compare_storage_cases(operations, feeds, observed)
    save_json(stage / 'accumulation-result.json', {
      **result, 'source_sha256': MODEL_SHA, 'trace_boundary_errors': trace['boundary_errors'],
      'worker_nice': nice, 'gpu_inference_verified': False, 'actual_kernel_precision_measured': False})
  except BaseException as error:
    save_json(stage / 'accumulation-failure.json', {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
