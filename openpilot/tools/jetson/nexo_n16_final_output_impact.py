"""Bounded first-frame CPU-tail counterfactual. Never an acceptance or driving test."""
import os

PRESET = ('final-output-impact',)
PHASE = 'offline_gpu_final_output_impact_complete'


def output_metrics(expected, actual, spec):
  """Raw public outputs and named slices; relative L2 is descriptive only."""
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array
  if not actual or 'outputs' not in actual or not set(actual) <= set(expected) <= set(spec['output_shapes']):
    raise ValueError('Missing or unexpected CPU-tail public outputs')
  pairs = {name: (expected[name], value) for name, value in actual.items()}
  for name, (first, last) in spec['output_slices'].items():
    pairs['outputs:' + name] = (expected['outputs'][:, first:last], actual['outputs'][:, first:last])
  metrics = {}
  for name, (reference, candidate) in pairs.items():
    metric = compare_array(reference, candidate, name)
    x, y = reference.astype(np.float64), candidate.astype(np.float64)
    norm = float(np.sqrt(np.mean(x*x)))
    metric['reference_rms'] = norm
    metric['relative_l2'] = metric['rmse'] / norm if norm else None
    metrics[name] = metric
  return metrics


def compare_tail(session, feeds, expected, boundary, gpu, spec):
  """One fixed synthetic input; replace only cut tensors, never recurrent state."""
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_cpu_precision import _feeds
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import compare_array
  if len(boundary) != 9 or set(gpu) != set(boundary) or set(boundary) & set(feeds):
    raise ValueError('Expected nine separate cut-360 boundary tensors')
  names = [v.name for v in session.get_outputs()]
  if len(set(names)) != len(names) or 'outputs' not in names or not set(names) <= set(spec['output_shapes']):
    raise ValueError('CPU-tail must own the final driving vector')
  if not set(boundary) <= {v.name for v in session.get_inputs()}:
    raise ValueError('Missing CPU-tail boundary input')
  errors = {n: compare_array(v, gpu[n], n) for n, v in boundary.items()}

  def run(values):
    actual = dict(zip(names, session.run(None, _feeds(session, {**feeds, **values})), strict=True))
    return output_metrics(expected, actual, spec)

  control = run(boundary)
  if any(m['max_abs_error'] != 0 for m in control.values()):
    raise ValueError('CPU-tail control must exactly reproduce original public outputs')
  # Ideal storage rounding of resolved FP32 edges, not a wider full-model reference.
  rounded = dict(boundary)
  rounded_names = []
  for name, value in boundary.items():
    if value.dtype == np.float32:
      with np.errstate(over='ignore', invalid='ignore'):
        candidate = value.astype(np.float16).astype(np.float32)
      if not np.isfinite(candidate).all():
        raise ValueError('Ideal boundary rounding overflow: ' + name)
      rounded[name] = candidate
      rounded_names.append(name)
    elif value.dtype != np.float16:
      raise ValueError('Unexpected boundary precision: ' + name)
  if not rounded_names:
    raise ValueError('No resolved FP32 boundaries to test')
  variants = {'cpu_boundary_control': control, 'ideal_fp16_boundary_rounding': run(rounded),
              'observed_gpu_left_boundary': run(gpu)}
  # Limit attribution to the two largest strict failures; do not assume that
  # individual effects add or that a failing boundary is the root cause.
  selected = sorted((n for n in errors if not errors[n]['passed']),
                    key=lambda n: (-errors[n]['max_abs_error'], n))[:2]
  for name in selected:
    variants['gpu_edge:' + name] = run({**boundary, name: gpu[name]})
  return {'reference': 'original_pinned_onnx_cpu_first_synthetic_frame',
          'scope': 'resolved_cpu_right_with_fixed_inputs_and_boundary_substitution',
          'model_sha256': spec['sha256'], 'cpu_control_exact': True,
          'compared_public_outputs': sorted(names),
          'unmeasured_public_outputs': sorted(set(spec['output_shapes']) - set(names)),
          'rounded_fp32_boundaries': sorted(rounded_names), 'selected_gpu_edges': selected,
          'boundary_errors': errors, 'output_metrics': variants,
          'relative_l2_is_acceptance_metric': False,
          'independent_full_model_fp32_reference_verified': False,
          'full_model_gpu_parity_verified': False, 'production_activation_allowed': False,
          'note': 'Raw output slices, not calibrated predictions; one synthetic frame, no GPU right half or recurrence.'}


def impact_worker(stage):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_cpu_workers import ReferenceReplay, input_digest
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import load_arrays, synthetic_feeds
  from openpilot.tools.jetson.nexo_n16_registry import load_registry
  try:
    os.nice(5)
    save_json(stage / 'phase.json', {'phase': 'final_output_cpu_reference'})
    spec, _ = load_registry()
    proof = read_report(stage / 'probe-result.json')['plan']
    boundary = load_arrays(stage / 'first-boundary.npz')
    gpu = load_arrays(stage / 'plain-gpu.npz')
    if (proof.get('probe_public_outputs_exact') is not True
        or set(boundary) != {edge['tensor'] for edge in proof['boundary']}):
      raise ValueError('Unverified first-frame boundary provenance')
    replay = ReferenceReplay(stage / 'reference.xz', spec, frames=1)
    try:
      feeds = synthetic_feeds(replay.get_inputs(), 0)
      if input_digest(feeds).hex() != proof['first_frame_input_sha256']:
        raise ValueError('First-frame input identity mismatch')
      expected = dict(zip([v.name for v in replay.get_outputs()], replay.run(None, feeds), strict=True))
      replay.finish()
    finally:
      replay.close()
    save_json(stage / 'phase.json', {'phase': 'final_output_cpu_right'})
    session = cpu_session(stage / 'right.onnx')
    result = compare_tail(session, feeds, expected, boundary, gpu, spec)
    result['first_frame_input_sha256'] = proof['first_frame_input_sha256']
    save_json(stage / 'final_output_impact-result.json', result)
  except BaseException as error:
    save_json(stage / 'final_output_impact-failure.json', {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
