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
    x = reference.astype(np.float64)
    norm = float(np.sqrt(np.mean(x*x)))
    metric['reference_rms'] = norm
    metric['relative_l2'] = metric['rmse'] / norm if norm else None
    metrics[name] = metric
  return metrics


def same_scale_metrics(reference, candidate, name):
  """Compare FP16/FP32 stored values without additional half rounding."""
  import numpy as np
  from openpilot.tools.jetson.nexo_n16_fp32_reference import compare_widened
  allowed = (np.dtype('float16'), np.dtype('float32'))
  if reference.dtype.kind == 'f' or candidate.dtype.kind == 'f':
    if reference.dtype not in allowed or candidate.dtype not in allowed:
      raise ValueError('Unsupported three-way float storage: ' + name)
    result = compare_widened(reference.astype(np.float32), candidate.astype(np.float32), name)
  else:
    result = compare_widened(reference, candidate, name)
  return {**result, 'reference_storage_dtype': str(reference.dtype),
          'candidate_storage_dtype': str(candidate.dtype)}


def direct_public_metrics(reference, candidate, spec):
  if 'outputs' not in candidate or not set(candidate) <= set(reference) == set(spec['output_shapes']):
    raise ValueError('Unexpected three-way public output ownership')
  pairs = {n: (reference[n], v) for n, v in candidate.items()}
  for name, (first, last) in spec['output_slices'].items():
    pairs['outputs:' + name] = (reference['outputs'][:, first:last], candidate['outputs'][:, first:last])
  return {n: same_scale_metrics(a, b, n) for n, (a, b) in pairs.items()}


def compare_tail(session, feeds, expected, boundary, gpu, spec, *, widened_left=None, widened_public=None):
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

  def run_values(values):
    return dict(zip(names, session.run(None, _feeds(session, {**feeds, **values})), strict=True))

  def run(values):
    return output_metrics(expected, run_values(values), spec)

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
  gpu_public = run_values(gpu)
  variants = {'cpu_boundary_control': control, 'ideal_fp16_boundary_rounding': run(rounded),
              'observed_gpu_left_boundary': output_metrics(expected, gpu_public, spec)}
  # Limit attribution to the two largest strict failures; do not assume that
  # individual effects add or that a failing boundary is the root cause.
  selected = sorted((n for n in errors if not errors[n]['passed']),
                    key=lambda n: (-errors[n]['max_abs_error'], n))[:2]
  for name in selected:
    variants['gpu_edge:' + name] = run({**boundary, name: gpu[name]})
  extra = {}
  if (widened_left is None) != (widened_public is None):
    raise ValueError('Incomplete widened three-way evidence')
  if widened_left is not None:
    if not set(boundary) <= set(widened_left) <= set(boundary) | set(expected):
      raise ValueError('Unexpected widened left output ownership')
    if set(widened_public) != set(expected) or set(expected) != set(spec['output_shapes']):
      raise ValueError('Incomplete widened public output evidence')
    cpu_wide_errors = {n: same_scale_metrics(v, widened_left[n], n) for n, v in boundary.items()}
    direct_gpu_errors = {n: same_scale_metrics(widened_left[n], gpu[n], n) for n in boundary}
    transport = {}
    for n, v in boundary.items():
      candidate = widened_left[n]
      if candidate.dtype != np.float32 or v.dtype not in (np.dtype('float16'), np.dtype('float32')):
        raise ValueError('Unexpected widened boundary storage: ' + n)
      with np.errstate(over='ignore', invalid='ignore'):
        transport[n] = candidate.astype(v.dtype)
      if not np.isfinite(transport[n]).all():
        raise ValueError('Widened CPU transport overflow: ' + n)
    wide_left_original_tail = run_values(transport)
    selected_wide = sorted((n for n in cpu_wide_errors if not cpu_wide_errors[n]['passed']),
                           key=lambda n: (-cpu_wide_errors[n]['max_abs_error'], n))[:2]
    extra['three_way'] = {
      'scope': 'same_input_widened_resolved_cpu_and_gpu_left_original_cpu_tail',
      'cpu_widened_vs_original_boundaries': cpu_wide_errors,
      'gpu_left_vs_cpu_widened_boundaries': direct_gpu_errors,
      'cpu_widened_transport_rounding': {n: same_scale_metrics(widened_left[n], transport[n], n)
                                         for n in boundary},
      'cpu_widened_full_vs_original_public': direct_public_metrics(expected, widened_public, spec),
      'gpu_left_original_tail_vs_cpu_widened_full': direct_public_metrics(widened_public, gpu_public, spec),
      'cpu_widened_left_original_tail_vs_original': output_metrics(expected, wide_left_original_tail, spec),
      'gpu_left_vs_cpu_widened_left_same_original_tail': output_metrics(wide_left_original_tail, gpu_public, spec),
      'selected_widened_edges': selected_wide,
      'widened_edge_original_tail_vs_original': {
        n: run({**boundary, n: transport[n]}) for n in selected_wide},
      'independent_original_graph_fp32_verified': False,
      'relative_l2_is_acceptance_metric': False, 'production_activation_allowed': False,
    }
  return {**extra, 'reference': 'original_pinned_onnx_cpu_first_synthetic_frame',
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


def impact_worker(stage, three_way=False):
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  from openpilot.tools.jetson.nexo_n16_cpu_workers import ReferenceReplay, input_digest
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest, load_arrays, synthetic_feeds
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
    kwargs = {}
    if three_way:
      left_receipt = read_report(stage / 'fp32_left-result.json')
      right_receipt = read_report(stage / 'fp32_right-result.json')
      gpu_receipt = read_report(stage / 'gpu_plain-result.json')
      for receipt in (left_receipt, right_receipt, gpu_receipt):
        if receipt.get('first_frame_input_sha256') != proof['first_frame_input_sha256']:
          raise ValueError('Three-way input identity differs')
      if (left_receipt.get('left_archive_sha256') != digest(stage / 'fp32-left.npz')
          or right_receipt.get('public_archive_sha256') != digest(stage / 'fp32-public.npz')
          or gpu_receipt.get('boundary_archive_sha256') != digest(stage / 'plain-gpu.npz')):
        raise ValueError('Three-way archive identity differs')
      kwargs = {'widened_left': load_arrays(stage / 'fp32-left.npz'),
                'widened_public': load_arrays(stage / 'fp32-public.npz')}
    result = compare_tail(session, feeds, expected, boundary, gpu, spec, **kwargs)
    result['first_frame_input_sha256'] = proof['first_frame_input_sha256']
    save_json(stage / 'final_output_impact-result.json', result)
  except BaseException as error:
    save_json(stage / 'final_output_impact-failure.json', {'error': f'{type(error).__name__}: {error}'[:500]})
    raise
