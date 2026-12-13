"""Offline x86 CPU candidate execution parity, before and after private transfer.

This is isolated operator evidence, not whole N16 recurrent model parity.
No Jetson runtime dependencies, CUDA, TensorRT or vehicle activation.
"""
import argparse
import json
from pathlib import Path
import platform

from openpilot.tools.jetson import nexo_n16_candidate_transfer as transfer
from openpilot.tools.jetson.carrot_light2_seed_candidates import OPS, port

ATOL = 0.005
CASES = ('zeros', 'constant', 'ramp', 'random')


def compare_values(expected, actual, shape, dtype):
  import numpy as np
  if (expected.shape != tuple(shape) or actual.shape != tuple(shape)
      or expected.dtype != dtype or actual.dtype != dtype
      or not np.isfinite(expected).all() or not np.isfinite(actual).all()):
    raise ValueError('Candidate output shape, dtype or finite values differ')
  error = float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))
  if error > ATOL:
    raise ValueError(f'Candidate absolute error {error} exceeds {ATOL}')
  return error


def execute_pair(before, after, row):
  import numpy as np
  import onnx
  import onnxruntime as ort
  from onnx.reference import ReferenceEvaluator
  dtype_map = {1: np.dtype('float32'), 10: np.dtype('float16')}
  with transfer.regular_file(before, transfer.candidates.MAX_ARTIFACT) as (stream, size):
    raw = transfer.read_exact(stream, size)
  with transfer.regular_file(after, transfer.candidates.MAX_ARTIFACT) as (stream, size):
    received = transfer.read_exact(stream, size)
  import hashlib
  if (raw != received or len(raw) != row['bytes']
      or hashlib.sha256(raw).hexdigest() != row['sha256']):
    raise ValueError('Candidate execution input differs from reviewed inventory')
  model = onnx.load_model_from_string(raw)
  graph = model.graph
  if (model.functions or graph.sparse_initializer or len(graph.node) != 1
      or len(graph.input) != 1 or len(graph.output) != 1
      or len(model.opset_import) != 1 or model.opset_import[0].domain
      or any(t.external_data or t.data_location != 0 for t in graph.initializer)
      or graph.node[0].domain or getattr(graph.node[0], 'overload', '')
      or graph.node[0].op_type not in OPS or graph.node[0].op_type != row['op']):
    raise ValueError('Expected one bounded standard operator')
  onnx.checker.check_model(model, full_check=True)
  input_type, shape = port(graph.input[0])
  output_type, out_shape = port(graph.output[0])
  input_dtype, output_dtype = dtype_map[input_type], dtype_map[output_type]
  name = graph.input[0].name
  reference = ReferenceEvaluator(model)
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  options.inter_op_num_threads = 1
  options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  session = ort.InferenceSession(received, sess_options=options, providers=['CPUExecutionProvider'])
  if session.get_providers() != ['CPUExecutionProvider']:
    raise RuntimeError('CPU provider required')
  rng = np.random.default_rng(20261213 + row['index'])
  count = int(np.prod(shape, dtype=np.int64))
  errors = {}
  for case in CASES:
    if case == 'zeros':
      data = np.zeros(shape, dtype=input_dtype)
    elif case == 'constant':
      data = np.full(shape, 0.03125, dtype=input_dtype)
    elif case == 'ramp':
      data = np.linspace(-0.125, 0.125, count, dtype=np.float32).reshape(shape).astype(input_dtype)
    else:
      data = rng.uniform(-0.125, 0.125, size=shape).astype(input_dtype)
    feeds = {name: data}
    expected = reference.run(None, feeds)
    actual = session.run(None, feeds)
    if len(expected) != 1 or len(actual) != 1:
      raise ValueError('Unexpected candidate output count')
    errors[case] = compare_values(expected[0], actual[0], out_shape, output_dtype)
  return {'index': row['index'], 'op': row['op'], 'max_abs_error': max(errors.values()),
          'cases': errors}


def verify(before, after, pin=transfer.REVIEWED_PIN):
  if platform.machine().lower() not in ('x86_64', 'amd64'):
    raise RuntimeError('Use a separate x86-64 workstation')
  if any(p.resolve().is_relative_to(transfer.candidates.LIVE_ROOT.resolve()) for p in (before, after)):
    raise ValueError('Never inspect installed runtime through this tool')
  if before.resolve() == after.resolve():
    raise ValueError('Separate sender and receiver directories required')
  _, source, _ = transfer.manifest(before, pin)
  _, received, _ = transfer.manifest(after, pin)
  if source != received:
    raise ValueError('Candidate manifests differ')
  results = [execute_pair(before / row['name'], after / row['name'], row)
             for row in source['candidates']]
  # Detect changes during execution as well as before it.
  transfer.manifest(before, pin)
  transfer.manifest(after, pin)
  return {'scope': 'isolated_candidate_cpu_equivalence', 'inventory_sha256': pin,
          'candidate_count': len(results), 'case_count': len(results) * len(CASES),
          'absolute_tolerance': ATOL, 'max_abs_error': max(r['max_abs_error'] for r in results),
          'reference_backend': 'onnx_reference', 'received_backend': 'onnxruntime_cpu',
          'results': results, 'candidate_cpu_equivalence_verified': True,
          'full_model_equivalence_verified': False, 'gpu_equivalence_verified': False,
          'gpu_build_authorized': False, 'production_activation_allowed': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('sender', type=Path)
  parser.add_argument('receiver', type=Path)
  parser.add_argument('--report', type=Path)
  args = parser.parse_args()
  result = verify(args.sender, args.receiver)
  encoded = json.dumps(result, sort_keys=True, allow_nan=False)
  if args.report:
    with args.report.open('x') as stream:
      stream.write(encoded + '\n')
  print(encoded)


if __name__ == '__main__':
  main()
