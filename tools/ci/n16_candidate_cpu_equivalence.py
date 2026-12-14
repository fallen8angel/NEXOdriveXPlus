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


def absolute_error(expected, actual, shape, dtype):
  import numpy as np
  if (expected.shape != tuple(shape) or actual.shape != tuple(shape)
      or expected.dtype != dtype or actual.dtype != dtype
      or not np.isfinite(expected).all() or not np.isfinite(actual).all()):
    raise ValueError('Candidate output shape, dtype or finite values differ')
  return float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))


def compare_values(expected, actual, shape, dtype):
  error = absolute_error(expected, actual, shape, dtype)
  if error > ATOL:
    raise ValueError(f'Candidate absolute error {error} exceeds {ATOL}')
  return error


def precision_reference(model):
  """Offline FP64 reference copy of one reviewed floating point operator.

  Preserve the node, attributes, shapes and exact stored input/weight values.
  Never modify the serialized candidate or either native runtime session.
  """
  import numpy as np
  import onnx
  from onnx.reference import ReferenceEvaluator
  promoted = onnx.ModelProto()
  promoted.CopyFrom(model)
  graph = promoted.graph
  for value in (*graph.input, *graph.output, *graph.value_info):
    tensor = value.type.tensor_type
    if tensor.elem_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
      raise ValueError('Unsupported diagnostic tensor type')
    tensor.elem_type = onnx.TensorProto.DOUBLE
  for tensor in graph.initializer:
    if tensor.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
      raise ValueError('Unsupported diagnostic weight type')
    weight = onnx.numpy_helper.to_array(tensor).astype(np.float64)
    tensor.CopyFrom(onnx.numpy_helper.from_array(weight, name=tensor.name))
  onnx.checker.check_model(promoted, full_check=True)
  return ReferenceEvaluator(promoted)


def rounded_reference(high, shape, dtype):
  import numpy as np
  if high.shape != tuple(shape) or high.dtype != np.float64 or not np.isfinite(high).all():
    raise ValueError('Invalid FP64 reference output')
  rounded = high.astype(dtype)
  absolute_error(rounded, rounded, shape, dtype)
  return rounded


def diagnose_values(expected, actual, high, shape, dtype):
  """Compare both native outputs against one common rounded FP64 result."""
  import numpy as np
  rounded = rounded_reference(high, shape, dtype)
  reference_error = absolute_error(rounded, expected, shape, dtype)
  runtime_error = absolute_error(rounded, actual, shape, dtype)
  return {'reference_vs_rounded_fp64': reference_error,
          'runtime_vs_rounded_fp64': runtime_error,
          'reference_exact_rounded_count': int(np.count_nonzero(expected == rounded)),
          'runtime_exact_rounded_count': int(np.count_nonzero(actual == rounded)),
          'element_count': int(rounded.size)}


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
  sender_session = ort.InferenceSession(raw, sess_options=options, providers=['CPUExecutionProvider'])
  session = ort.InferenceSession(received, sess_options=options, providers=['CPUExecutionProvider'])
  if any(s.get_providers() != ['CPUExecutionProvider'] for s in (sender_session, session)):
    raise RuntimeError('CPU provider required')
  rng = np.random.default_rng(20261213 + row['index'])
  count = int(np.prod(shape, dtype=np.int64))
  errors, failures, transport_errors = {}, {}, {}
  native_errors, native_discrepancies = {}, {}
  # ONNX Reference MatMul delegates directly to NumPy at the input dtype.
  # The official FP16 case 724/ramp established that native reference,
  # rather than ORT, exceeded the limit against rounded FP64. Use one
  # consistent high-precision oracle for EVERY MatMul case. Keep other
  # operator reference paths unchanged; retain every native discrepancy.
  use_fp64 = row['op'] == 'MatMul'
  diagnostic = precision_reference(model) if use_fp64 else None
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
    sender = sender_session.run(None, feeds)
    if len(expected) != 1 or len(actual) != 1 or len(sender) != 1:
      raise ValueError('Unexpected candidate output count')
    transport_error = absolute_error(sender[0], actual[0], out_shape, output_dtype)
    transport_errors[case] = transport_error
    native_error = absolute_error(expected[0], actual[0], out_shape, output_dtype)
    native_errors[case] = native_error
    high = None
    if use_fp64:
      high, = diagnostic.run(None, {name: data.astype(np.float64)})
      oracle = rounded_reference(high, out_shape, output_dtype)
    else:
      oracle = expected[0]
    # Both native ORT sessions must individually meet the same 0.005 bound.
    error = max(absolute_error(oracle, actual[0], out_shape, output_dtype),
                absolute_error(oracle, sender[0], out_shape, output_dtype))
    errors[case] = error
    if native_error > ATOL or error > ATOL or transport_error != 0:
      detail = {'index': row['index'], 'op': row['op'], 'case': case,
                'output_dtype': str(output_dtype), 'output_shape': out_shape,
                'native_abs_error': native_error, 'acceptance_abs_error': error,
                'same_runtime_abs_error': transport_error}
      if high is not None:
        detail.update(diagnose_values(expected[0], actual[0], high, out_shape, output_dtype))
      if native_error > ATOL:
        native_discrepancies[case] = detail
        print(json.dumps({'native_reference_discrepancy': detail}, sort_keys=True), flush=True)
      if error > ATOL or transport_error != 0:
        failures[case] = detail
        print(json.dumps({'failed_case': detail}, sort_keys=True), flush=True)
  return {'index': row['index'], 'op': row['op'], 'max_abs_error': max(errors.values()),
          'cases': errors, 'same_runtime_cases': transport_errors, 'failures': failures,
          'reference_backend': 'onnx_reference_fp64_rounded' if use_fp64 else 'onnx_reference_native',
          'native_reference_cases': native_errors, 'native_reference_discrepancies': native_discrepancies}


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
  passed = all(not r['failures'] for r in results)
  return {'scope': 'isolated_candidate_cpu_equivalence', 'inventory_sha256': pin,
          'candidate_count': len(results), 'case_count': len(results) * len(CASES),
          'absolute_tolerance': ATOL, 'max_abs_error': max(r['max_abs_error'] for r in results),
          'reference_backend': 'onnx_reference_fp64_rounded_matmul_native_other',
          'received_backend': 'onnxruntime_cpu',
          'native_reference_max_abs_error': max(max(r['native_reference_cases'].values()) for r in results),
          'native_reference_discrepancy_count': sum(len(r['native_reference_discrepancies']) for r in results),
          'results': results, 'candidate_cpu_equivalence_verified': passed,
          'failed_case_count': sum(len(r['failures']) for r in results),
          'same_runtime_transfer_exact': all(
            all(v == 0 for v in r['same_runtime_cases'].values()) for r in results),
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
  print(encoded, flush=True)
  return 0 if result['candidate_cpu_equivalence_verified'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
