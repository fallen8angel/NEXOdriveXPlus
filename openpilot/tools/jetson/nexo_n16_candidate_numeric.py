"""Shared P0/P3 numerical reference; no GPU or vehicle side effects."""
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


def case_inputs(shape, dtype, index):
  """Exact four P0 synthetic inputs, in their original order."""
  import numpy as np
  rng = np.random.default_rng(20261213 + index)
  count = int(np.prod(shape, dtype=np.int64))
  for case in CASES:
    if case == 'zeros':
      data = np.zeros(shape, dtype=dtype)
    elif case == 'constant':
      data = np.full(shape, 0.03125, dtype=dtype)
    elif case == 'ramp':
      data = np.linspace(-0.125, 0.125, count, dtype=np.float32).reshape(shape).astype(dtype)
    else:
      data = rng.uniform(-0.125, 0.125, size=shape).astype(dtype)
    yield case, data
