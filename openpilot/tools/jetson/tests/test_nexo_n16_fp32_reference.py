import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import pytest

from openpilot.tools.jetson.nexo_n16_fp32_reference import compare_widened, widen_graph


def make_graph(tmp_path, *, domain=''):
  weights = np.array([.125, -.25], np.float16)
  (tmp_path / 'weights.bin').write_bytes(b'prefix' + weights.tobytes())
  w = numpy_helper.from_array(weights, 'w')
  w.ClearField('raw_data')
  w.data_location = T.EXTERNAL
  for k, v in (('location', 'weights.bin'), ('offset', '6'), ('length', '4')):
    e = w.external_data.add()
    e.key, e.value = k, v
  graph = helper.make_graph(
    [helper.make_node('Add', ['x', 'w'], ['sum'], domain=domain),
     helper.make_node('Cast', ['sum'], ['y'], to=T.FLOAT16)],
    'fixture', [helper.make_tensor_value_info('x', T.FLOAT16, [2])],
    [helper.make_tensor_value_info('y', T.FLOAT16, [2])], initializer=[w],
    value_info=[helper.make_tensor_value_info('sum', T.FLOAT16, [2])])
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
  model.ir_version = 9
  onnx.save_model(model, tmp_path / 'left.onnx')
  return weights


def test_widen_exact_external_half_values_and_cast(tmp_path):
  weights = make_graph(tmp_path)
  source = tmp_path / 'left.onnx'
  original = source.read_bytes()
  destination = tmp_path / 'fp32_left.onnx'
  counts = widen_graph(source, destination)
  assert counts == {'half_initializers': 1, 'half_attribute_tensors': 0,
                    'half_casts': 1, 'half_value_types': 3, 'widened_external_bytes': 8}
  assert source.read_bytes() == original
  assert (tmp_path / 'weights.bin').read_bytes() == b'prefix' + weights.tobytes()
  model = onnx.load(destination)
  np.testing.assert_array_equal(numpy_helper.to_array(model.graph.initializer[0]), weights.astype(np.float32))
  assert model.graph.input[0].type.tensor_type.elem_type == T.FLOAT
  assert model.graph.node[1].attribute[0].i == T.FLOAT
  import onnxruntime as ort
  session = ort.InferenceSession(str(destination), providers=['CPUExecutionProvider'])
  x = np.array([1.0001, 2.0002], np.float32)
  np.testing.assert_array_equal(session.run(None, {'x': x})[0], x + weights.astype(np.float32))


def test_widen_rejects_unsupported_domain(tmp_path):
  make_graph(tmp_path, domain='custom')
  with pytest.raises(ValueError, match='Unsupported operator domain'):
    widen_graph(tmp_path / 'left.onnx', tmp_path / 'fp32_left.onnx')


def test_widened_metrics_keep_strict_policy():
  a = np.array([1, 2], np.float16)
  b = np.array([1, 2.01], np.float32)
  result = compare_widened(a, b, 'test')
  assert result['original_dtype'] == 'float16'
  assert result['widened_dtype'] == 'float32'
  assert result['outside_tolerance'] == 1
  assert not result['passed']
  with pytest.raises(ValueError, match='Expected FP32'):
    compare_widened(a, a, 'test')
