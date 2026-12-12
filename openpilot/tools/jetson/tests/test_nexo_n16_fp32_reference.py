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


def special_graph(tmp_path, *, value=-np.inf, op='Where', name='val_857', filename='right.onnx'):
  tensor = numpy_helper.from_array(np.array([value], np.float16), name)
  x = helper.make_tensor_value_info('x', T.FLOAT16, [2])
  inputs = [x]
  if op == 'Where':
    inputs.append(helper.make_tensor_value_info('mask', T.BOOL, [2]))
    nodes = [helper.make_node('Where', ['mask', name, 'x'], ['masked'], name='mask_select'),
             helper.make_node('Softmax', ['masked'], ['y'], axis=-1)]
  elif op == 'AttentionAdd':
    nodes = [helper.make_node('Add', ['x', name], ['masked'], name='attention_mask'),
             helper.make_node('Softmax', ['masked'], ['y'], axis=-1)]
  else:
    nodes = [helper.make_node(op, ['x', name], ['y'], name='other_consumer')]
  graph = helper.make_graph(nodes, 'special', inputs,
                            [helper.make_tensor_value_info('y', T.FLOAT16, [2])], initializer=[tensor])
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
  model.ir_version = 9
  path = tmp_path / filename
  onnx.save_model(model, path)
  return path


def test_negative_inf_mask_preserves_sign_and_finite_softmax(tmp_path):
  source = special_graph(tmp_path)
  original = source.read_bytes()
  destination = tmp_path / 'fp32_right.onnx'
  receipts = []
  widen_graph(source, destination, on_constant=receipts.append)
  assert source.read_bytes() == original
  assert receipts[0]['name'] == 'val_857'
  assert receipts[0]['negative_inf'] == 1
  assert receipts[0]['consumers'] == [{'node': 'mask_select', 'op': 'Where', 'domain': '', 'port': 1}]
  assert receipts[0]['permitted_special_constant'] is True
  result = onnx.load(destination)
  assert np.isneginf(numpy_helper.to_array(result.graph.initializer[0])).all()
  import onnxruntime as ort
  session = ort.InferenceSession(str(destination), providers=['CPUExecutionProvider'])
  actual = session.run(None, {'x': np.array([1, 2], np.float32), 'mask': np.array([True, False])})[0]
  np.testing.assert_array_equal(actual, np.array([0, 1], np.float32))


@pytest.mark.parametrize('value,op,name,filename', [
  (np.nan, 'Where', 'val_857', 'right.onnx'),
  (-np.inf, 'Mul', 'val_857', 'right.onnx'),
  (-np.inf, 'Add', 'val_857', 'right.onnx'),
  (-np.inf, 'Where', 'other_weight', 'right.onnx'),
  (-np.inf, 'Where', 'val_857', 'left.onnx'),
  (np.inf, 'Max', 'val_857', 'right.onnx'),
])
def test_reject_unknown_special_constant_with_receipt(tmp_path, value, op, name, filename):
  source = special_graph(tmp_path, value=value, op=op, name=name, filename=filename)
  receipts = []
  with pytest.raises(ValueError, match='Invalid FP16 constant'):
    widen_graph(source, tmp_path / 'fp32_test.onnx', on_constant=receipts.append)
  assert len(receipts) == 1
  assert receipts[0]['actual_dtype'] == 'float16'
  assert receipts[0]['consumer_count'] == 1
  assert receipts[0]['permitted_special_constant'] is False


def test_direct_attention_mask_contract(tmp_path):
  source = special_graph(tmp_path, op='AttentionAdd')
  # Use a finite/negative-infinity mask, not an all-masked Softmax row.
  model = onnx.load(source)
  model.graph.initializer[0].CopyFrom(numpy_helper.from_array(np.array([-np.inf, 0], np.float16), 'val_857'))
  onnx.save_model(model, source)
  receipts = []
  destination = tmp_path / 'fp32_right.onnx'
  widen_graph(source, destination, on_constant=receipts.append)
  assert receipts[0]['permitted_special_constant'] is True
  import onnxruntime as ort
  session = ort.InferenceSession(str(destination), providers=['CPUExecutionProvider'])
  np.testing.assert_array_equal(session.run(None, {'x': np.array([1, 2], np.float32)})[0],
                                np.array([0, 1], np.float32))


def cast_mask_graph(tmp_path, *, target=T.FLOAT, extra_nodes=(), public_alias=False):
  source = special_graph(tmp_path)
  model = onnx.load(source)
  graph = model.graph
  # Reproduce the observed ORT inserted Cast from a half scalar -Inf.
  graph.initializer[0].CopyFrom(numpy_helper.from_array(np.array(-np.inf, np.float16), 'val_857'))
  graph.node[0].input[1] = 'cast_mask'
  graph.node.insert(0, helper.make_node('Cast', ['val_857'], ['cast_mask'],
                                      name='InsertedPrecisionFreeCast_val_857', to=target))
  graph.node.extend(extra_nodes)
  if public_alias:
    graph.output.append(helper.make_tensor_value_info('cast_mask', target, []))
  onnx.save_model(model, source)
  return source


def test_cast_mask_tracks_terminal_and_preserves_scalar(tmp_path):
  source = cast_mask_graph(tmp_path)
  receipts = []
  destination = tmp_path / 'fp32_right.onnx'
  widen_graph(source, destination, on_constant=receipts.append)
  trace = receipts[0]['consumer_path']
  assert trace['accepted'] and receipts[0]['permitted_special_constant']
  assert [(e['op'], e['port']) for e in trace['edges']] == [('Cast', 0), ('Where', 1)]
  assert trace['edges'][0]['cast_to'] == T.FLOAT
  assert trace['edges'][1]['decision'] == 'where_data'
  model = onnx.load(destination)
  scalar = numpy_helper.to_array(model.graph.initializer[0])
  assert scalar.shape == () and scalar.dtype == np.float32 and np.isneginf(scalar)
  import onnxruntime as ort
  session = ort.InferenceSession(str(destination), providers=['CPUExecutionProvider'])
  np.testing.assert_array_equal(session.run(None, {'x': np.array([1, 2], np.float32),
                                                   'mask': np.array([True, False])})[0],
                                np.array([0, 1], np.float32))


@pytest.mark.parametrize('case', ['integer_cast', 'unsafe_branch', 'public_escape', 'depth_budget', 'unused_cast'])
def test_cast_is_not_terminal_permission(tmp_path, case):
  source = cast_mask_graph(tmp_path, target=T.INT64 if case == 'integer_cast' else T.FLOAT,
                           public_alias=case == 'public_escape')
  model = onnx.load(source)
  graph = model.graph
  if case == 'unsafe_branch':
    graph.node.append(helper.make_node('Mul', ['cast_mask', 'x'], ['unexpected']))
  if case == 'depth_budget':
    for i in range(9):
      graph.node.insert(1 + i, helper.make_node('Identity', ['cast_mask' if i == 0 else f'alias{i-1}'], [f'alias{i}']))
    graph.node[10].input[1] = 'alias8'
  if case == 'unused_cast':
    graph.node[1].input[1] = 'x'
  onnx.save_model(model, source)
  receipts = []
  destination = tmp_path / 'fp32_right.onnx'
  with pytest.raises(ValueError, match='Invalid FP16 constant'):
    widen_graph(source, destination, on_constant=receipts.append)
  assert not destination.exists() and not destination.with_suffix('.bin').exists()
  assert not receipts[0]['permitted_special_constant']
  assert not receipts[0]['consumer_path']['accepted']


def test_preflight_reports_all_inline_special_constants_before_writing(tmp_path):
  source = cast_mask_graph(tmp_path)
  model = onnx.load(source)
  model.graph.initializer.extend([numpy_helper.from_array(np.array(np.nan, np.float16), 'bad_nan'),
                                  numpy_helper.from_array(np.array(np.inf, np.float16), 'bad_inf')])
  onnx.save_model(model, source)
  receipts = []
  destination = tmp_path / 'fp32_right.onnx'
  with pytest.raises(ValueError, match='Invalid FP16 constant: bad_nan'):
    widen_graph(source, destination, on_constant=receipts.append)
  assert [(r['name'], r['permitted_special_constant']) for r in receipts] == [
    ('val_857', True), ('bad_nan', False), ('bad_inf', False)]
  assert not destination.exists() and not destination.with_suffix('.bin').exists()


def test_external_nonfinite_weight_still_rejected(tmp_path):
  make_graph(tmp_path)
  (tmp_path / 'weights.bin').write_bytes(b'prefix' + np.array([-np.inf, 1], np.float16).tobytes())
  with pytest.raises(ValueError, match='Nonfinite FP16 weights'):
    widen_graph(tmp_path / 'left.onnx', tmp_path / 'fp32_left.onnx')
