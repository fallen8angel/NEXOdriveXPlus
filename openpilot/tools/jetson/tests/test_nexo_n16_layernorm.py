import json
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip('numpy')
onnx = pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from onnx import TensorProto as T, helper as h
from openpilot.tools.jetson import nexo_n16_layernorm as norm, nexo_n16_split_gpu as split
from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
from openpilot.tools.jetson.nexo_n16_gpu_trace import trace_cpu
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import save_arrays, synthetic_feeds
from openpilot.tools.jetson.tests.test_nexo_n16_gpu_trace import external_conv_model


def test_reference_channel_affine_population_and_epsilon():
  x = np.array([[[[1, 3], [17, 17]]]], dtype=np.float16)
  scale = np.array([2, -4], np.float16)
  bias = np.array([5, -2], np.float16)
  np.testing.assert_allclose(norm.reference64(x, scale, bias, 3), [[[[4, -4], [5, -2]]]], rtol=0, atol=1e-12)
  with pytest.raises(ValueError):
    norm.reference64(x, scale, bias, float('nan'))


def test_shared_inputs_propagation_and_local_precision(tmp_path, monkeypatch):
  external_conv_model(tmp_path)
  path = tmp_path / 'left.onnx'
  model = onnx.load(path, load_external_data=False)
  g = model.graph
  g.node.extend([h.make_node('Transpose', ['stem'], ['nhwc'], perm=[0, 2, 3, 1]),
                 h.make_node('LayerNormalization', ['nhwc', 'scale', 'beta'], ['first_norm'],
                             name='node_layer_norm', epsilon=0.002, axis=-1, stash_type=T.FLOAT)])
  g.value_info.extend(h.make_tensor_value_info(n, T.FLOAT16, [1, 2, 2, 3]) for n in ('nhwc', 'first_norm'))
  for name, vals in [('scale', [1, -2, 0.5]), ('beta', [0.3, 1, 2])]:
    g.initializer.append(onnx.numpy_helper.from_array(np.array(vals, dtype=np.float16), name=name))
  onnx.save(model, path)
  before = path.read_bytes(), (tmp_path / 'weights.bin').read_bytes()
  original = cpu_session(path)
  boundary = original.run(['stem'], synthetic_feeds(original.get_inputs(), 0))[0]
  save_arrays(tmp_path / 'first-boundary.npz', {'stem': boundary})
  assert trace_cpu(tmp_path, ['layernorm-isolated'], False)['boundary_errors'] == {'stem': 0}
  cpu = norm.prepare_layernorm(tmp_path)
  assert cpu['isolated_cpu_vs_original']['max_abs_error'] == 0
  assert cpu['production_activation_allowed'] is False
  assert cpu['cases']['observed_conv']['norm32']['passed']
  (tmp_path / 'trace_original-result.json').write_text(json.dumps({'isolated_norm_cpu': cpu}))
  for side in ('conv16', 'convmixed', *norm.NORM_SIDES):
    plan = tmp_path / (side + '.plan')
    plan.write_bytes(side.encode())
    (tmp_path / ('build_' + side + '-result.json')).write_text(json.dumps({'bytes': plan.stat().st_size, 'sha256': split.digest(plan)}))
  closed = []
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt.engine',
                      SimpleNamespace(TrtEngine=lambda p: SimpleNamespace(close=lambda: closed.append(p))))
  class EmulatedGPU:
    def __init__(self, engine, path):
      self.session = cpu_session(path)
      self.native = path.stem == 'conv16'
    def run(self, names, feeds):
      output = self.session.run(names, feeds)
      if names == ['conv_output']:
        output[0][0, 1] += np.float16(0.5 if self.native else 0.25)  # known upstream error only
      return output
  monkeypatch.setattr(split, 'GpuSession', EmulatedGPU)
  handoff = norm.measure_gpu_handoff(tmp_path)
  assert handoff['gpu_conv_vs_observed_cpu']['max_abs_error'] == 0.25
  assert handoff['propagated_delta_fp64']['outside_tolerance'] > 0
  receipt = tmp_path / 'gpu_norm_handoff-result.json'
  receipt.write_text(json.dumps(handoff))
  native = norm.measure_gpu_handoff(tmp_path, native=True)
  assert native['conv_precision'] == 'conv16'
  assert native['input_sha256'] != handoff['input_sha256']
  native_receipt = tmp_path / 'gpu_norm_handoff_native-result.json'
  native_receipt.write_text(json.dumps(native))
  for side in norm.NORM_SIDES:
    gpu = norm.replay_layernorm(tmp_path, side)
    assert not gpu['production_activation_allowed']
    assert set(gpu['cases']) == {*norm.CASES, 'gpu_conv', 'gpu_conv_native'}
    assert gpu['mixed_vs_native_conv_chain']['max_abs_error'] > 0
    for case in ('gpu_conv', 'gpu_conv_native'):
      assert gpu['cases'][case]['chain_vs_original_cpu']['dtype'] == 'float16'
      assert gpu['cases'][case]['chain_vs_ideal_rounded']['elements'] == 12
    assert all(row['gpu_vs_cpu']['max_abs_error'] == 0 for row in gpu['cases'].values())
  assert len(closed) == 5
  native_receipt.write_text(json.dumps({**native, 'conv_precision': 'convmixed'}))
  with pytest.raises(ValueError, match='precision receipt'):
    norm.replay_layernorm(tmp_path, 'norm32')
  native_receipt.write_text(json.dumps(native))
  receipt.write_text(json.dumps({**handoff, 'input_sha256': 'bad'}))
  with pytest.raises(ValueError, match='input identity'):
    norm.replay_layernorm(tmp_path, 'norm32')
  (tmp_path / 'norm16.plan').write_bytes(b'corrupt')
  with pytest.raises(ValueError, match='engine identity'):
    norm.replay_layernorm(tmp_path, 'norm16')
  assert before == (path.read_bytes(), (tmp_path / 'weights.bin').read_bytes())
  g.node[-2].attribute[0].ints[:] = [0, 1, 2, 3]
  with pytest.raises(ValueError, match='layout'):
    norm.norm_path(g)
