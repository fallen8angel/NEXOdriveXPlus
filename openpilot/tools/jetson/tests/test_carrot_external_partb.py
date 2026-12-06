"""Small-model tests for offline Part B diagnostics."""
import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_partb as partb


def graph_fixture():
  from onnx import helper, TensorProto
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1])
  graph = helper.make_graph([
    helper.make_node('Identity', ['x'], ['a']),
    helper.make_node('Add', ['a', 'w'], ['b']),
    helper.make_node('Mul', ['b', 'w'], ['c']),
    helper.make_node('Identity', ['c'], ['y']),
  ], 'probe', [port('x')], [port('y')],
    [helper.make_tensor('w', TensorProto.FLOAT16, [1], [2.0])],
    value_info=[port('a'), port('b'), port('c')])
  return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])


def test_bounded_inventory_respects_cut_and_public_outputs():
  plan = partb.inventory(graph_fixture().graph, 1)
  assert plan['node_count'] == 3
  assert plan['op_counts'] == {'Add': 1, 'Mul': 1, 'Identity': 1}
  assert [row['port']['name'] for row in plan['probes']] == ['b', 'c']
  assert plan['probe_bytes'] == 4
  assert plan['exhaustive_trace'] is False


def test_promotion_keeps_weight_and_public_contract():
  import onnx
  model = graph_fixture()
  before = model.graph.initializer[0].SerializeToString()
  inputs = [v.SerializeToString() for v in model.graph.input]
  outputs = [v.SerializeToString() for v in model.graph.output]
  row = partb.inventory(model.graph, 1)['probes'][0]
  proof = partb.promote_node(model, 1, row)
  onnx.checker.check_model(model)
  assert proof['weights_changed'] is False
  assert model.graph.initializer[0].SerializeToString() == before
  assert [v.SerializeToString() for v in model.graph.input] == inputs
  assert [v.SerializeToString() for v in model.graph.output] == outputs
  assert [n.op_type for n in model.graph.node] == ['Identity', 'Cast', 'Cast', 'Add', 'Cast', 'Mul', 'Identity']


def test_promotion_refuses_unreviewed_types():
  from onnx import TensorProto
  model = graph_fixture()
  row = partb.inventory(model.graph, 1)['probes'][0]
  model.graph.initializer[0].data_type = TensorProto.FLOAT
  with pytest.raises(ValueError, match='homogeneous'):
    partb.promote_node(model, 1, row)


@pytest.mark.parametrize('control', [True, False])
def test_trace_requires_exact_instrumentation_controls(tmp_path, control):
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import save_arrays
  plan = partb.inventory(graph_fixture().graph, 1)
  save_json(tmp_path / 'split_partb_model_whole.json', {'inventory': plan})
  for side in ('whole', 'right'):
    save_json(tmp_path / ('split_partb_trace_' + side + '.json'), {'control_exact': control})
  save_arrays(tmp_path / 'partb-trace-whole.npz', {'b': np.array([1], np.float16), 'c': np.array([2], np.float16)})
  save_arrays(tmp_path / 'partb-trace-right.npz', {'b': np.array([1.125], np.float16), 'c': np.array([2], np.float16)})
  result = partb.compare_trace(tmp_path)
  assert result['first_actual_divergent_node_confirmed'] is False
  assert result['gpu_build_authorized'] is False
  assert bool(result['promotion_candidate']) is control
  assert bool(result['first_sampled_outside']) is control


def test_partb_requires_three_frames_and_no_tactic_override():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode='split-partb')
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode='split-partb', external_tactic128=True)


def test_partb_worker_only_runs_cpu_phases(tmp_path, monkeypatch):
  from types import SimpleNamespace
  from openpilot.tools.jetson import carrot_external_trial as runner
  from openpilot.tools.jetson import nexo_n16_trt_trial as trial
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
  for fn in ('setsid', 'nice'):
    monkeypatch.setattr(runner.os, fn, lambda *_: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(runner, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  roles = []
  class Job:
    pid = 1000
    exitcode = 0

    def __init__(self, target, args):
      self.role = args[0]
      assert args[5] == 3
      if self.role == 'cpu_reference':
        assert args[7] == 'split-partb'

    def start(self):
      roles.append(self.role)

    def join(self):
      save_json(tmp_path / (self.role + '.json'), {'tested': False})

  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'split-partb')
  result = read_report(tmp_path / 'result.json')
  assert result['state'] == 'external_partb_diagnosis_complete', result.get('error')
  assert roles == ['cpu_reference', 'onnx_prepatch', 'split_contract', 'split_extract_left', 'split_extract_right',
                   'split_diag_patched', 'split_diag_anchor_model', 'split_diag_anchor', 'split_diag_native',
                   'split_partb_model_whole', 'split_partb_trace_whole', 'split_partb_model_right',
                   'split_partb_trace_right', 'split_partb_compare', 'split_partb_promote_model', 'split_partb_promote_replay',
                   'split_partb_alt_left', 'split_partb_alt_right', 'split_partb_alt_replay']
  assert result['engine_build_attempted'] is False
  assert result['gpu_inference_verified'] is False
  assert result['partb_attribution']['gpu_build_authorized'] is False


def test_alternative_receipt_does_not_authorize_gpu():
  result = partb.report({}, {}, alternative={'cut': 426, 'same_input': {'outside_tolerance': 4},
                                           'recurrent': {'outside_tolerance': 8}})
  assert result['alternative_cut'] == 426
  assert result['alternative_recurrent_outside'] == 8
  assert result['gpu_build_authorized'] is False
