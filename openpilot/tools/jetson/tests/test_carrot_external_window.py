"""Offline research regression tests; no GPU, vehicle or network access."""
import pytest

from openpilot.tools.jetson import carrot_external_window as window


def test_region_promotes_connected_arithmetic_and_keeps_public_ports():
  import onnx
  from onnx import helper, TensorProto
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 1, 2, 2])
  graph = helper.make_graph([
    helper.make_node('Add', ['x', 'x'], ['a']),
    helper.make_node('Conv', ['a', 'w'], ['b']),
    helper.make_node('Transpose', ['b'], ['y'], perm=[0, 1, 2, 3]),
  ], 'region', [port('x')], [port('y')],
    [helper.make_tensor('w', TensorProto.FLOAT16, [1, 1, 1, 1], [1.0])],
    value_info=[port('a'), port('b')])
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
  before = model.graph.initializer[0].SerializeToString()
  public = [v.SerializeToString() for v in (*model.graph.input, *model.graph.output)]
  proof = window.promote_region(model, ('Add', 'Conv', 'Transpose'))
  onnx.checker.check_model(model)
  assert proof['external_casts'] == 2
  assert proof['output_casts'] == 1
  assert [n.op_type for n in model.graph.node] == ['Cast', 'Cast', 'Add', 'Conv', 'Transpose', 'Cast']
  assert model.graph.initializer[0].SerializeToString() == before
  assert [v.SerializeToString() for v in (*model.graph.input, *model.graph.output)] == public


def test_region_refuses_unreviewed_ops():
  from onnx import helper, TensorProto
  graph = helper.make_graph([helper.make_node('Identity', ['x'], ['y'])], 'unreviewed',
    [helper.make_tensor_value_info('x', TensorProto.FLOAT16, [1])],
    [helper.make_tensor_value_info('y', TensorProto.FLOAT16, [1])])
  with pytest.raises(ValueError, match='identity differs'):
    window.promote_region(helper.make_model(graph), ('Conv', 'Transpose'))


def test_three_way_structure_keeps_direct_skip_edges():
  from onnx import helper, TensorProto
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1])
  graph = helper.make_graph([
    helper.make_node('Add', ['x', 'w'], ['a']),
    helper.make_node('Mul', ['a', 'w'], ['b']),
    helper.make_node('Add', ['a', 'b'], ['y']),
  ], 'survey', [port('x')], [port('y')],
    [helper.make_tensor('w', TensorProto.FLOAT16, [1], [1.0])], value_info=[port('a'), port('b')])
  row = window.three_way_structure(graph, 1, 2)
  assert row['cross_stage_edges'] == 3
  assert row['direct_first_to_third'] == 1
  assert row['cross_stage_bytes'] == 6
  assert row['weight_bytes'][0] == row['weight_bytes'][1] > 0
  assert row['engine_build_memory_measured'] is False


def test_cast_origin_is_hint_not_proof():
  from openpilot.tools.jetson.carrot_external_partb_refine import profile_rows
  events = [{'cat': 'Node', 'name': name + '_kernel_time',
             'args': {'provider': 'CPUExecutionProvider', 'op_name': 'Cast'}}
            for name in ('Cast_1', 'InsertedCast_2', 'OtherCast')]
  row = profile_rows(events, {'Cast_1'})
  assert row['origin_hint_counts'] == {'declared_name_match': 1, 'inserted_name_hint': 1, 'unmatched': 1}
  assert row['insertion_proven'] is False


def test_window_rank_is_research_only():
  status = {}
  for cut, errors in ((427, 8), (429, 0)):
    status[f'split_refine_replay_{cut}'] = {'state': 'measured', 'same_input': {'outside_tolerance': errors},
                                             'recurrent': {'outside_tolerance': errors}}
    for side in ('left', 'right'):
      status[f'split_refine_cut_{cut}_{side}'] = {'weight_serialized_bytes': 123}
  row = window.report(status)
  assert row['best_measured_cpu_candidate']['cut'] == 429
  assert row['gpu_build_authorized'] is False
  assert row['production_activation_allowed'] is False


def test_window_admission_requires_three_frames():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode='split-window')
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode='split-window', external_tactic128=True)


def test_window_worker_is_cpu_only(tmp_path, monkeypatch):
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
        assert args[7] == 'split-window'

    def start(self):
      roles.append(self.role)

    def join(self):
      save_json(tmp_path / (self.role + '.json'), {'state': 'not_tested'})

  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'split-window')
  result = read_report(tmp_path / 'result.json')
  assert result['state'] == 'external_split_window_complete', result.get('error')
  assert not any('gpu' in role or 'build' in role for role in roles)
  assert result['engine_build_attempted'] is False
  assert result['window_attribution']['gpu_build_authorized'] is False
  assert all(f'split_refine_replay_{i}' in roles for i in range(426, 436))
  assert roles.index('split_refine_anchor_427') < roles.index('split_refine_probe_427_427')
  assert roles[-1] == 'split_refine_replay_435'
