"""Regression tests for private CPU three-stage research."""
import pytest
from openpilot.tools.jetson import carrot_external_three_stage as three


def fixture_model():
  # Opset 17 requires IR 8; avoid inheriting the installed ONNX package's newer IR.
  from onnx import helper, TensorProto
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])
  return helper.make_model(helper.make_graph([
    helper.make_node('Add', ['x', 'w'], ['a']),
    helper.make_node('Mul', ['a', 'w'], ['b']),
    helper.make_node('Add', ['a', 'b'], ['y']),
  ], 'three_stage', [port('x')], [port('y')],
    [helper.make_tensor('w', TensorProto.FLOAT, [1], [2.0])],
    value_info=[port('a'), port('b')]), opset_imports=[helper.make_opsetid('', 17)], ir_version=8)


def test_contract_preserves_direct_skip_and_prunes_only_unused_weights():
  import onnx
  model = fixture_model()
  plan = three.derive_contract(model.graph, (1, 2))
  assert plan['edges'] == [[0, 1, 'a'], [0, 2, 'a'], [1, 2, 'b']]
  assert plan['edge_bytes'] == 12
  assert plan['public_outputs'] == ['y']
  for part in plan['stages']:
    child = fixture_model()
    three.prune(child, part)
    onnx.checker.check_model(child)
    assert len(child.graph.node) == 1
    assert [v.name for v in child.graph.input] == [v['name'] for v in part['inputs']]
    assert [v.name for v in child.graph.output] == [v['name'] for v in part['outputs']]
  assert plan['stages'][0]['weight_bytes'] == plan['stages'][1]['weight_bytes'] > 0
  assert plan['stages'][2]['weight_bytes'] == 0


def test_three_replay_and_anchor_locality():
  import numpy as np
  from types import SimpleNamespace
  from openpilot.tools.jetson.nexo_n16_cpu_precision import cpu_session
  plan = three.derive_contract(fixture_model().graph, (1, 2))
  sessions = []
  for part in plan['stages']:
    child = fixture_model()
    three.prune(child, part)
    sessions.append(cpu_session(child))
  ports = {key: [SimpleNamespace(name=name, shape=[1], type='tensor(float)')]
           for key, name in (('inputs', 'x'), ('outputs', 'y'))}
  adapter = three.ThreeReplay(sessions, ports, plan)
  x = np.array([3], dtype=np.float32)
  assert adapter.run(None, {'x': x})[0].tolist() == [15]
  anchor = {'a': np.array([5], dtype=np.float32), 'b': np.array([10], dtype=np.float32)}
  _, values = adapter.run_stages({'x': x}, anchor=anchor)
  assert values[2]['y'].tolist() == [15]
  with pytest.raises(ValueError, match='Invalid internal'):
    adapter.run_stages({'x': x}, anchor={**anchor, 'a': anchor['a'].astype(np.float16)})


def test_trace_summary_uses_trusted_sampled_results_only():
  rows = [{'index': 430, 'state': 'measured', 'controls_exact': False, 'metric': {'passed': False}},
          {'index': 431, 'state': 'measured', 'controls_exact': True, 'metric': {'passed': True}},
          {'index': 432, 'state': 'measured', 'controls_exact': True, 'metric': {'passed': False}}]
  result = three.trace_summary(rows)
  assert result['first_sampled_outside']['index'] == 432
  assert result['last_sampled_pass_before']['index'] == 431
  assert result['trusted_samples'] == 2
  assert result['root_cause_confirmed'] is False
  assert result['exhaustive_trace'] is False


def test_three_mode_requires_three_frames_and_never_builds():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode='split-three')
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode='split-three', external_tactic128=True)
  result = three.report({})
  assert result['gpu_build_authorized'] is False
  assert result['production_activation_allowed'] is False
  assert result['gpu_build_memory_measured'] is False


def test_three_worker_runs_cpu_phases_only(tmp_path, monkeypatch):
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
        assert args[7] == 'split-three'

    def start(self):
      roles.append(self.role)

    def join(self):
      save_json(tmp_path / (self.role + '.json'), {'state': 'not_tested'})

  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'split-three')
  result = read_report(tmp_path / 'result.json')
  assert result['state'] == 'external_split_three_complete', result.get('error')
  assert result['engine_build_attempted'] is False
  assert not any('gpu' in role or 'build' in role for role in roles)
  assert roles.index('split_three_anchor') < roles.index('split_three_replay')
  assert roles.index('split_refine_anchor_427') < roles.index('split_refine_probe_427_430')
  assert roles[-1] == f'split_refine_probe_427_{three.TRACE_INDICES[-1]}'
