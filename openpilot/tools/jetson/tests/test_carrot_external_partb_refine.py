"""Regression coverage for bounded offline refinement, not physical-device validation."""
import pytest

from openpilot.tools.jetson import carrot_external_partb_refine as refine


def test_single_probe_uses_original_node_index_and_bounded_port():
  from onnx import helper, TensorProto
  def port(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1])
  graph = helper.make_graph([
    helper.make_node('Mul', ['x', 'x'], ['a']),
    helper.make_node('Add', ['a', 'x'], ['y']),
  ], 'probe', [port('x')], [port('y')], value_info=[port('a')])
  row = refine.select_port(graph, 344, 344)
  assert row['index'] == 344
  assert row['port']['name'] == 'a'
  assert row['bytes'] == 2
  assert row['promotion_candidate'] is True
  assert refine.select_port(graph, 345, 344) is None
  assert refine.select_port(graph, 343, 344) is None


def test_only_exact_controls_can_select_promotion():
  base = {'cut': 340, 'state': 'measured', 'eligible_promotion': True}
  rows = [{**base, 'index': 344, 'controls_exact': False},
          {**base, 'index': 345, 'controls_exact': True},
          {**base, 'index': 346, 'controls_exact': True}]
  assert refine.choose_promotion(rows, 340)['index'] == 345
  assert refine.choose_promotion(rows[:1], 340) is None
  assert refine.choose_promotion(rows, 426) is None
  assert not refine.exact({})
  assert not refine.exact({'x': {'max_abs_error': 0.001, 'outside_tolerance': 0}})


def test_profile_counts_only_executed_cpu_casts_and_never_proves_insertion():
  cast = {'cat': 'Node', 'name': 'InsertedPrecisionFreeCast_a_kernel_time',
          'args': {'provider': 'CPUExecutionProvider', 'op_name': 'Cast'}}
  other = {'cat': 'Node', 'name': 'MatMul_kernel_time',
           'args': {'provider': 'CPUExecutionProvider', 'op_name': 'MatMul'}}
  result = refine.profile_rows([cast, other, {**cast, 'name': 'Cast_fence_before'},
                                {**cast, 'args': {'provider': 'CUDAExecutionProvider', 'op_name': 'Cast'}},
                                {'cat': 'Session', 'args': {}}])
  assert result['cast_count'] == 1
  assert result['kernel_counts'] == {'Cast': 1, 'MatMul': 1}
  assert result['cast_events'][0]['inserted_name_hint'] is True
  assert result['insertion_proven'] is False


def test_report_never_treats_cpu_match_as_build_admission():
  row = {'state': 'measured', 'same_input': {'outside_tolerance': 0},
         'recurrent': {'outside_tolerance': 0}}
  result = refine.report({'split_refine_replay_426': row})
  candidate = next(r for r in result['cuts'] if r['cut'] == 426)
  assert candidate['recurrent_outside'] == 0
  assert candidate['build_memory_measured'] is False
  assert result['root_cause_confirmed'] is False
  assert result['gpu_build_authorized'] is False
  assert result['production_activation_allowed'] is False


def test_refinement_admission_requires_reviewed_three_frame_profile():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode='split-refine')
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode='split-refine', external_tactic128=True)


def test_worker_runs_only_cpu_refinement_phases(tmp_path, monkeypatch):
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
        assert args[7] == 'split-refine'

    def start(self):
      roles.append(self.role)

    def join(self):
      save_json(tmp_path / (self.role + '.json'), {'state': 'not_tested'})

  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  runner.worker(tmp_path, tmp_path, tmp_path, 3, 256, 'split-refine')
  result = read_report(tmp_path / 'result.json')
  assert result['state'] == 'external_split_refinement_complete', result.get('error')
  assert result['engine_build_attempted'] is False
  assert result['gpu_inference_verified'] is False
  assert result['refine_attribution']['gpu_build_authorized'] is False
  assert not any('gpu' in role or 'build' in role for role in roles)
  assert roles.index('split_refine_baseline_340_right') < roles.index('split_refine_probe_340_344')
  assert roles.index('split_refine_replay_426') < roles.index('split_refine_anchor_426')
  assert roles[-1] == 'split_refine_promote_replay_426'
