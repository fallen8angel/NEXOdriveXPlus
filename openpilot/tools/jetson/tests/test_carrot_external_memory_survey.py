"""Research-only graph survey and CLI guard regressions."""
from types import SimpleNamespace
import pytest

from openpilot.tools.jetson.carrot_external_partition_survey import survey_graph


def test_graph_survey_counts_shared_weights_and_crossing_tensors():
  import onnx
  from onnx import helper, TensorProto
  weight = helper.make_tensor('w', TensorProto.FLOAT, [1], [2.0])
  graph = helper.make_graph([
    helper.make_node('Add', ['x', 'w'], ['a']),
    helper.make_node('Add', ['a', 'w'], ['y']),
  ], 'two', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])], [weight])
  result = survey_graph(graph)
  assert result['state'] == 'topological_survey_complete'
  assert result['runtime_memory_estimated'] is False
  assert result['partition_build_verified'] is False
  cut, = result['candidate_cuts']
  assert cut['crossing_tensor_count'] == 1
  assert cut['shared_weight_serialized_bytes'] == weight.ByteSize()
  assert cut['left_weight_serialized_bytes'] == cut['right_weight_serialized_bytes']


def test_heap_trim_profile_rejects_wrong_frame_count_before_device_access():
  from openpilot.tools.jetson.nexo_n16_trt_trial import trial
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=140, external_cache_mode='heap-trim')
  with pytest.raises(ValueError, match='isolated reviewed frame count'):
    trial(lambda: pytest.fail('device access'), external_frames=3, external_cache_mode='heap-trim', external_tactic128=True)


def test_phase_history_is_bounded_and_does_not_read_cuda(tmp_path, monkeypatch):
  from openpilot.tools.jetson import carrot_external_trial as candidate
  clock = iter(range(200))
  monkeypatch.setattr(candidate.time, 'monotonic', lambda: next(clock))
  class Base:
    def phase_start(self, *args):
      pass
  vendor = SimpleNamespace(_Monitor=Base)
  candidate.enable_phase_observation(vendor, tmp_path)
  monitor = vendor._Monitor()
  for i in range(150):
    monitor.phase_start(str(i), 'build', 1)
  rows = candidate.read_report(tmp_path / 'trt-subphase-history.json')['events']
  assert len(rows) == 128
  assert rows[-1]['name'] == '149'
