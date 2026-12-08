import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_observer as observer
from openpilot.tools.jetson.carrot_external_catalog import candidate
from openpilot.tools.jetson.carrot_external_environment import runtime_source_comparison


def test_paired_summary_is_raw_not_renderable():
  _, spec = candidate('light-speed-2')
  cpu = np.zeros((1, 18452), dtype=np.float32)
  gpu = cpu.copy()
  gpu[0, 1907] = 0.004
  gpu[0, 0] = 0.01
  result = observer.paired_summary(cpu, gpu, spec)
  assert result['sections']['lead']['raw_elements'] == 144
  assert result['sections']['lead']['outside_tolerance'] == 0
  assert result['sections']['lane_lines']['outside_tolerance'] == 1
  assert result['sections']['plan']['max_abs_difference'] == 0
  assert result['traffic_lights_detected'] is None
  assert not result['renderable_objects']
  for key in ('projected_to_hud', 'physical_hud_verified', 'vehicle_control_allowed',
              'production_activation_allowed', 'camera_geometry_verified', 'navigation_input_supported'):
    assert result[key] is False


@pytest.mark.parametrize('fault', ['model', 'shape', 'nonfinite', 'integer'])
def test_paired_summary_rejects_invalid_contract(fault):
  _, spec = candidate('light-speed-2')
  cpu = np.zeros((1, 18452), dtype=np.float32)
  gpu = cpu.copy()
  if fault == 'model':
    spec = {**spec, 'sha256': 'different'}
  elif fault == 'shape':
    gpu = gpu[:, :-1]
  elif fault == 'nonfinite':
    gpu[0, -1] = np.nan
  else:
    gpu = gpu.astype(np.int32)
  with pytest.raises(ValueError):
    observer.paired_summary(cpu, gpu, spec)


def test_runtime_sources_missing_do_not_authorize_gpu(tmp_path):
  result = runtime_source_comparison(tmp_path)
  assert all(row['matches'] is None for row in result['installed_sources'].values())
  assert result['cuda_graph_anchor_checked_in_existing_replay_code']
  assert result['device_state_reuse_requires_separate_parity_validation']
  for key in ('cuda_graph_runtime_verified_here', 'device_state_runtime_verified_here',
              'paced_20hz_verified_here', 'physical_hud_verified_here', 'vehicle_control_allowed'):
    assert result[key] is False
