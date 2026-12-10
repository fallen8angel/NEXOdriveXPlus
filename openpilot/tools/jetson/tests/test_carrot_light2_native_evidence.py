import json

import pytest

from openpilot.tools.jetson import carrot_light2_native_evidence as evidence


def receipt(mode='native-cold512'):
  return {
    'candidate': 'light-speed-2', 'model_sha256': evidence.MODEL_SHA,
    'cache_mode': mode, 'production_activation_allowed': False,
    'state': 'failed', 'phase': 'trt_build', 'stop_reason': 'host_memory_guard',
    'minimum_memory_available_bytes': evidence.RUNTIME_FLOOR - 1,
    'phase_handoffs': {'trt_build': {'before_spawn_available_bytes': evidence.START_MIN}},
    'builder_profile': {'workspace_bytes': 512 << 20},
    'cold_timing': {'initial_cache': 'empty', 'accepted': True, 'effective_workspace_bytes': 512 << 20},
    'phase_memory': {'trt_build': {'minimum_memavailable_bytes': evidence.RUNTIME_FLOOR - 1}},
  }


def path_for(directory, profile):
  return directory / f'nexo-carrot-light-speed-2-{profile}-result.json'


def test_historical_memory_stop_is_not_authorization(tmp_path):
  path = path_for(tmp_path, 'native-cold512-140')
  path.write_text(json.dumps(receipt()))
  before = path.read_bytes()
  result = evidence.audit(tmp_path)
  row = result['profiles']['native-cold512-140']
  assert row['status'] == 'observed'
  assert row['stop_reason'] == 'host_memory_guard'
  assert row['build_stage_start_reserve_met'] is True
  assert row['sampled_runtime_floor_met'] is False
  assert row['workspace_observed_bytes'] == 512 << 20
  assert row['cache_attachment_reported'] is True
  assert row['tactic_hits_verified'] is False
  assert not result['gpu_build_authorized']
  assert not result['production_activation_allowed']
  assert not result['seed_reuse_authorized']
  assert path.read_bytes() == before


def test_missing_is_not_a_failed_build(tmp_path):
  assert all(row == {'status': 'missing'} for row in evidence.audit(tmp_path)['profiles'].values())


@pytest.mark.parametrize('key,value', [
  ('model_sha256', 'other'), ('cache_mode', 'workspace'), ('production_activation_allowed', True),
])
def test_identity_and_scope_required(key, value):
  data = receipt()
  data[key] = value
  with pytest.raises(ValueError):
    evidence.summarize('native-cold512-140', data)


def test_unknown_workspace_not_inferred_from_mode():
  data = receipt('native')
  del data['builder_profile'], data['cold_timing'], data['phase_handoffs']
  data['workspace_mib'] = 'upstream_default'
  row = evidence.summarize('native-140', data)
  assert row['workspace_observed_bytes'] is None
  assert row['build_stage_start_reserve_met'] is None
  assert row['cache_attachment_reported'] is None


def test_workspace_disagreement_visible():
  data = receipt()
  data['cold_timing']['effective_workspace_bytes'] = 256 << 20
  assert evidence.summarize('native-cold512-140', data)['workspace_measurement_conflict']


def test_symlink_and_oversize_not_read(tmp_path):
  other = tmp_path / 'other'
  other.write_text(json.dumps(receipt()))
  path_for(tmp_path, 'native-cold512-140').symlink_to(other)
  path_for(tmp_path, 'native-140').write_bytes(b'x' * (evidence.MAX_RECEIPT_BYTES + 1))
  rows = evidence.audit(tmp_path)['profiles']
  assert rows['native-cold512-140']['status'] == 'unusable'
  assert rows['native-140']['status'] == 'unusable'


def test_bad_json_does_not_hide_other_receipt(tmp_path):
  path_for(tmp_path, 'native-140').write_text('{')
  path_for(tmp_path, 'native-cold512-140').write_text(json.dumps(receipt()))
  rows = evidence.audit(tmp_path)['profiles']
  assert rows['native-140']['status'] == 'unusable'
  assert rows['native-cold512-140']['status'] == 'observed'


def test_completed_cpu_trial_is_not_gpu_parity():
  data = receipt('split-three')
  data.update(state='external_split_three_complete', gpu_parity_verified=False,
              three_attribution={'two_stage': {'recurrent_match': False},
                                 'three_stage': {'recurrent_match': False}})
  row = evidence.summarize('split-three-3', data)
  assert row['two_stage_recurrent_match'] is False
  assert row['three_stage_recurrent_match'] is False
  assert not row['gpu_parity_reported']
  assert not row['production_activation_allowed']


def test_cache_stage_memory_and_cuda_versions_are_observations():
  data = receipt()
  data['builder_profile']['dependencies'] = {
    'memory': {'MemAvailable_bytes': 7167791104},
    'python_packages': {'cuda-bindings': '12.9.9'},
    'system_packages': {'cuda-cudart-12-6': '12.6.68-1'},
  }
  data['builder_profile']['runtime'] = {'cuda_runtime': 12090, 'cuda_driver': 12060}
  data['cold_timing'].update(before_attach={'MemAvailable_bytes': 5099429888, 'VmRSS_bytes': 2226589696},
                             after_attach={'MemAvailable_bytes': 5099089920})
  data['minimum_memory_available_bytes'] = 2118164480
  row = evidence.summarize('native-cold512-140', data)
  assert row['builder_environment_available_bytes'] == 7167791104
  assert row['cache_attach_available_delta_bytes'] == -339968
  assert row['after_attach_to_sampled_minimum_delta_bytes'] == -2980925440
  assert row['reported_runtime_cuda'] == 12090
  assert row['reported_driver_cuda'] == 12060
  assert row['reported_python_cuda_bindings'] == '12.9.9'
  assert not row['cuda_library_mismatch_confirmed']
  assert not row['peak_allocation_cause_confirmed']
