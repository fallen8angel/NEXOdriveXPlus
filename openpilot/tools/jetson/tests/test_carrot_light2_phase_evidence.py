import pytest

from openpilot.tools.jetson.carrot_light2_phase_evidence import analyze, MODEL_SHA


def fixture():
  m = {'name': 'phase-a', 'parent': 'build', 'observed_monotonic': 100.0}
  r = {'candidate': 'light-speed-2', 'model_sha256': MODEL_SHA, 'cache_mode': 'native-cold512',
       'production_activation_allowed': False, 'stop_reason': 'host_memory_guard', 'trt_subphase_history': [m]}
  def row(t, available, rss, phase='trt_build', observed=True, last=m):
    return {'elapsed_wall_unix': t, 'phase': phase, 'last_sampled_trt_subphase': last,
            'MemAvailable_bytes': available, 'builder_rss_bytes': rss, 'builder_rss_observed': observed}
  rows = [row(1000, 500, 100), row(1001, 300, 200), row(1002, 250, 500, observed=False),
          row(1003, 200, 300, last={}), row(1004, 210, 300),
          row(1005, 100, 400, phase='cleanup')]
  t = {'schema_version': 1, 'scope': 'read_only_shared_RAM_samples_not_cuda_peak',
       'cuda_memory_peak_verified': False, 'samples': rows, 'samples_taken': 30}
  return r, t


def test_subphase_markers_and_memory_are_observations():
  r, t = fixture()
  out = analyze('native-cold512-140', r, t)
  assert out['history_truncated'] is True
  assert out['build_samples'] == 5
  assert out['unmarked_build_samples'] == 1
  assert len(out['intervals']) == 2
  assert out['intervals'][0]['memory']['builder_rss_bytes'] == {'samples': 2, 'minimum': 100, 'maximum': 200, 'endpoint_delta': None}
  assert out['lowest_observed_available_bytes'] == 210
  assert not out['active_subphase_verified']
  assert not out['memory_components_additive']
  assert not out['gpu_build_authorized']


def test_missing_history_does_not_attribute():
  r, t = fixture()
  r['trt_subphase_history'] = []
  out = analyze('native-cold512-140', r, t)
  assert out['unmatched_marker_samples'] == 4
  assert out['intervals'] == []
  assert out['lowest_observed_available_bytes'] is None


def test_reversed_sample_time_rejected():
  r, t = fixture()
  t['samples'].reverse()
  with pytest.raises(ValueError, match='wall'):
    analyze('native-cold512-140', r, t)
