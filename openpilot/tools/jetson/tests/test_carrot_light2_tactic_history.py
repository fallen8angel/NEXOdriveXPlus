import pytest

from openpilot.tools.jetson import carrot_light2_native_evidence as evidence
from openpilot.tools.jetson.carrot_light2_phase_evidence import analyze


def sample():
  marker = {'name': 'Measuring tactic time', 'parent': 'Evaluating tactic times', 'observed_monotonic': 100.0}
  r = {'candidate': 'light-speed-2', 'model_sha256': evidence.MODEL_SHA, 'cache_mode': 'workspace',
       'production_activation_allowed': False, 'stop_reason': 'host_memory_guard', 'trt_subphase_history': []}
  def row(i, m, available, rss):
    return {'phase': 'trt_build', 'elapsed_wall_unix': 1000+i,
            'last_sampled_trt_subphase': m, 'MemAvailable_bytes': available,
            'builder_rss_observed': True, 'builder_rss_bytes': rss}
  rows = [row(1, marker, 600, 100),
          row(2, {**marker, 'observed_monotonic': 101}, 400, 300),
          row(3, {}, 300, 400),
          row(4, marker, 200, 500)]
  t = {'schema_version': 1, 'scope': 'read_only_shared_RAM_samples_not_cuda_peak',
       'cuda_memory_peak_verified': False, 'samples': rows, 'samples_taken': len(rows)}
  return r, t


def test_legacy_unmatched_markers_remain_separate_from_history_corroborated():
  r, t = sample()
  out = analyze('workspace-140', r, t)
  assert out['unmatched_marker_samples'] == 3
  assert out['lowest_observed_interval'] is None
  assert out['intervals'] == []
  assert out['history_corroborated_marker_runs']['runs'] == []
  runs = out['embedded_marker_only']['runs']
  assert len(runs) == 2
  assert runs[0]['samples'] == 1
  assert runs[1]['samples'] == 2
  assert runs[1]['memory']['MemAvailable_bytes']['endpoint_delta'] == -200
  assert runs[1]['memory']['builder_rss_bytes']['endpoint_delta'] == 200
  assert out['embedded_marker_only']['active_phase_verified'] is False
  assert not out['allocation_cause_confirmed']
  assert not out['production_activation_allowed']


def test_corroborated_runs_do_not_bridge_unmatched_markers():
  r, t = sample()
  r['trt_subphase_history'] = [t['samples'][0]['last_sampled_trt_subphase']]
  out = analyze('workspace-140', r, t)
  assert len(out['history_corroborated_marker_runs']['runs']) == 2
  assert out['unmatched_marker_samples'] == 1


def test_legacy_tactic_request_fields_not_effective_configuration():
  r, _ = sample()
  r.update(cache_mode=None, requested_frames=3, tactic_dram_mib=128, optimization_level=0)
  out = evidence.summarize('3-tactic128', r)
  assert out['reported_tactic_dram_mib'] == 128
  assert out['reported_optimization_level'] == 0
  assert out['builder_checkpoint_tactic_dram_mib'] is None
  assert not out['effective_tactic_dram_verified']
  assert not out['profile_comparison_is_controlled_experiment']
  with pytest.raises(ValueError, match='Legacy'):
    evidence.summarize('3', r)
  with pytest.raises(ValueError):
    evidence.summarize('parser-memory', r)


def test_parser_receipt_not_mistaken_for_tactic256_build():
  r, _ = sample()
  r.update(cache_mode=None, requested_frames=3, tactic_dram_mib=256,
           optimization_level=0, parser_memory={'state': 'parser_memory_probe_complete'})
  with pytest.raises(ValueError, match='Parser-only'):
    evidence.summarize('parser-memory', r)
  with pytest.raises(ValueError, match='Parser-only'):
    evidence.summarize('3', r)
