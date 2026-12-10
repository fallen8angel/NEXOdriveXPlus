import json

import pytest

from openpilot.tools.jetson import carrot_light2_native_evidence as e


def receipt():
  before = {'MemAvailable_bytes': 5000, 'VmRSS_bytes': 2000, 'RssAnon_bytes': 1500,
            'RssFile_bytes': 500, 'CmaFree_bytes': 200,
            'pss_checkpoint': {'available': True, 'Pss_bytes': 1800}}
  after = {**before, 'MemAvailable_bytes': 5100, 'VmRSS_bytes': 1900, 'RssAnon_bytes': 1400,
           'pss_checkpoint': {'available': False, 'Pss_bytes': 1600}}
  return {'candidate': 'light-speed-2', 'model_sha256': e.MODEL_SHA, 'cache_mode': None,
          'requested_frames': 0, 'parser_only': True, 'workspace_mib': None,
          'tactic_dram_mib': None, 'optimization_level': None,
          'engine_build_attempted': False, 'gpu_inference_verified': False,
          'gpu_parity_verified': False, 'production_activation_allowed': False,
          'state': 'external_parser_memory_complete', 'phase': 'parser_memory_complete',
          'parser_memory': {'state': 'parser_memory_probe_complete', 'phase': 'parser_memory_probe_complete',
                            'parser_layers': 123, 'engine_build_attempted': False,
                            'gpu_inference_verified': False, 'gpu_parity_verified': False,
                            'production_activation_allowed': False, 'production_engine_published': False,
                            'vehicle_control_enabled': False,
                            'parser_memory_trim': {'before': before, 'after': after,
                                                   'malloc_trim_return': 1, 'rss_reduction_bytes': 100,
                                                   'memavailable_change_bytes': 100, 'live_weights_modified': False}},
          'builder_checkpoints': [{'phase': 'tensorrt_parser_memory_parse',
                                   'MemAvailable_bytes': 7000, 'VmRSS_bytes': 200},
                                  {'phase': 'tensorrt_parser_memory_trim', **before}]}


def test_real_supervisor_contract_zero_frames(tmp_path):
  path = tmp_path / 'nexo-carrot-light-speed-2-parser-memory-result.json'
  path.write_text(json.dumps(receipt()))
  original = path.read_bytes()
  data = e.audit(tmp_path)
  row = data['profiles']['parser-memory']
  assert row['status'] == 'observed'
  assert row['requested_frames'] == 0
  assert row['parser_only_receipt_observed']
  p = row['parser_measurements']
  assert p['parser_layers'] == 123
  assert p['parse_checkpoint_change']['endpoint_delta_bytes']['VmRSS_bytes'] == 1800
  assert p['parse_checkpoint_change']['endpoint_delta_bytes']['MemAvailable_bytes'] == -2000
  assert p['heap_trim']['endpoint_delta_bytes']['VmRSS_bytes'] == -100
  assert p['heap_trim']['endpoint_delta_bytes']['Pss_bytes'] is None
  assert p['heap_trim']['reported_deltas_match']
  assert not p['heap_trim']['full_build_memory_savings_proven']
  assert not data['gpu_build_authorized']
  assert not data['production_activation_allowed']
  assert path.read_bytes() == original


@pytest.mark.parametrize('key,value', [
  ('requested_frames', False), ('requested_frames', 3), ('parser_only', False),
  ('tactic_dram_mib', 256), ('engine_build_attempted', True), ('gpu_parity_verified', True),
  ('trt_build', {'bytes': 1}), ('state', 'failed'),
])
def test_conflicting_parser_contract_rejected(key, value):
  r = receipt()
  r[key] = value
  with pytest.raises(ValueError, match='Parser-only|completed no-build'):
    e.summarize('parser-memory', r)


def test_missing_no_build_flag_rejected():
  r = receipt()
  del r['parser_memory']['engine_build_attempted']
  with pytest.raises(ValueError, match='completed no-build'):
    e.summarize('parser-memory', r)


def test_parse_checkpoints_must_be_unique_and_ordered():
  r = receipt()
  r['builder_checkpoints'].reverse()
  assert e.summarize('parser-memory', r)['parser_measurements']['parse_checkpoint_change'] is None
  r['builder_checkpoints'].reverse()
  r['builder_checkpoints'].append(r['builder_checkpoints'][0])
  assert e.summarize('parser-memory', r)['parser_measurements']['parse_checkpoint_change'] is None


def test_trim_recomputes_deltas_and_reports_conflict():
  r = receipt()
  trim = r['parser_memory']['parser_memory_trim']
  trim['rss_reduction_bytes'] = 999
  trim['after']['RssAnon_bytes'] = False
  p = e.summarize('parser-memory', r)['parser_measurements']['heap_trim']
  assert not p['reported_deltas_match']
  assert p['endpoint_delta_bytes']['RssAnon_bytes'] is None
  assert not p['allocation_cause_confirmed']


def test_existing_heap_trim_build_uses_same_observation_schema():
  r = receipt()
  r.update(cache_mode='heap-trim', requested_frames=3, parser_only=False,
           tactic_dram_mib=256, optimization_level=0, workspace_mib=256, state='failed')
  r['heap_trim'] = r.pop('parser_memory')['parser_memory_trim']
  row = e.summarize('3-heap-trim', r)
  assert row['parser_measurements'] is None
  assert row['build_heap_trim_measurements']['reported_deltas_match']
  assert not row['build_heap_trim_measurements']['full_build_memory_savings_proven']
