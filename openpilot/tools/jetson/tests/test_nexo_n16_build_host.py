import copy

from openpilot.tools.jetson.nexo_n16_build_host import GIB, compare, memory_evidence, report


def fingerprint(ram=8, available=7):
  return {'machine': 'aarch64', 'device_model': 'fixture', 'device_compatible': 'fixture-module',
          'kernel': '5.15.148-tegra', 'l4t': '36.4.7', 'libc': ['glibc', '2.35'],
          'cuda_version': '12.6.11', 'python_packages': {'tensorrt': '10.3.0'},
          'system_packages': {'nvidia-l4t-core': '36.4.7', 'libnvinfer10': '10.3.0',
                              'libnvonnxparsers10': '10.3.0', 'cuda-cudart-12-6': '12.6.68'},
          'memory': {'MemTotal_bytes': ram * GIB, 'MemAvailable_bytes': available * GIB}}


def history():
  return {'probe': {'memory_evidence_consistent': True, 'initial_memavailable_bytes': 7 * GIB,
                    'minimum_memavailable_bytes': GIB, 'observed_shared_memory_drop_bytes': 6 * GIB}}


def test_larger_matching_host_is_review_only():
  out = compare(fingerprint(), fingerprint(16, 14), history())
  assert out['status'] == 'candidate_for_further_offline_review_only'
  assert out['memory_evidence']['observed_drop_plus_existing_guard_bytes'] == 8 * GIB
  for key in ('gpu_engine_compatibility_verified', 'engine_transfer_approved',
              'automatic_build_allowed', 'production_activation_allowed'):
    assert out[key] is False
  assert out['memory_evidence']['required_ram_bytes_proven'] is False


def test_different_module_or_trt_and_missing_identity_never_pass():
  for key, value in [('device_compatible', 'other-module'), ('python_packages', {'tensorrt': '10.4.0'})]:
    candidate = fingerprint(16, 14)
    candidate[key] = value
    assert compare(fingerprint(), candidate, history())['status'] == 'different_environment_no_plan_transfer'
  candidate = fingerprint(16, 14)
  candidate['system_packages']['libnvinfer10'] = None
  assert compare(fingerprint(), candidate, history())['status'] == 'incomplete_environment_no_plan_transfer'


def test_memory_threshold_does_not_claim_fit():
  assert compare(fingerprint(), fingerprint(16, 8), history())['status'] == 'no_verified_additional_memory_headroom'
  assert compare(fingerprint(), fingerprint(16, 17), history())['candidate_above_historical_drop_plus_guard'] is None
  invalid = copy.deepcopy(history())
  invalid['probe']['observed_shared_memory_drop_bytes'] += 1
  assert memory_evidence(invalid)['observed_drop_plus_existing_guard_bytes'] is None
  invalid['probe']['memory_evidence_consistent'] = False
  assert memory_evidence(invalid)['largest_observed_available_memory_drop_bytes'] is None


def test_no_candidate_is_not_approval():
  result = report(target=fingerprint(), diagnostic={'vendor_reference_verified': True,
    'native_route_benchmark': {'whole_model_memory_history': history(),
                               'parser_memory_probe': {'heap_reclaim_observed': False}}})
  assert result['candidate'] is None
  assert result['vendor_reference_verified'] is True
  assert result['parser_heap_reclaim_observed'] is False
  assert result['upstream_success_host_identity_verified'] is False
  assert result['engine_transfer_approved'] is False
  assert result['automatic_build_allowed'] is False
