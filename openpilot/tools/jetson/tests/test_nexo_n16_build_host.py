import copy

from openpilot.tools.jetson.nexo_n16_build_host import GIB, compare, memory_evidence, report, target_headroom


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


def test_actual_8gb_headroom_is_historical_not_build_approval():
  target = fingerprint()
  target['memory'].update(MemTotal_bytes=7989960704, MemAvailable_bytes=7260889088,
                          SwapTotal_bytes=3994951680, SwapFree_bytes=3994951680)
  measured = {}
  for key, initial, minimum in (
      ('native_probe', 7262593024, 1508909056),
      ('low_memory_probe', 7263166464, 2121404416),
      ('reuse_prepatch', 7287844864, 2046328832),
      ('host_arena', 7276392448, 2087477248)):
    measured[key] = {'memory_evidence_consistent': True,
                     'initial_memavailable_bytes': initial,
                     'minimum_memavailable_bytes': minimum,
                     'observed_shared_memory_drop_bytes': initial - minimum}
  out = target_headroom(target, measured)
  assert out['verified_profile_count'] == 4
  assert out['status'] == 'below_or_equal_all_observed_thresholds'
  assert out['profiles']['native_probe']['current_shortfall_bytes'] == 640278528
  assert out['profiles']['native_probe']['total_ram_margin_bytes'] == 88793088
  assert out['profiles']['host_arena']['current_above_observed_threshold'] is False
  for key in ('cache_or_swap_counted_as_extra_ram', 'required_ram_bytes_proven',
              'build_memory_fit_proven', 'automatic_build_allowed', 'production_activation_allowed',
              'repeat_identical_build_recommended'):
    assert out[key] is False


def test_headroom_missing_invalid_and_exact_threshold_fail_closed():
  assert target_headroom(fingerprint(), {})['status'] == 'no_verified_memory_history'
  for available in (0, 9, True):
    target = fingerprint(8, available)
    if available is True:
      target['memory']['MemAvailable_bytes'] = True
    out = target_headroom(target, history())
    assert out['status'] == 'invalid_target_memory_sample'
    assert out['profiles']['probe']['current_margin_bytes'] is None
  out = target_headroom(fingerprint(8, 8), history())
  assert out['status'] == 'below_or_equal_all_observed_thresholds'
  assert out['profiles']['probe']['current_shortfall_bytes'] == 0
  assert out['profiles']['probe']['current_above_observed_threshold'] is False
  out = target_headroom(fingerprint(16, 14), history())
  assert out['status'] == 'above_all_observed_thresholds_not_build_fit'
  assert out['automatic_build_allowed'] is False


def test_candidate_without_total_ram_has_no_valid_available_margin():
  candidate = fingerprint(16, 14)
  del candidate['memory']['MemTotal_bytes']
  out = compare(fingerprint(), candidate, history())
  assert out['candidate_available_ram_bytes'] is None
  assert out['candidate_above_historical_drop_plus_guard'] is None
  assert out['automatic_build_allowed'] is False


def test_summary_and_fingerprint_cli(monkeypatch, capsys):
  import json
  import sys
  from openpilot.tools.jetson import nexo_n16_build_host as module

  monkeypatch.setattr(module, 'host_fingerprint', fingerprint)
  def no_audit():
    raise AssertionError('fingerprint must not inspect trial receipts')
  monkeypatch.setattr(module, 'audit', no_audit)
  monkeypatch.setattr(sys, 'argv', ['build_host', '--fingerprint'])
  module.main()
  assert json.loads(capsys.readouterr().out) == fingerprint()
  monkeypatch.setattr(module, 'audit', lambda: {
    'vendor_reference_verified': True,
    'native_route_benchmark': {'whole_model_memory_history': history(),
                               'next_step': 'offline_review_only'}})
  monkeypatch.setattr(sys, 'argv', ['build_host', '--summary'])
  module.main()
  out = json.loads(capsys.readouterr().out)
  assert 'target' not in out
  assert 'whole_model_memory_history' not in out
  assert out['latest_route_decision'] == 'offline_review_only'
  assert out['target_headroom']['verified_profile_count'] == 1
  assert out['production_activation_allowed'] is False


def test_environment_cli_is_separate_from_existing_audit(monkeypatch, capsys):
  import json
  import sys
  from openpilot.tools.jetson import nexo_n16_build_host as module
  from openpilot.tools.jetson import nexo_n16_build_environment as environment

  monkeypatch.setattr(environment, 'compare_environment', lambda: {'automatic_build_allowed': False})
  def forbidden():
    raise AssertionError('ordinary report must not run in environment CLI mode')
  monkeypatch.setattr(module, 'audit', forbidden)
  monkeypatch.setattr(sys, 'argv', ['build_host', '--environment'])
  module.main()
  assert json.loads(capsys.readouterr().out) == {'automatic_build_allowed': False}


def test_boot_plan_cli_is_non_executing(monkeypatch, capsys):
  import json
  import sys
  from openpilot.tools.jetson import nexo_n16_build_host as module
  from openpilot.tools.jetson import nexo_n16_boot_plan as boot
  monkeypatch.setattr(boot, 'report', lambda: {'automatic_build_allowed': False})
  monkeypatch.setattr(sys, 'argv', ['build_host', '--boot-plan'])
  module.main()
  assert json.loads(capsys.readouterr().out) == {'automatic_build_allowed': False}
