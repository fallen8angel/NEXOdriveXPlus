"""Read-only audit checks; no model, GPU, or network is required."""
import json

from openpilot.tools.jetson import nexo_n16_upstream_audit as audit


def metric():
  return {'elements': 524288, 'outside_tolerance': 0, 'max_abs_error': 0.0, 'passed': True}


def write_receipt(root, stem, target, phase, extra):
  value = {'model_sha256': audit.MODEL_SHA, 'trace_targets': [target], 'phase': phase,
           'state': 'gpu_left_trace_complete', 'partition_cut': 360,
           'vehicle_control_enabled': False, 'production_activation_allowed': False,
           'production_engine_published': False, **extra}
  path = root / 'cache' / (stem + '-result.json')
  path.parent.mkdir(exist_ok=True)
  path.write_text(json.dumps(value))
  return path


def test_missing_evidence_is_not_approval(tmp_path):
  report = audit.audit(tmp_path)
  assert not report['vendor_sources_exact']
  assert not report['mixed_conv_two_case_rounding_exact']
  assert not report['mixed_norm_gpu_handoff_exact']
  assert not report['production_activation_allowed']
  assert not report['whole_model_parity_verified_by_this_audit']


def test_vendor_blob_and_read_only(tmp_path, monkeypatch):
  vendor = tmp_path / 'current' / audit.VENDOR
  vendor.mkdir(parents=True)
  path = vendor / 'onnx_patch.py'
  path.write_bytes(b'example')
  monkeypatch.setattr(audit, 'BLOBS', {'onnx_patch.py': audit.blob_id(b'example')})
  assert audit.audit(tmp_path)['vendor_sources_exact']
  path.write_bytes(b'changed')
  assert not audit.audit(tmp_path)['vendor_sources_exact']
  assert path.read_bytes() == b'changed'


def test_valid_isolated_evidence_does_not_promote_model(tmp_path):
  conv = {'isolated_conv_gpu': {'convmixed': {'cases': [
    {'case': i, 'gpu_vs_rounded_fp32_gpu': metric()} for i in (0, 1)]}}}
  norm = {'isolated_norm_gpu': {
    'convmixed': {'gpu_conv_vs_rounded_conv64': metric()},
    'normmixed': {'cases': {'gpu_conv': {'gpu_vs_cpu': metric(), 'gpu_vs_rounded_ref': metric()}}}}}
  path = write_receipt(tmp_path, 'nexo-n16-mixed-conv', 'conv-mixed',
                       'offline_gpu_isolated_conv_complete', conv)
  write_receipt(tmp_path, 'nexo-n16-isolated-layernorm', 'layernorm-isolated',
                'offline_gpu_isolated_norm_complete', norm)
  result = audit.audit(tmp_path)
  assert result['mixed_conv_two_case_rounding_exact']
  assert result['mixed_norm_gpu_handoff_exact']
  assert not result['whole_model_parity_verified_by_this_audit']
  assert not result['production_activation_allowed']
  value = json.loads(path.read_text())
  value['model_sha256'] = 'wrong'
  path.write_text(json.dumps(value))
  assert not audit.audit(tmp_path)['mixed_conv_receipt_present']


def test_reject_partial_and_oversized_evidence(tmp_path):
  path = write_receipt(tmp_path, 'nexo-n16-mixed-conv', 'conv-mixed',
                       'offline_gpu_isolated_conv_complete', {})
  assert not audit.audit(tmp_path)['mixed_conv_two_case_rounding_exact']
  path.write_bytes(b'x' * (audit.MAX_BYTES + 1))
  assert not audit.audit(tmp_path)['mixed_conv_receipt_present']
  path.unlink()
  path.symlink_to(tmp_path / 'missing')
  assert not audit.audit(tmp_path)['mixed_conv_receipt_present']


def test_metric_requires_exact_zero_not_just_tolerance():
  assert audit.exact(metric())
  assert not audit.exact({**metric(), 'max_abs_error': 0.001})
  assert not audit.exact({**metric(), 'outside_tolerance': False})


def test_deployment_reference_is_not_openpilot_reference(tmp_path, monkeypatch):
  release = tmp_path / 'current'
  vendor = release / audit.VENDOR
  vendor.mkdir(parents=True)
  (vendor / 'onnx_patch.py').write_bytes(b'pinned-jetson')
  monkeypatch.setattr(audit, 'BLOBS', {'onnx_patch.py': audit.blob_id(b'pinned-jetson')})
  monkeypatch.setattr(audit, 'OPENPILOT_BLOBS', {'onnx_patch.py': audit.blob_id(b'openpilot')})
  manifest = release / 'NEXO_RUNTIME.json'
  manifest.write_text(json.dumps({'carrot_commit': audit.PINNED_CARROT_COMMIT,
                                 'model': {'sha256': 'legacy-package-model'}}))
  report = audit.audit(tmp_path)
  assert report['vendor_sources_exact']
  assert report['vendor_reference_verified']
  assert not report['openpilot_reference_sources_exact']
  assert report['installed_package_model_sha256'] == 'legacy-package-model'
  assert report['experiment_model_sha256'] == audit.MODEL_SHA
  assert report['production_activation_allowed'] is False
  manifest.write_text(json.dumps({'carrot_commit': 'other-commit'}))
  report = audit.audit(tmp_path)
  assert report['vendor_sources_exact']
  assert not report['vendor_reference_verified']
  (vendor / 'onnx_patch.py').write_bytes(b'openpilot')
  report = audit.audit(tmp_path)
  assert not report['vendor_sources_exact']
  assert report['openpilot_reference_sources_exact']
  assert not report['vendor_reference_verified']


def test_malformed_manifest_does_not_confirm_provenance(tmp_path):
  release = tmp_path / 'current'
  release.mkdir()
  path = release / 'NEXO_RUNTIME.json'
  for invalid in ('not JSON', '[]', '{"model": []}'):
    path.write_text(invalid)
    report = audit.audit(tmp_path)
    assert not report['vendor_reference_verified']
    assert report['installed_package_model_sha256'] is None


def full_receipt():
  bounds = dict.fromkeys(audit.BOUNDARIES, 0.0)
  bounds['InsertedPrecisionFreeCast_add_27'] = 0.9305477142333984
  bounds['InsertedPrecisionFreeCast_val_471'] = 0.19930505752563477
  maxima = dict.fromkeys(audit.OUTPUTS, 0.0)
  maxima['outputs'] = 2.875
  maxima['next_state_feat_q'] = 0.5625
  counts = {'boundary:InsertedPrecisionFreeCast_add_27': 1,
            'boundary:InsertedPrecisionFreeCast_val_471': 1,
            'outputs': 140, 'next_state_feat_q': 140}
  means = {'left_input_ms': 18.92057348556721, 'left_call_ms': 101.63315200027553,
           'boundary_and_right_input_ms': 2.507145828323181,
           'right_call_ms': 78.23383840012477, 'output_and_state_adapter_ms': 22.521269714317377}
  return {'model_sha256': audit.MODEL_SHA, 'partition_cut': 360, 'partition_gpu_parity': True,
          'phase': 'offline_gpu_replay_complete', 'state': 'gpu_parity_failed',
          'frames_completed': 140, 'distinct_image_frames': 140, 'gpu_inference_verified': True,
          'gpu_parity_verified': False, 'artifacts_deleted': True, 'policy': audit.FULL_POLICY,
          'ssh_guard': {'offroad_allowed': True}, 'vehicle_control_enabled': False,
          'production_activation_allowed': False, 'production_engine_published': False,
          'first_frame_boundary_max_abs_error': bounds, 'max_abs_error_by_output': maxima,
          'failure_counts_by_output': counts, 'failed_output_count': sum(counts.values()),
          'split_stage_ms': {name: {'mean': value} for name, value in means.items()},
          'split_frame_ms': {'mean': 223.81597942860805},
          'engines': {side: {'strongly_typed': True, 'tf32': False, 'workspace_mib': 256,
                             'tactic_dram_mib': 512} for side in ('left', 'right')},
          'state_feedback_contract': {'state': 'bindings_inspected', 'all_state_bindings_match': True,
                                      'device_feedback_enabled': False, 'gpu_speedup_measured': False,
                                      'production_activation_allowed': False,
                                      'same_engine_compatible_pairs': 2,
                                      'compatible_state_host_transfer_bytes_per_frame': 33235200}}


def test_full_replay_evidence_keeps_failed_parity_and_estimated_transfer_distinct(tmp_path):
  cache = tmp_path / 'cache'
  cache.mkdir()
  path = cache / audit.FULL_RECEIPT
  value = full_receipt()
  path.write_text(json.dumps(value))
  before = path.read_bytes()
  report = audit.audit(tmp_path)
  replay = report['whole_replay_evidence']
  assert replay['receipt_consistent']
  assert replay['frames_completed'] == 140
  assert replay['failed_comparisons'] == 282
  assert not replay['saved_comparator_passed']
  assert replay['state_host_transfer_bytes_estimate'] == 33235200
  assert not replay['device_feedback_enabled']
  assert not replay['gpu_speedup_measured']
  assert not replay['independent_reference_validated_for_whole_model']
  assert not replay['repeat_identical_trial_recommended']
  assert not report['whole_model_parity_verified_by_this_audit']
  assert not report['production_activation_allowed']
  assert path.read_bytes() == before


def test_full_replay_fails_closed_for_inconsistent_or_partial_evidence(tmp_path):
  path = tmp_path / audit.FULL_RECEIPT
  for change in ({'frames_completed': 139}, {'failed_output_count': 0},
                 {'gpu_parity_verified': True}, {'first_frame_boundary_max_abs_error': {}},
                 {'split_frame_ms': {'mean': float('nan')}},
                 {'production_activation_allowed': True},
                 {'ssh_guard': {'offroad_allowed': False}},
                 {'state_feedback_contract': {'device_feedback_enabled': True}}):
    path.write_text(json.dumps({**full_receipt(), **change}))
    report = audit.full_replay_evidence(tmp_path)
    assert not report['receipt_consistent']
    assert not report['production_activation_allowed']
  path.unlink()
  assert not audit.full_replay_evidence(tmp_path)['receipt_present']


def direct_receipt():
  return {**dict.fromkeys(audit.DIRECT_FLAGS, False),
          'model_sha256': audit.MODEL_SHA, 'state': 'failed', 'phase': 'tensorrt_engine_build',
          'gpu_inference_verified': False, 'artifacts_deleted': True,
          'vehicle_control_enabled': False, 'production_engine_published': False,
          'available_memory': 7 * 1024**3, 'minimum_memory_available_bytes': 3 * 1024**3,
          'workspace_mib': 256, 'optimization_level': 0, 'split_builder': True,
          'tactic_dram_mib': 512, 'error': 'CUDA out of memory'}


def test_native_route_keeps_direct_allocation_failure_separate(tmp_path):
  path = tmp_path / audit.DIRECT_RECEIPT
  path.write_text(json.dumps(direct_receipt()))
  original = path.read_bytes()
  split = {'receipt_consistent': True, 'split_mean_ms': 157.79}
  result = audit.native_route_benchmark(tmp_path, True, split)
  assert result['nexo_direct']['receipt_consistent']
  assert result['nexo_direct']['outcome'] == 'cuda_allocation_failed'
  assert not result['nexo_direct']['whole_engine_synthetic_verified']
  assert result['nexo_split'] == split
  assert result['upstream_documented_evidence']['runtime_branch_documented'] == 'carrot-nav'
  assert not result['upstream_documented_evidence']['independently_reproduced_here']
  assert not result['latency_comparable']
  assert not result['automatic_build_allowed']
  assert not result['production_activation_allowed']
  assert result['next_step'] == 'review_whole_engine_build_failure_and_memory_budget_before_new_experiment'
  assert path.read_bytes() == original


def test_direct_constant_input_pass_does_not_prove_recurrent_parity(tmp_path):
  path = tmp_path / audit.DIRECT_RECEIPT
  record = {**direct_receipt(), 'state': 'passed', 'phase': 'synthetic_inference',
            'gpu_inference_verified': True, 'samples': 3, 'inference_ms': [30.0, 31.0, 32.0],
            'input_count': 11, 'output_count': 6, 'engine_sha256': 'a' * 64, 'error': ''}
  path.write_text(json.dumps(record))
  result = audit.native_route_benchmark(tmp_path, True, {})
  direct = result['nexo_direct']
  assert direct['whole_engine_synthetic_verified']
  assert direct['constant_input_inference_ms'] == {'samples': 3, 'mean': 31.0, 'max': 32.0}
  assert not direct['whole_engine_parity_verified']
  assert not result['latency_comparable']
  assert result['next_step'] == 'design_guarded_whole_model_recurrent_parity_without_activation'
  assert audit.native_route_benchmark(tmp_path, False, {})['next_step'] == 'verify_installed_carrot_vendor_identity'
  for change in ({'partition_gpu_parity': True}, {'gpu_inference_verified': False},
                 {'model_sha256': 'other'}, {'artifacts_deleted': False},
                 {'minimum_memory_available_bytes': 8 * 1024**3},
                 {'inference_ms': [30.0, float('nan'), 32.0]}, {'production_activation_allowed': True}):
    path.write_text(json.dumps({**record, **change}))
    assert not audit.direct_path_evidence(tmp_path)['receipt_consistent']


def accumulation_receipt():
  baseline = {k: {**metric(), 'elements': 131072}
              for k in ('InsertedPrecisionFreeCast_add_26', 'InsertedPrecisionFreeCast_mul_27',
                        'InsertedPrecisionFreeCast_add_27')}
  metrics = {k: {**v, 'outside_tolerance': 1, 'max_abs_error': 0.125, 'passed': False}
             for k, v in baseline.items()}
  return {'model_sha256': audit.MODEL_SHA, 'partition_cut': 360,
          'trace_targets': ['precision-accumulation'], 'state': 'cpu_precision_accumulation_complete',
          'phase': 'offline_cpu_precision_accumulation_complete', 'artifacts_deleted': True,
          **dict.fromkeys(('engine_build_attempted', 'gpu_inference_verified', 'gpu_parity_verified',
                           'vehicle_control_enabled', 'production_activation_allowed',
                           'production_engine_published'), False),
          'precision_accumulation': {'baseline_exact': True, 'source_sha256': audit.MODEL_SHA,
                                     'trace_boundary_errors': dict.fromkeys(audit.BOUNDARIES, 0.0),
                                     'actual_kernel_precision_measured': False,
                                     'native_fp16_execution_verified': False,
                                     'baseline_vs_observed': baseline,
                                     'cases': {'all_half_storage': {'vs_observed_cpu': metrics}}}}


def test_accumulation_is_cpu_only_and_requires_exact_anchor(tmp_path):
  path = tmp_path / audit.ACCUMULATION_RECEIPT
  record = accumulation_receipt()
  path.write_text(json.dumps(record))
  result = audit.accumulation_evidence(tmp_path)
  assert result['receipt_consistent']
  assert result['baseline_exact']
  assert len(result['all_half_storage_cpu_only']) == 3
  assert not result['gpu_precision_verified']
  record['precision_accumulation']['trace_boundary_errors']['_to_copy'] = 0.001
  path.write_text(json.dumps(record))
  assert not audit.accumulation_evidence(tmp_path)['receipt_consistent']


def test_native_whole_probe_requires_verified_builder_exit_and_guard(tmp_path):
  legacy = tmp_path / audit.DIRECT_RECEIPT
  legacy.write_text(json.dumps(direct_receipt()))
  native = tmp_path / 'nexo-n16-whole-carrot-probe-result.json'
  record = {**direct_receipt(), 'whole_carrot_probe': True,
            'builder_profile': 'whole_carrot_opt3_bounded', 'optimization_level': 3,
            'gpu_parity_verified': False, 'production_activation_allowed': False,
            'state': 'passed', 'phase': 'synthetic_inference', 'gpu_inference_verified': True,
            'samples': 3, 'inference_ms': [30.0, 31.0, 32.0], 'input_count': 11,
            'output_count': 6, 'engine_sha256': 'a' * 64, 'error': '',
            'whole_plan_built': True, 'whole_builder_exited_before_load': True,
            'whole_plan_receipt': {'engine_sha256': 'a' * 64},
            'ssh_guard': {'offroad_allowed': True}}
  native.write_text(json.dumps(record))
  result = audit.native_route_benchmark(tmp_path, True, {})
  assert result['nexo_legacy_direct']['outcome'] == 'cuda_allocation_failed'
  assert result['nexo_native_probe']['whole_engine_synthetic_verified']
  assert result['nexo_direct'] == result['nexo_native_probe']
  assert not result['nexo_direct']['whole_engine_parity_verified']
  for change in ({'whole_builder_exited_before_load': False}, {'ssh_guard': {}},
                 {'whole_plan_receipt': {'engine_sha256': 'b' * 64}},
                 {'gpu_parity_verified': True}, {'optimization_level': 0}):
    native.write_text(json.dumps({**record, **change}))
    report = audit.native_route_benchmark(tmp_path, True, {})
    assert not report['nexo_direct']['receipt_consistent']
    assert not report['automatic_build_allowed']


def test_whole_memory_history_recovers_legacy_and_native_failure_without_builder_rss_claim(tmp_path):
  gib = 1024**3
  for native, opt, minimum, progress in ((False, 0, 2099941376, 0.5), (True, 3, 1508909056, 0.667)):
    stem = 'nexo-n16-whole-carrot-probe' if native else 'nexo-n16-trial'
    record = {**direct_receipt(), 'available_memory': 7 * gib,
              'minimum_memory_available_bytes': minimum,
              'optimization_level': opt, 'error': 'RuntimeError: N16 trial memory reserve below 2 GiB; stopping',
              'memory_timeline_samples': 381, 'maximum_worker_rss_bytes_observed': 27316224,
              'worker_result': {'gpu_inference_verified': False, 'progress': progress}}
    if native:
      record['whole_carrot_probe'] = True
    else:
      for key in (*audit.DIRECT_FLAGS, 'gpu_inference_verified'):
        record.pop(key)
    result_path = tmp_path / (stem + '-result.json')
    result_path.write_text(json.dumps(record))
    timeline_path = tmp_path / (stem + '-memory.json')
    timeline = {'schema_version': 1, 'scope': 'read_only_shared_RAM_samples_not_cuda_peak',
                'samples_taken': 381, 'minimum_memavailable_bytes': minimum,
                'samples': [{'phase': 'tensorrt_engine_build', 'MemAvailable_bytes': minimum, 'CmaFree_bytes': 0}]}
    timeline_path.write_text(json.dumps(timeline))
    before = result_path.read_bytes(), timeline_path.read_bytes()
    out = audit.whole_memory_history(tmp_path, native_probe=native)
    assert out['memory_evidence_consistent']
    assert out['observed_floor_shortfall_bytes'] == 2 * gib - minimum
    assert out['history_truncated']
    assert not out['builder_rss_coverage_verified']
    assert out['maximum_builder_rss_bytes_sampled'] is None
    assert not out['required_ram_bytes_proven']
    assert not out['cuda_peak_measured']
    assert (result_path.read_bytes(), timeline_path.read_bytes()) == before
  decision = audit.native_route_benchmark(tmp_path, True, {})
  assert decision['next_step'] == 'compare_compatible_higher_memory_build_environment_or_new_bounded_strategy_no_identical_retry'
  assert not decision['automatic_build_allowed']
  assert not decision['production_activation_allowed']
  timeline['minimum_memavailable_bytes'] += 1
  timeline_path.write_text(json.dumps(timeline))
  assert not audit.whole_memory_history(tmp_path, native_probe=True)['memory_evidence_consistent']


def test_low_memory_receipt_does_not_replace_native_receipt_on_disk(tmp_path):
  old = tmp_path / 'nexo-n16-whole-carrot-probe-result.json'
  old.write_text(json.dumps({**direct_receipt(), 'whole_carrot_probe': True,
    'builder_profile': 'whole_carrot_opt3_bounded', 'optimization_level': 3,
    'gpu_parity_verified': False, 'production_activation_allowed': False}))
  before = old.read_bytes()
  low = tmp_path / 'nexo-n16-whole-low-memory-probe-result.json'
  record = {**direct_receipt(), 'whole_carrot_probe': True,
    'builder_profile': 'whole_carrot_opt0_tactic256', 'optimization_level': 0,
    'tactic_dram_mib': 256, 'gpu_parity_verified': False,
    'production_activation_allowed': False}
  low.write_text(json.dumps(record))
  report = audit.native_route_benchmark(tmp_path, True, {})
  assert report['nexo_low_memory_probe']['receipt_consistent']
  assert report['nexo_direct']['builder_profile']['tactic_dram_mib'] == 256
  assert report['nexo_native_probe']['builder_profile']['tactic_dram_mib'] == 512
  assert not report['automatic_build_allowed']
  assert old.read_bytes() == before
  low.write_text(json.dumps({**record, 'tactic_dram_mib': 512}))
  assert not audit.direct_path_evidence(tmp_path, low_memory=True)['receipt_consistent']


def test_parser_heap_trim_receipt_is_not_engine_acceptance(tmp_path):
  path = tmp_path / 'nexo-n16-whole-parser-memory-probe-result.json'
  record = {**direct_receipt(), 'state': 'parser_memory_probe_complete',
    'phase': 'parser_memory_probe_complete', 'parser_memory_probe': True,
    'whole_carrot_probe': True, 'tactic_dram_mib': 256, 'optimization_level': 0,
    'engine_build_attempted': False, 'gpu_parity_verified': False,
    'production_activation_allowed': False, 'ssh_guard': {'offroad_allowed': True},
    'host_fingerprint': {'engine_transfer_approved': False},
    'parser_memory_trim': {'before': {'VmRSS_bytes': 200, 'MemAvailable_bytes': 300},
      'after': {'VmRSS_bytes': 170, 'MemAvailable_bytes': 325},
      'rss_reduction_bytes': 30, 'memavailable_change_bytes': 25, 'malloc_trim_return': 1,
      'live_weights_modified': False, 'cuda_peak_measured': False,
      'full_build_memory_savings_proven': False}}
  path.write_text(json.dumps(record))
  result = audit.native_route_benchmark(tmp_path, True, {})
  assert result['parser_memory_probe']['receipt_consistent']
  assert result['parser_memory_probe']['heap_reclaim_observed']
  assert result['next_step'] == 'review_measured_heap_reclaim_before_designing_distinct_guarded_build'
  assert not result['automatic_build_allowed']
  assert not result['production_activation_allowed']
  for change in ({'engine_build_attempted': True}, {'gpu_inference_verified': True},
                 {'ssh_guard': {}}, {'production_activation_allowed': True}):
    path.write_text(json.dumps({**record, **change}))
    assert not audit.parser_memory_evidence(tmp_path)['receipt_consistent']
  record['parser_memory_trim']['rss_reduction_bytes'] = 31
  path.write_text(json.dumps(record))
  assert not audit.parser_memory_evidence(tmp_path)['receipt_consistent']


def test_compilation_cache_receipt_is_separate_and_requires_verified_flag(tmp_path):
  old = tmp_path / 'nexo-n16-whole-low-memory-probe-result.json'
  old.write_text(json.dumps({**direct_receipt(), 'whole_carrot_probe': True,
    'builder_profile': 'whole_carrot_opt0_tactic256', 'tactic_dram_mib': 256,
    'gpu_parity_verified': False, 'production_activation_allowed': False}))
  before = old.read_bytes()
  path = tmp_path / 'nexo-n16-whole-no-compilation-cache-result.json'
  record = {**direct_receipt(), 'whole_carrot_probe': True, 'no_compilation_cache': True,
            'parser_memory_probe': False, 'compilation_cache_disabled_verified': True,
            'builder_profile': 'whole_carrot_opt0_tactic256_no_compilation_cache',
            'tactic_dram_mib': 256, 'gpu_parity_verified': False, 'production_activation_allowed': False}
  path.write_text(json.dumps(record))
  out = audit.native_route_benchmark(tmp_path, True, {})
  assert out['nexo_no_compilation_cache']['receipt_consistent']
  assert out['next_step'] == 'review_compilation_cache_experiment_no_identical_retry'
  assert not out['automatic_build_allowed']
  assert not out['production_activation_allowed']
  path.write_text(json.dumps({**record, 'compilation_cache_disabled_verified': False}))
  assert not audit.direct_path_evidence(tmp_path, compilation_cache_probe=True)['receipt_consistent']
  assert old.read_bytes() == before



def test_reuse_and_arena_actual_guard_receipts_are_distinct(tmp_path):
  # Measured 2026-11-30 NEXO 8 GiB runs; reduced fixtures retain the observed
  # minima/peaks, not a fabricated successful build.
  allocator = {'allocator': 'glibc', 'version': '2.35', 'arena_limit_requested': 1,
               'mallopt_accepted': True, 'actual_arena_count_measured': False,
               'memory_savings_proven': False, 'scope': 'isolated_native_builder_only'}
  for name, initial, minimum, peak, count in (
      ('reuse_prepatch', 7287844864, 2046328832, 5303373824, 243),
      ('host_arena', 7276392448, 2087477248, 5280624640, 259)):
    stem, profile = audit.EXTRA_PROFILES[name]
    worker = {'checked_prepatch_reused': True, 'cpu_prepatch_skipped': True,
              'gpu_inference_verified': False, 'progress': 0.5}
    record = {**direct_receipt(), 'whole_carrot_probe': True, 'parser_memory_probe': False,
              'no_compilation_cache': True, 'compilation_cache_disabled_verified': True,
              'builder_profile': profile, 'optimization_level': 0, 'tactic_dram_mib': 256,
              'gpu_parity_verified': False, 'production_activation_allowed': False,
              'engine_build_attempted': True, 'checked_prepatch_reuse_requested': True,
              'checked_prepatch_reused': name == 'host_arena', 'cpu_prepatch_skipped': name == 'host_arena',
              'available_memory': initial, 'minimum_memory_available_bytes': minimum,
              'error': 'RuntimeError: N16 trial memory reserve below 2 GiB; stopping',
              'ssh_guard': {'offroad_allowed': True}, 'memory_timeline_samples': count,
              'worker_result': worker}
    if name == 'host_arena':
      record.update(host_arena_bound_requested=True, host_allocator=allocator)
      worker['host_allocator'] = allocator
    (tmp_path / (stem + '-result.json')).write_text(json.dumps(record))
    timeline = {'schema_version': 1, 'scope': 'read_only_shared_RAM_samples_not_cuda_peak',
                'samples_taken': count, 'minimum_memavailable_bytes': minimum,
                'whole_builder_rss_samples': 1, 'maximum_whole_builder_rss_bytes_sampled': peak,
                'whole_phase_memory': {'tensorrt_engine_build': {'samples': 1, 'builder_rss_samples': 1}},
                'group_scan_incomplete_samples': 0,
                'samples': [{'phase': 'tensorrt_engine_build', 'MemAvailable_bytes': minimum, 'CmaFree_bytes': 0}]}
    (tmp_path / (stem + '-memory.json')).write_text(json.dumps(timeline))
  report = audit.native_route_benchmark(tmp_path, True, {})
  assert report['nexo_host_arena_bound']['receipt_consistent']
  assert report['nexo_reuse_checked_prepatch']['receipt_consistent']
  assert report['next_step'] == 'qualify_higher_memory_host_or_distinct_build_strategy_no_identical_retry'
  comparison = report['host_allocator_comparison']
  assert comparison['comparison_available']
  assert comparison['arena_minus_reuse_sampled_builder_rss_bytes'] == -22749184
  assert comparison['arena_minus_reuse_minimum_available_bytes'] == 41148416
  assert not comparison['memory_savings_proven']
  assert not report['automatic_build_allowed']
  assert not report['production_activation_allowed']
  path = tmp_path / (audit.EXTRA_PROFILES['host_arena'][0] + '-result.json')
  record = json.loads(path.read_text())
  record['host_allocator']['mallopt_accepted'] = False
  path.write_text(json.dumps(record))
  report = audit.native_route_benchmark(tmp_path, True, {})
  assert not report['nexo_host_arena_bound']['receipt_consistent']
  assert not report['host_allocator_comparison']['comparison_available']
  assert not report['automatic_build_allowed']


def test_tactic128_receipt_requires_effective_worker_profile():
  record = {'builder_profile': audit.EXTRA_PROFILES['tactic128'][1], 'whole_carrot_probe': True,
            'parser_memory_probe': False, 'no_compilation_cache': True,
            'compilation_cache_disabled_verified': True, 'optimization_level': 0,
            'workspace_mib': 256, 'tactic_dram_mib': 128, 'split_builder': True,
            'state': 'failed', 'checked_prepatch_reuse_requested': True,
            'engine_build_attempted': True, 'ssh_guard': {'offroad_allowed': True},
            'tactic128_effective_verified': True,
            'worker_result': {'checked_prepatch_reused': True, 'cpu_prepatch_skipped': True,
                              'tactic128_effective_verified': True}}
  assert audit.extra_profile_verified(record, 'tactic128')
  record['worker_result']['tactic128_effective_verified'] = False
  assert not audit.extra_profile_verified(record, 'tactic128')
  assert not audit.extra_profile_verified(record, 'reuse_prepatch')


def test_successful_runtime_comparison_distinguishes_vendor_wip_and_installed():
  result = audit.successful_runtime_source_comparison({
    name: {'installed_blob': blob} for name, blob in audit.BLOBS.items()})
  rows = result['files']
  assert rows['server/backends/trt/build.py']['installed_matches_successful_runtime'] is True
  assert rows['onnx_patch.py']['installed_matches_successful_runtime'] is False
  assert rows['onnx_patch.py']['reviewed_wip_matches_successful_runtime'] is True
  assert rows['server/backends/trt/engine.py']['installed_matches_successful_runtime'] is False
  assert not result['installed_three_source_blobs_match']
  assert not result['automatic_build_allowed']
  assert not result['production_activation_allowed']


def test_successful_runtime_source_identity_is_not_runtime_approval(tmp_path):
  missing = audit.audit(tmp_path)['successful_n16_runtime_comparison']
  assert all(row['installed_matches_successful_runtime'] is None for row in missing['files'].values())
  assert not missing['installed_three_source_blobs_match']
  matched = audit.successful_runtime_source_comparison({
    name: {'installed_blob': blob} for name, blob in audit.N16_SUCCESSFUL_BLOBS.items()})
  assert matched['installed_three_source_blobs_match']
  assert not matched['source_match_proves_runtime_equivalence']
  assert not matched['whole_model_hardware_fit_proven']
  assert not matched['automatic_build_allowed']
  assert not matched['production_activation_allowed']


def test_historical_replay_missing_counts_stays_unverified(tmp_path):
  record = full_receipt()
  del record['failure_counts_by_output']
  path = tmp_path / audit.FULL_RECEIPT
  path.write_text(json.dumps(record))
  before = path.read_bytes()
  result = audit.full_replay_evidence(tmp_path)
  assert result['receipt_present']
  assert not result['receipt_consistent']
  assert result['missing_fields'] == ['failure_counts_by_output']
  assert not result['repeat_identical_trial_recommended']
  assert not result['production_activation_allowed']
  assert path.read_bytes() == before


def test_manifest_model_identity_does_not_select_or_verify_active_model():
  for sha, expected in ((audit.MODEL_SHA, True), ('f' * 64, False), (None, None), ('invalid', None)):
    result = audit.package_model_identity(sha)
    assert result['manifest_matches_experimental_n16'] is expected
    assert not result['active_model_verified']
    assert not result['engine_model_verified']
    assert not result['model_selection_change_allowed']


def test_legacy_memory_guard_remains_evidence_when_direct_receipt_is_old(tmp_path):
  initial, minimum = 7221035008, 2099941376
  record = {**direct_receipt(), 'available_memory': initial,
            'minimum_memory_available_bytes': minimum,
            'error': 'RuntimeError: N16 trial memory reserve below 2 GiB; stopping',
            'memory_timeline_samples': 1,
            'worker_result': {'gpu_inference_verified': False, 'progress': 0.5}}
  for key in (*audit.DIRECT_FLAGS, 'gpu_inference_verified'):
    record.pop(key)
  (tmp_path / audit.DIRECT_RECEIPT).write_text(json.dumps(record))
  (tmp_path / 'nexo-n16-trial-memory.json').write_text(json.dumps({
    'schema_version': 1, 'scope': 'read_only_shared_RAM_samples_not_cuda_peak',
    'samples_taken': 1, 'minimum_memavailable_bytes': minimum,
    'samples': [{'phase': 'tensorrt_engine_build', 'MemAvailable_bytes': minimum, 'CmaFree_bytes': 0}]}))
  result = audit.native_route_benchmark(tmp_path, True, {})
  assert not result['nexo_direct']['receipt_consistent']
  assert result['whole_model_memory_history']['legacy']['memory_evidence_consistent']
  assert result['next_step'] == 'review_verified_legacy_memory_guard_and_native_source_differences_no_identical_retry'
  assert not result['automatic_build_allowed']
  assert not result['production_activation_allowed']


def test_lean_history_identity_tactic_growth_and_no_duplicate(tmp_path):
  import pytest
  from openpilot.tools.jetson.nexo_n16_prepatch_cache import PATCHED_SHA

  stem, profile = audit.EXTRA_PROFILES['lean_builder']
  path = tmp_path / (stem + '-result.json')
  memory = tmp_path / (stem + '-memory.json')
  with pytest.raises(RuntimeError, match='matching'):
    audit.check_lean_comparison(tmp_path)
  worker = dict(checked_prepatch_reused=True, cpu_prepatch_skipped=True, serialization_entry_verified=True,
                lean_builder=True, optimization_level=0, tactic_dram_mib=256, workspace_mib=256,
                compilation_cache_disabled_verified=True, builder_input_sha256=PATCHED_SHA)
  phase = {'tensorrt_engine_build': {'samples': 2, 'builder_rss_samples': 2}}
  report = dict(direct_receipt(), whole_carrot_probe=True, builder_profile=profile, lean_builder=True,
                no_compilation_cache=True, compilation_cache_disabled_verified=True, parser_memory_probe=False,
                gpu_parity_verified=False, production_activation_allowed=False, tactic_dram_mib=256,
                timing_cache_scope='private_scratch_no_reuse', checked_prepatch_reuse_requested=True,
                ssh_guard={'code': 'SSH_VERIFIED', 'offroad_allowed': True}, engine_build_attempted=True,
                error='N16 trial memory reserve below 2 GiB', worker_result=worker,
                whole_memory_observations={'phase_memory': phase, 'maximum_builder_rss_bytes_sampled': 5150400512,
                                           'builder_rss_samples': 2},
                minimum_memory_available_bytes=2136838144, memory_timeline_samples=2)
  def row(ram, anon, used):
    return {'phase': 'tensorrt_engine_build', 'builder_rss_observed': True, 'MemAvailable_bytes': ram,
            'CmaFree_bytes': 0, 'builder_pss': {'available': True, 'Pss_Anon_bytes': anon},
            'last_sampled_trt_subphase': {'name': 'Measuring tactic time', 'host_allocator': {'glibc_in_use_bytes': used}}}
  timeline = dict(samples=[row(2481676288, 120, 90), row(2136838144, 210, 100)], samples_taken=2,
                  schema_version=1, scope='read_only_shared_RAM_samples_not_cuda_peak',
                  minimum_memavailable_bytes=2136838144, whole_builder_rss_samples=2, group_scan_incomplete_samples=0,
                  maximum_whole_builder_rss_bytes_sampled=5150400512, whole_phase_memory=phase)
  memory.write_text(json.dumps(timeline))
  for override in ({'worker_result': dict(worker, builder_input_sha256='0' * 64)},
                   {'vehicle_control_enabled': True}, {'model_sha256': '0' * 64}, {'memory_timeline_samples': 3},
                   {'gpu_parity_verified': True}, {'optimization_level': 3}, {'ssh_guard': {}}):
    path.write_text(json.dumps(report | override))
    with pytest.raises(RuntimeError, match='matching'):
      audit.check_lean_comparison(tmp_path)
  path.write_text(json.dumps(report))
  audit.check_lean_comparison(tmp_path)
  out = audit.native_route_benchmark(tmp_path, True, {})
  pressure = out['whole_model_memory_history']['lean_builder']['tactic_pressure']
  assert pressure['pss_delta'] == {'Pss_Anon_bytes': 90}
  assert pressure['glibc_delta'] == {'glibc_in_use_bytes': 10}
  assert pressure['first_retained_zero_cma_memavailable_bytes'] == 2481676288
  assert not pressure['allocation_cause_confirmed']
  assert out['lean_trials']['lean_builder']['outcome'] == 'host_memory_guard'
  assert not out['lean_trials']['lean_builder']['production_activation_allowed']
  assert not out['lean_trials']['lean_opt3']['receipt_present']
  second = tmp_path / (audit.EXTRA_PROFILES['lean_opt3'][0] + '-memory.json')
  second.symlink_to('missing')
  with pytest.raises(RuntimeError, match='already exists'):
    audit.check_lean_comparison(tmp_path)
  assert path.read_text() == json.dumps(report)


def test_opt3_refit_jump_requires_adjacent_samples_and_distinct_receipts(tmp_path, monkeypatch):
  import pytest

  def row(t, ram, rss, anon, file):
    return dict(phase='tensorrt_engine_build', builder_rss_observed=True, elapsed_wall_unix=t,
                MemAvailable_bytes=ram, builder_rss_bytes=rss, builder_RssAnon_bytes=anon, builder_RssFile_bytes=file,
                last_sampled_trt_subphase={'name': 'Determining refit engines', 'parent': 'Computing profile costs',
                                           'observed_monotonic': 441.937,
                                           'host_allocator': {'glibc_free_arena_bytes': 335732288}})

  a = row(10., 2443083776, 4344049664, 3786076160, 557973504)
  b = row(10.519, 1926922240, 5475282944, 4919902208, 555380736)
  assert not audit.largest_builder_jump([a, {}, b])
  assert not audit.largest_builder_jump([a, dict(b, elapsed_wall_unix=9)])
  jump = audit.largest_builder_jump([a, b, {}])
  assert jump['rss_growth_bytes'] == 1131233280 and jump['interval_ms'] == 519
  assert jump['anonymous_growth_bytes'] == 1133826048 and jump['file_growth_bytes'] == -2592768
  assert jump['same_callback_sample'] is True and jump['native_return_observed_by_end'] is None
  with pytest.raises(RuntimeError, match='verified Opt3'):
    audit.check_late_trim(tmp_path)
  def history(cache, *, experiment):
    assert experiment == 'lean_opt3'
    return dict(memory_evidence_consistent=True, observed_floor_shortfall_bytes=248176640,
                tactic_pressure={'largest_builder_jump': jump})
  monkeypatch.setattr(audit, 'whole_memory_history', history)
  for key, invalid in [('last_sampled_free_arena_bytes', 0), ('anonymous_growth_bytes', 0),
                       ('interval_ms', 5000), ('last_sampled_label', 'other')]:
    old = jump[key]
    jump[key] = invalid
    with pytest.raises(RuntimeError, match='verified Opt3'):
      audit.check_late_trim(tmp_path)
    jump[key] = old
  audit.check_late_trim(tmp_path)
  for suffix in ('-memory.json', '-result.json'):
    p = tmp_path / (audit.EXTRA_PROFILES['late_trim'][0] + suffix)
    p.symlink_to('missing')
    with pytest.raises(RuntimeError, match='already exists'):
      audit.check_late_trim(tmp_path)
    p.unlink()
    p.write_text('saved')
    with pytest.raises(RuntimeError, match='already exists'):
      audit.check_late_trim(tmp_path)
    assert p.read_text() == 'saved'
    p.unlink()
