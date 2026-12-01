from openpilot.tools.jetson import nexo_n16_boot_plan as boot


def owner(state='inactive', pid=0):
  return {'load_state': 'loaded', 'active_state': state,
          'sub_state': 'dead' if state == 'inactive' else 'running', 'main_pid': pid}


def test_active_services_block_even_with_ram():
  env = {'vendor_reference_verified': True,
         'current_services': {name: owner('active', 3434) for name in boot.OWNERS}}
  fp = {'memory': {'MemTotal_bytes': 7989977088, 'MemAvailable_bytes': 7277735936}}
  out = boot.plan(env, fp, {'status': 'missing'})
  assert out['status'] == 'blocked_preparation'
  assert 'inference_hud_owners_not_confirmed_inactive' in out['blocking_reasons']
  assert out['workspace']['carrot_formula_preview_bytes'] == int(7277735936 * 0.4)
  assert out['memory']['runtime_floor_bytes'] == 2 * 1024**3
  assert not out['services_changed']
  assert not out['automatic_build_allowed']


def test_idle_services_are_review_only():
  env = {'vendor_reference_verified': True,
         'current_services': {name: owner() for name in boot.OWNERS}}
  fp = {'memory': {'MemTotal_bytes': 8 * 1024**3, 'MemAvailable_bytes': boot.START_MIN}}
  out = boot.plan(env, fp, {'status': 'verified_private_candidate'})
  assert out['status'] == 'local_conditions_observed_review_only'
  assert not out['fresh_offroad_guard_checked_by_this_plan']
  assert not out['recovery_contract_executed']
  assert not out['engine_build_attempted']
  assert not out['production_activation_allowed']
  env['current_services'][boot.OWNERS[0]] = {'observation': 'unavailable'}
  assert boot.plan(env, fp, {})['status'] == 'blocked_preparation'
  env['current_services'][boot.OWNERS[0]] = owner(pid=1)
  assert boot.plan(env, fp, {})['status'] == 'blocked_preparation'


def test_invalid_memory_and_vendor_block():
  out = boot.plan({}, {'memory': {'MemAvailable_bytes': True}}, {})
  assert 'vendor_source_unverified' in out['blocking_reasons']
  assert 'start_memory_reserve_not_confirmed' in out['blocking_reasons']
  assert out['workspace']['carrot_formula_preview_bytes'] is None


def tactic_inputs():
  return {'original_metadata_matches': True, 'prepatch_metadata_and_receipt_match': True,
          'display_only_ncm_config': True, 'free_disk_bytes': boot.DISK_MIN,
          'prior_tactic128_artifact_present': False}


def test_distinct_fixed_profile_preflight_never_authorizes_build():
  env = {'vendor_reference_verified': True,
         'integrated_source_review': {'all_reviewed_integrated_sources_match': True},
         'current_services': {name: owner('active', 3434) for name in boot.OWNERS}}
  fp = {'memory': {'MemTotal_bytes': 8 * 1024**3, 'MemAvailable_bytes': boot.START_MIN}}
  result = boot.tactic128_preparation(env, fp, tactic_inputs(), {}, {'status': 'missing'})
  assert result['status'] == 'local_preconditions_observed_review_only'
  assert result['profile']['tactic_dram_mib'] == 128
  assert result['profile']['workspace_mib'] == 256
  assert result['retention_slot_observed_empty']
  assert boot.plan(env, fp, {})['status'] == 'blocked_preparation'
  for field in ('fresh_offroad_guard_checked_by_this_report', 'actual_onnx_integrity_verified_by_this_report',
                'automatic_build_allowed', 'production_activation_allowed', 'dynamic_workspace_configured',
                'engine_build_attempted', 'services_changed', 'build_memory_fit_proven'):
    assert result[field] is False


def test_existing_receipt_or_invalid_resources_require_review():
  fp = {'memory': {'MemTotal_bytes': 8 * 1024**3, 'MemAvailable_bytes': boot.START_MIN - 1}}
  inputs = {**tactic_inputs(), 'free_disk_bytes': 1, 'prior_tactic128_artifact_present': True}
  result = boot.tactic128_preparation({}, fp, inputs, {}, {'status': 'invalid_or_incompatible'})
  for reason in ('vendor_source_unverified', 'integrated_source_review_mismatch_or_unknown',
                 'start_memory_reserve_not_confirmed', 'disk_reserve_not_confirmed',
                 'review_existing_tactic128_evidence_no_identical_retry'):
    assert reason in result['blocking_reasons']
  assert not result['retention_slot_observed_empty']


def test_metadata_inspection_does_not_read_onnx_and_rejects_symlinks(tmp_path):
  import json
  from openpilot.tools.jetson.nexo_n16_prepatch_cache import identity
  source_dir = tmp_path / 'cache/nexo-n16-download'
  source_dir.mkdir(parents=True)
  source = source_dir / 'carrot-n16.onnx'
  with source.open('wb') as stream:
    stream.truncate(boot.ORIGINAL_BYTES)
  slot = tmp_path / 'cache' / boot.PREPATCH_SLOT
  slot.mkdir()
  model = slot / 'model.onnx'
  with model.open('wb') as stream:
    stream.truncate(boot.PATCHED_BYTES)
  model.chmod(0o400)
  (slot / 'receipt.json').write_text(json.dumps(identity()))
  (tmp_path / 'updates').mkdir()
  (tmp_path / 'updates/nexo-ncm.json').write_text('{"display_only":true,"transport":"ncm-tcp"}')
  out = boot.tactic128_inputs(tmp_path)
  assert out['original_metadata_matches'] and out['prepatch_metadata_and_receipt_match']
  assert out['display_only_ncm_config'] and not out['onnx_sha256_checked_by_this_report']
  model.unlink()
  model.symlink_to(source)
  (tmp_path / 'cache' / boot.TACTIC_RECEIPT).write_text('{}')
  out = boot.tactic128_inputs(tmp_path)
  assert not out['prepatch_metadata_and_receipt_match'] and out['prior_tactic128_artifact_present']
