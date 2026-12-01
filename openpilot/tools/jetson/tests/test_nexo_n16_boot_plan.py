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
