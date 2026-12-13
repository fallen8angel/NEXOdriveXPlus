"""CPU-only checks; no real systemd, GPU or engine access."""
from types import SimpleNamespace
import subprocess

from openpilot.tools.jetson import nexo_n16_build_environment as env


def test_workspace_uses_only_valid_available_ram():
  memory = {'MemTotal_bytes': 7989960704, 'MemAvailable_bytes': 7260110848,
            'SwapFree_bytes': 3994951680}
  out = env.workspace_preview(memory)
  assert out['carrot_formula_preview_bytes'] == int(7260110848 * 0.4)
  assert out['nexo_fixed_workspace_bytes'] == 256 * env.MIB
  assert out['actual_successful_carrot_workspace_bytes'] is None
  assert out['cache_or_swap_added_to_memavailable'] is False
  assert out['build_memory_fit_proven'] is False
  for available in (None, True, 0, memory['MemTotal_bytes'] + 1):
    assert env.workspace_preview({**memory, 'MemAvailable_bytes': available})['carrot_formula_preview_bytes'] is None
  assert env.workspace_preview({'MemTotal_bytes': 32 * env.GIB,
                                'MemAvailable_bytes': 20 * env.GIB})['carrot_formula_preview_bytes'] == 4 * env.GIB


def test_systemd_observation_is_read_only_and_unknown_is_not_zero():
  seen = []
  def run(args, **kwargs):
    seen.append(args)
    assert args[:3] == ['systemctl', 'show', '--no-pager']
    assert kwargs['timeout'] == 3
    if args[-1] == env.SERVICES[1]:
      raise subprocess.TimeoutExpired(args, 3)
    return SimpleNamespace(returncode=0, stdout='LoadState=loaded\nActiveState=active\nSubState=running\n'
                           'MainPID=123\nMemoryCurrent=18446744073709551615\nSecret=ignored\n')
  result = env.service_snapshot(run)
  assert len(seen) == len(env.SERVICES)
  assert result[env.SERVICES[0]]['active_state'] == 'active'
  assert result[env.SERVICES[0]]['memory_current_bytes'] is None
  assert 'Secret' not in result[env.SERVICES[0]]
  assert result[env.SERVICES[1]] == {'observation': 'unavailable'}
  assert env.parse_service('MemoryCurrent=0')['memory_current_bytes'] == 0
  assert env.parse_service('MemoryCurrent=[not set]')['memory_current_bytes'] is None


def test_cache_inventory_is_metadata_only(tmp_path):
  (tmp_path / 'timing.trt10.3.0.Orin-sm87.cache').write_bytes(b'abc')
  (tmp_path / 'other.plan').write_bytes(b'not an engine to open')
  (tmp_path / 'timing.other.cache').symlink_to(tmp_path / 'other.plan')
  out = env.timing_inventory(tmp_path)
  assert out['candidate_count'] == 1
  assert out['candidate_bytes'] == 3
  assert out['reuse_approved'] is False
  assert out['content_or_compatibility_verified'] is False
  assert env.timing_inventory(tmp_path / 'missing')['status'] == 'unavailable'


def test_report_separates_static_evidence_from_current_observation(tmp_path):
  out = env.compare_environment(tmp_path, memory={'MemTotal_bytes': 8 * env.GIB,
    'MemAvailable_bytes': 7 * env.GIB}, services={},
    diagnostic={'vendor_reference_verified': True, 'native_route_benchmark': {
      'whole_model_memory_history': {'observed': {'memory_evidence_consistent': True,
        'initial_memavailable_bytes': 7 * env.GIB}, 'invalid': {'memory_evidence_consistent': False}}}})
  assert out['carrot_reference']['commit'] == env.REFERENCE
  assert not out['nexo_reference']['all_reviewed_local_sources_match']
  assert out['installed_vendor_identity']['server/platform.py']['matches'] is None
  assert out['reviewed_source_differences']['nexo_protected_installer']['also_stops_inference_and_hud']
  assert out['reviewed_source_differences']['nexo_n16_trial']['runtime_guard_bytes'] == 2 * env.GIB
  assert list(out['historical_guarded_profiles']) == ['observed']
  for key in ('matched_success_environment_verified', 'service_stop_memory_savings_proven',
              'services_changed', 'engine_build_attempted', 'automatic_build_allowed',
              'engine_transfer_approved', 'production_activation_allowed'):
    assert out[key] is False


def test_pair_observations_never_claim_reclaimable_ram_or_cache_approval(tmp_path):
  engines = tmp_path / 'cache/engines'
  engines.mkdir(parents=True)
  (engines / 'timing.trt10.3.0.Orin-sm87.cache').write_bytes(b'untrusted')
  services = {name: {'memory_current_bytes': size} for name, size in zip(env.SERVICES, (21164032, 10723328, 42233856))}
  route = {'lean_trials': {'lean_opt3': {'receipt_present': True}}, 'next_step': 'review',
           'whole_model_memory_history': {k: {'memory_evidence_consistent': True,
             'minimum_memavailable_bytes': n} for k, n in [('lean_builder', 100), ('lean_opt3', 80)]}}
  out = env.compare_environment(tmp_path, services=services, diagnostic={'native_route_benchmark': route})
  assert out['jetlink_and_hud_cgroup_bytes'] == 31887360
  assert out['timing_cache_inventory']['trt103_orin_sm87_filename_present']
  assert not out['timing_cache_inventory']['reuse_approved']
  assert out['opt3_minus_opt0_guard_samples_bytes'] == {'minimum_memavailable_bytes': -20}
  assert not out['memory_savings_proven'] and out['next_step'] == 'review'
  assert env.compare_environment(tmp_path, services={}, diagnostic={})['jetlink_and_hud_cgroup_bytes'] is None
