"""Non-executing Carrot-style boot probe preparation contract."""
from __future__ import annotations

from openpilot.tools.jetson.nexo_n16_build_environment import compare_environment, workspace_preview
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR
from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint
from openpilot.tools.jetson.nexo_n16_timing_cache import inspect_slot
from openpilot.tools.jetson.nexo_n16_upstream_audit import ROOT

OWNERS = ('carrot-jetlink.service', 'carrot-jetlink-hud.service')


def plan(environment, fingerprint, cache_status):
  preview = workspace_preview(fingerprint.get('memory', {}))
  available = preview['input_memavailable_bytes']
  observations = environment.get('current_services', {})
  owners = {}
  for name in OWNERS:
    item = observations.get(name, {})
    owners[name] = (item.get('load_state') == 'loaded' and item.get('active_state') == 'inactive'
                    and item.get('sub_state') == 'dead' and type(item.get('main_pid')) is int
                    and item['main_pid'] == 0)
  blocks = []
  if environment.get('vendor_reference_verified') is not True:
    blocks.append('vendor_source_unverified')
  if not all(owners.values()):
    blocks.append('inference_hud_owners_not_confirmed_inactive')
  if available is None or available < START_MIN:
    blocks.append('start_memory_reserve_not_confirmed')
  return {
    'scope': 'non_executing_boot_probe_design',
    'status': 'blocked_preparation' if blocks else 'local_conditions_observed_review_only',
    'blocking_reasons': blocks, 'owners_confirmed_inactive': owners,
    'memory': {'available_bytes': available, 'start_reserve_bytes': START_MIN,
               'runtime_floor_bytes': RUNTIME_FLOOR, 'required_ram_bytes_proven': False},
    'workspace': preview, 'offline_timing_cache': cache_status,
    'proposed_sequence': [
      'verify_exact_release_and_model_identity',
      'fresh_authenticated_offroad_and_external_ai_off',
      'acquire_existing_preparation_lock_and_verify_recovery_contract',
      'observe_inactive_inference_and_hud_owners_without_stopping_them',
      'recheck_memory_disk_and_runtime_identity',
      'future_explicit_isolated_build_with_existing_watchdog',
      'terminate_builder_before_any_synthetic_loader',
      'discard_scratch_plan_and_preserve_previous_runtime',
      'future_independent_recovery_and_service_health_verification',
    ],
    'fresh_offroad_guard_checked_by_this_plan': False, 'recovery_contract_executed': False,
    'service_memory_added_to_available_ram': False, 'workspace_configuration_changed': False,
    'boot_unit_installed': False, 'services_changed': False,
    'engine_build_attempted': False, 'automatic_build_allowed': False,
    'engine_transfer_approved': False, 'production_activation_allowed': False,
  }


def report(root=ROOT):
  fingerprint = host_fingerprint()
  return plan(compare_environment(root), fingerprint, inspect_slot(root / 'cache', fingerprint))
