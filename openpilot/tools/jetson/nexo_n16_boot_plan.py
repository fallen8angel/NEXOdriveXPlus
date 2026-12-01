"""Non-executing Carrot-style boot probe preparation contract."""
from __future__ import annotations

import json
import shutil
import stat

from openpilot.tools.jetson.nexo_n16_build_environment import compare_environment, workspace_preview
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR
from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint
from openpilot.tools.jetson.nexo_n16_timing_cache import inspect_slot
from openpilot.tools.jetson.nexo_n16_upstream_audit import ROOT, audit, read_bounded
from openpilot.tools.jetson.nexo_n16_prepatch_cache import (
  SLOT as PREPATCH_SLOT, PATCHED_BYTES, identity as prepatch_identity)

ORIGINAL_BYTES = 814591107
DISK_MIN = 4 * 1024**3
TACTIC_RECEIPT = 'nexo-n16-whole-tactic128-result.json'
TACTIC_TIMELINE = 'nexo-n16-whole-tactic128-memory.json'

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


def regular_metadata(path, size, *, readonly=False):
  try:
    info = path.lstat()
    return (stat.S_ISREG(info.st_mode) and info.st_size == size
            and (not readonly or info.st_mode & 0o222 == 0))
  except OSError:
    return False


def object_receipt(path):
  try:
    value = json.loads(read_bounded(path, limit=16384))
    return value if isinstance(value, dict) else {}
  except (OSError, ValueError, TypeError):
    return {}


def tactic128_inputs(root):
  """Observe file metadata only; the guarded trial still hashes both ONNX files."""
  cache = root / 'cache'
  slot = cache / PREPATCH_SLOT
  source_dir = cache / 'nexo-n16-download'
  config = object_receipt(root / 'updates/nexo-ncm.json')
  source = (not source_dir.is_symlink() and regular_metadata(source_dir / 'carrot-n16.onnx', ORIGINAL_BYTES))
  prepatch = (not slot.is_symlink() and slot.is_dir()
              and object_receipt(slot / 'receipt.json') == prepatch_identity()
              and regular_metadata(slot / 'model.onnx', PATCHED_BYTES, readonly=True))
  try:
    disk = shutil.disk_usage(cache).free
  except OSError:
    disk = None
  return {'original_metadata_matches': source, 'prepatch_metadata_and_receipt_match': prepatch,
          'display_only_ncm_config': config.get('display_only') is True and config.get('transport') == 'ncm-tcp',
          'free_disk_bytes': disk, 'onnx_sha256_checked_by_this_report': False,
          'prior_tactic128_artifact_present': any((cache / name).exists() or (cache / name).is_symlink()
                                                 for name in (TACTIC_RECEIPT, TACTIC_TIMELINE))}


def tactic128_preparation(environment, fingerprint, inputs, diagnostic, cache_status):
  """The distinct, fixed profile is separate from the future boot-owner design."""
  available = workspace_preview(fingerprint.get('memory', {}))['input_memavailable_bytes']
  route = diagnostic.get('native_route_benchmark', {})
  previous = route.get('nexo_tactic128', {})
  prior = (inputs.get('prior_tactic128_artifact_present') is True
           or previous.get('receipt_present') is True)
  reasons = []
  if environment.get('vendor_reference_verified') is not True:
    reasons.append('vendor_source_unverified')
  if environment.get('integrated_source_review', {}).get('all_reviewed_integrated_sources_match') is not True:
    reasons.append('integrated_source_review_mismatch_or_unknown')
  if available is None or available < START_MIN:
    reasons.append('start_memory_reserve_not_confirmed')
  disk = inputs.get('free_disk_bytes')
  if type(disk) is not int or disk < DISK_MIN:
    reasons.append('disk_reserve_not_confirmed')
  if inputs.get('display_only_ncm_config') is not True:
    reasons.append('display_only_ncm_config_unverified')
  if inputs.get('original_metadata_matches') is not True:
    reasons.append('original_onnx_metadata_unverified')
  if inputs.get('prepatch_metadata_and_receipt_match') is not True:
    reasons.append('checked_prepatch_metadata_unverified')
  if prior:
    reasons.append('review_existing_tactic128_evidence_no_identical_retry')
  return {
    'status': 'blocked_preparation' if reasons else 'local_preconditions_observed_review_only',
    'blocking_reasons': reasons,
    'profile': {'workspace_mib': 256, 'optimization_level': 0, 'tactic_dram_mib': 128,
                'reuse_checked_prepatch': True, 'compilation_cache_disabled': True},
    'memory_start_bytes': START_MIN, 'runtime_floor_bytes': RUNTIME_FLOOR,
    'available_ram_bytes': available, 'disk_start_bytes': DISK_MIN,
    'inputs': inputs, 'prior_tactic128_evidence': previous,
    'private_timing_cache': cache_status,
    'retention_requires_successful_isolated_synthetic_inference': True,
    'retention_slot_observed_empty': cache_status.get('status') == 'missing',
    'fresh_offroad_guard_checked_by_this_report': False,
    'actual_onnx_integrity_verified_by_this_report': False,
    'existing_trial_keeps_services_running': True,
    'dynamic_workspace_configured': False, 'build_memory_fit_proven': False,
    'automatic_build_allowed': False, 'production_activation_allowed': False,
    'engine_build_attempted': False, 'services_changed': False,
  }


def report(root=ROOT):
  fingerprint = host_fingerprint()
  diagnostic = audit(root)
  environment = compare_environment(root, diagnostic=diagnostic)
  cache_status = inspect_slot(root / 'cache', fingerprint)
  result = plan(environment, fingerprint, cache_status)
  result['tactic128_preparation'] = tactic128_preparation(
    environment, fingerprint, tactic128_inputs(root), diagnostic, cache_status)
  result['integrated_source_review'] = environment['integrated_source_review']
  return result
