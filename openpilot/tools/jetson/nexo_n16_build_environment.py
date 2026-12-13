"""Read-only comparison of the reviewed Carrot boot build and NEXO trial.

No TRT/ONNX imports, engine reads, service changes, downloads or build requests.
Source observations are pinned, not a claim about the exact successful device.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
from openpilot.tools.jetson.nexo_n16_upstream_audit import (
  ROOT, VENDOR, BLOBS, OPENPILOT_BLOBS, REVIEWED_CARROT_WIP, blob_id, read_bounded, audit,
)

MIB = 1024 ** 2
GIB = 1024 ** 3
REFERENCE = REVIEWED_CARROT_WIP
REFERENCE_FILES = {
  'tools/jetlink/boot_update.py': 'f93a4ed9ab05462e2aebc4542f8abe77b6f10c68',
  'tools/jetlink/update_host.py': '4e21560e1514e26fac9d162d70bd8ef1879ee5de',
  'tools/jetlink/probe_release.py': 'bef60b446896388feac6babfddc63079260ca289',
  'docs/jetson_n16_integration_20261020.md': '14e61e6f6d74c7fdf19bf107b4a1a04a1b599bbb',
  **{'third_party/jetlink/jetlink/' + k: v for k, v in OPENPILOT_BLOBS.items()},
  'third_party/jetlink/jetlink/server/platform.py': '9d27fcc1a30efd665c3d16f7b8f1090a7c797ab6',
  'third_party/jetlink/jetlink/server/cache.py': 'c64100e418fd1593a60e0fb83baa1efc117b4ecb',
  'third_party/jetlink/jetlink/server/backends/trt/__init__.py': 'a8d9fe21c47228512105ae6188b53d358d5feb49',
}
NEXO_REVIEWED = '9015e2c9d554aab2dec39fb18e51c7d9f5ac5897'
NEXO_FILES = {
  'openpilot/tools/jetson/protected_install.py': 'c009a6cd120ef7ac11ed3b11c9fd194961d17b07',
  'openpilot/tools/jetson/nexo_n16_trt_trial.py': 'cc0066874493d54196820f089157369c952577ac',
  'openpilot/tools/jetson/offline_boot_hook.py': '0126256188edab2f598fff80ce662f9aa7165aa0',
}
SERVICES = ('carrot-jetlink.service', 'carrot-jetlink-hud.service',
            'carrot-jetlink-boot-display.service', 'carrot-jetlink-xorg.service',
            'carrot-jetlink-wifi.service', 'nexo-jetson-ncm.service')
PROPERTIES = ('LoadState', 'ActiveState', 'SubState', 'MainPID', 'MemoryCurrent')
CACHE_LIMIT = 256


def source_identity(path, expected):
  try:
    actual = blob_id(read_bounded(path))
  except (OSError, ValueError):
    actual = None
  return {'expected_blob': expected, 'installed_blob': actual,
          'matches': actual == expected if actual is not None else None}


def workspace_preview(memory):
  """Evaluate the upstream formula only; never configure a real builder."""
  total = memory.get('MemTotal_bytes')
  available = memory.get('MemAvailable_bytes')
  valid = (type(total) is int and type(available) is int and 0 < available <= total)
  preview = max(256 * MIB, min(4 * GIB, int(available * 0.4))) if valid else None
  return {'input_memavailable_bytes': available if valid else None,
          'carrot_formula_preview_bytes': preview, 'nexo_fixed_workspace_bytes': 256 * MIB,
          'workspace_is_not_total_memory_limit': True,
          'actual_successful_carrot_workspace_bytes': None,
          'cache_or_swap_added_to_memavailable': False, 'build_memory_fit_proven': False}


def parse_service(stdout):
  values = {}
  for line in stdout.splitlines():
    key, sep, value = line.partition('=')
    if sep and key in PROPERTIES:
      values[key] = value
  def number(key):
    value = values.get(key, '')
    if not re.fullmatch(r'[0-9]{1,20}', value):
      return None
    n = int(value)
    return n if 0 <= n < 2**64 - 1 else None
  def state(key):
    value = values.get(key, '')
    return value if re.fullmatch(r'[a-z][a-z-]{0,31}', value) else None
  return {'load_state': state('LoadState'), 'active_state': state('ActiveState'),
          'sub_state': state('SubState'), 'main_pid': number('MainPID'),
          'memory_current_bytes': number('MemoryCurrent')}


def service_snapshot(run=subprocess.run):
  result = {}
  for unit in SERVICES:
    try:
      reply = run(['systemctl', 'show', '--no-pager', *('--property=' + p for p in PROPERTIES), unit],
                  capture_output=True, text=True, timeout=3, check=False)
      result[unit] = (parse_service(reply.stdout[:4096]) if reply.returncode == 0
                      else {'observation': 'unavailable'})
    except (OSError, subprocess.TimeoutExpired):
      result[unit] = {'observation': 'unavailable'}
  return result


def timing_inventory(directory):
  """Metadata-only inventory; never deserialize, copy or validate a timing cache."""
  count = total = scanned = device_keys = 0
  truncated = False
  try:
    if directory.is_symlink() or not directory.is_dir():
      raise ValueError('missing or unsafe cache directory')
    with os.scandir(directory) as entries:
      for entry in entries:
        if scanned >= CACHE_LIMIT:
          truncated = True
          break
        scanned += 1
        if re.fullmatch(r'timing\.[A-Za-z0-9_.-]{1,160}\.cache', entry.name) and entry.is_file(follow_symlinks=False):
          count += 1
          if entry.name == 'timing.trt10.3.0.Orin-sm87.cache':
            device_keys += 1
          total += entry.stat(follow_symlinks=False).st_size
    status = 'partial' if truncated else 'observed'
  except (OSError, ValueError):
    status = 'unavailable'
  return {'status': status, 'entries_scanned': scanned, 'candidate_count': count,
          'candidate_bytes': total, 'truncated': truncated,
          'trt103_orin_sm87_filename_present': bool(device_keys) if status == 'observed' else None,
          'content_or_compatibility_verified': False, 'reuse_approved': False}


def compare_environment(root=ROOT, *, memory=None, services=None, diagnostic=None):
  diagnostic = audit(root) if diagnostic is None else diagnostic
  memory = meminfo_bytes() if memory is None else memory
  services = service_snapshot() if services is None else services
  release = root / 'current'
  vendor = {**BLOBS, 'server/platform.py': REFERENCE_FILES['third_party/jetlink/jetlink/server/platform.py']}
  installed = {name: {**source_identity(release / VENDOR / name, expected),
                      'carrot_wip_blob': REFERENCE_FILES.get('third_party/jetlink/jetlink/' + name)}
               for name, expected in vendor.items()}
  local = {name: source_identity(release / name, expected) for name, expected in NEXO_FILES.items()}
  route = diagnostic.get('native_route_benchmark', {})
  histories = route.get('whole_model_memory_history', {})
  profiles = {}
  for name, record in histories.items():
    if isinstance(record, dict) and record.get('memory_evidence_consistent') is True:
      profiles[name] = {key: record.get(key) for key in (
        'initial_memavailable_bytes', 'minimum_memavailable_bytes',
        'observed_shared_memory_drop_bytes', 'maximum_builder_rss_bytes_sampled',
        'timing_cache_reuse_verified', 'required_ram_bytes_proven', 'tactic_pressure', 'refit_window',
        'largest_ram_drop', 'falling_rss_drop', 'trt_requests', 'pressure_trim_candidate')}
  charges = [services.get(unit, {}).get('memory_current_bytes') for unit in SERVICES[:2]]
  both_observed = all(type(n) is int and n >= 0 for n in charges)
  lean = route.get('lean_trials', {})
  baseline = profiles.get('lean_builder', {})
  comparison = profiles.get('lean_opt3', {})
  differences = {}
  for field in ('initial_memavailable_bytes', 'minimum_memavailable_bytes', 'maximum_builder_rss_bytes_sampled'):
    if type(baseline.get(field)) is int and type(comparison.get(field)) is int:
      differences[field] = comparison[field] - baseline[field]
  have_lean = any(v.get('receipt_present') for v in lean.values())
  return {
    'scope': 'read_only_carrot_boot_vs_nexo_offline_trial_not_build_authorization',
    'carrot_reference': {'repository': 'ajouatom/openpilot', 'commit': REFERENCE,
                         'files': REFERENCE_FILES},
    'nexo_reference': {'commit': NEXO_REVIEWED, 'installed_source_identity': local,
                       'all_reviewed_local_sources_match': all(v['matches'] is True for v in local.values())},
    'installed_vendor_identity': installed,
    'vendor_reference_verified': diagnostic.get('vendor_reference_verified') is True,
    'model': {'experiment_sha256': diagnostic.get('experiment_model_sha256'),
              'installed_package_sha256': diagnostic.get('installed_package_model_sha256'),
              'carrot_documented_evidence': route.get('upstream_documented_evidence'),
              'successful_host_ram_or_peak_verified': False},
    'reviewed_source_differences': {
      'carrot_boot_probe': {'inference_and_hud_required_stopped': True,
                            'uses_engine_host_and_cache': True, 'finite_recurrent_frames': 3,
                            'workspace': 'dynamic_memavailable_40_percent_256_to_4096_mib',
                            'optimization_level': 3, 'timing_cache': 'version_and_device_keyed_reuse',
                            'same_nexo_2gib_guard_established': False},
      'nexo_protected_installer': {'also_stops_inference_and_hud': True,
                                   'display_only_probe_does_not_build_n16': True},
      'nexo_n16_trial': {'requires_offroad_and_external_ai_off': True,
                         'keeps_services_running': True, 'runtime_guard_bytes': 2 * GIB,
                         'workspace_bytes': 256 * MIB, 'timing_cache': 'private_scratch_no_reuse',
                         'onnx_prepatch': 'isolated_or_verified_reuse',
                         'engine_activation': False},
      'reviewed_vendor_builder_difference': 'plan_and_metadata_durability_not_a_new_memory_algorithm',
      'platform_source_expected_identical': True,
      'n16_patch_port_equivalence_measured': False,  # This local inventory does not run ONNX.
      'independent_arm64_full_graph': {'actions_run': 49037285303,
                                       'tested_commit': '5110efe44c93b37957ca0edeb1ddcd6ce42ecf5e',
                                       'serialized_bytes_matched': True, 'gpu_parity_verified': False},
    },
    'workspace_comparison': workspace_preview(memory),
    'current_memory': memory, 'current_services': services,
    'jetlink_and_hud_cgroup_bytes': sum(charges) if both_observed else None,
    'service_memory_is_cgroup_charge_not_reclaimable_ram': True,
    'service_stop_memory_savings_proven': False,
    'timing_cache_inventory': timing_inventory(root / 'cache/engines'),
    'historical_guarded_profiles': profiles,
    'lean_trials': lean, 'opt3_minus_opt0_guard_samples_bytes': differences,
    'memory_savings_proven': False,
    'next_step': (route.get('next_step') if have_lean else
                  'review_measured_service_baseline_and_candidate_cache_identity_before_new_build_design'),
    'matched_success_environment_verified': False, 'services_changed': False,
    'engine_build_attempted': False, 'automatic_build_allowed': False,
    'engine_transfer_approved': False, 'production_activation_allowed': False,
  }
