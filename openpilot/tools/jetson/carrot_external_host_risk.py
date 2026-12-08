"""Passive host evidence for the existing guarded Light speed 2 audit."""
import re
import subprocess

from openpilot.tools.jetson.carrot_external_catalog import candidate


def power_mode(run=subprocess.run):
  result = {'state': 'unavailable', 'mode_name': None, 'mode_id': None,
            'maxn_super_observed': False, 'power_mode_changed': False}
  try:
    reply = run(['/usr/sbin/nvpmodel', '-q'], capture_output=True, text=True, timeout=3, check=False)
  except (OSError, subprocess.TimeoutExpired, UnicodeError):
    return result
  if reply.returncode != 0 or len(reply.stdout) > 4096:
    return result
  match = re.fullmatch(r'\s*NV Power Mode:\s*([A-Za-z0-9_-]{1,64})[ \t]*\r?\n[ \t]*([0-9]{1,3})\s*', reply.stdout)
  if match is None:
    return result
  name, mode_id = match.groups()
  return {**result, 'state': 'observed', 'mode_name': name, 'mode_id': int(mode_id),
          'maxn_super_observed': name == 'MAXN_SUPER'}


def upstream_risk():
  sizes = {name: candidate(name)[1]['nbytes'] for name in ('n16', 'light-speed', 'light-speed-2')}
  return {
    'reference_commit': '0502bff33bffa1a0ab78486848ce733b3d5d2a34',
    'model_onnx_bytes': sizes,
    'smallest_onnx': min(sizes, key=sizes.get),
    'minimum_build_peak_ram_model_verified': False,
    'light2_cold_build_success_verified': False,
    'light2_successful_donor_board_verified': False,
    'light2_successful_donor_cache_verified': False,
    'fairy_tale': {'document': 'docs/fairy_tale_model_review_20261119.md',
                   'blob': '166f2ff92308e1ff5b920a240a2fd3042bf35bd1',
                   'board': 'Orin Nano 8GB', 'power_mode': 'MAXN_SUPER',
                   'nvmap_error_12_observed': True, 'ssh_heartbeat_timeout_observed': True,
                   'interrupted_staged_plan_bytes': 534724608,
                   'completed_atomic_plan_verified': False, 'inference_verified': False,
                   'same_cause_as_nexo_pmu_timeout_verified': False},
    'upstream_fallback': {'model_blob': '414e4b954d27752a994b5f9f707fc2da4cfee842',
                          'join_blob': '7df95a84c38f2142b39b7de2562403aa0aa65f94',
                          'selfdrived_blob': '988881a2814b8add97b939d055186ec506702a2f',
                          'reference_only': True, 'ported_to_vehicle_control': False},
    'retry_authorized': False, 'production_activation_allowed': False,
  }


def next_diagnostic(seed, memory, console, power):
  blockers = []
  if seed.get('state') != 'identity_observed':
    blockers.append('local_timing_seed_missing_or_unverified')
  if memory.get('start_reserve_observed_at_both_endpoints') is not True:
    blockers.append('initial_memory_reserve_not_observed')
  if power.get('state') != 'observed':
    blockers.append('power_mode_unknown')
  if console.get('available') is not True:
    blockers.append('prior_console_unavailable')
  elif any(console.get(k) is True for k in ('gpu_pmu_timeout_observed', 'kernel_restart_observed',
                                           'nvmap_error_12_observed', 'kernel_oom_observed')):
    blockers.append('previous_gpu_memory_or_restart_evidence_requires_review')
  return {'observations_requiring_review': blockers,
          'host_stability_verified': False, 'timing_cache_compatibility_verified': False,
          'retry_authorized': False, 'next_step': 'manual_review_of_passive_evidence',
          'automatic_power_or_service_change': False}
