"""Light speed 2 host baseline, without starting a GPU workload or changing services."""
import hashlib
import os
from pathlib import Path
import time

from openpilot.tools.jetson import nexo_n16_build_environment as baseline
from openpilot.tools.jetson.carrot_external_catalog import candidate, whole_build_history, reset_evidence
from openpilot.tools.jetson.carrot_external_host_risk import power_mode, upstream_risk, next_diagnostic
from openpilot.tools.jetson.carrot_external_native import SOURCES, SOURCE_DIGEST, UPSTREAM, source_digest
from openpilot.tools.jetson.carrot_external_plan import directory, regular
from openpilot.tools.jetson.carrot_external_stage import protected_data
from openpilot.tools.jetson.carrot_external_timing import NAME, MAX_BYTES
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR, snapshot

CARROT_REFERENCE = '0502bff33bffa1a0ab78486848ce733b3d5d2a34'
BOOT_ID = Path('/proc/sys/kernel/random/boot_id')

# Exact carrot-wip source objects, not a claim that these features executed.
RUNTIME_BLOBS = {
  'engine.py': 'fae6aebb3c527837797a7ab10c3b5eeb659dfe42',
  'device_state.py': '6ef4665a2a743e5bdd32a5d1d5387ef4dfff9ae6',
  'state_buffers.py': '5a8069930dc9dd661dee83bc41f16cb19edad391',
  'cudart.py': 'a65152a7448e4d2d0ef4fc401e887a915e70efc8',
}


def runtime_source_comparison(release):
  vendor = release / baseline.VENDOR / 'server/backends/trt'
  return {'reference_commit': CARROT_REFERENCE,
          'installed_sources': {name: baseline.source_identity(vendor / name, blob)
                                for name, blob in RUNTIME_BLOBS.items()},
          'cuda_graph_anchor_checked_in_existing_replay_code': True,
          'full_state_cpu_gpu_comparison_required': True,
          'device_state_reuse_requires_separate_parity_validation': True,
          'cuda_graph_runtime_verified_here': False,
          'device_state_runtime_verified_here': False,
          'paced_20hz_verified_here': False,
          'physical_hud_verified_here': False,
          'vehicle_control_allowed': False}


def timing_seed_identity(root):
  """Hash only the existing device-keyed timing seed, not plans or model weights."""
  result = {'name': NAME, 'state': 'unavailable', 'sha256': None, 'bytes': None,
            'compatibility_verified': False, 'tactic_hits_measured': False, 'reuse_approved': False}
  try:
    with directory(root, 'cache/engines') as parent, regular(parent, NAME, MAX_BYTES) as stream:
      before = os.fstat(stream.fileno())
      h = hashlib.sha256()
      remaining = before.st_size
      while remaining:
        data = stream.read(min(1 << 20, remaining))
        if not data:
          raise ValueError('truncated timing seed')
        remaining -= len(data)
        h.update(data)
      after = os.fstat(stream.fileno())
      current = os.stat(NAME, dir_fd=parent, follow_symlinks=False)
      identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
      if stream.read(1) or identity(before) != identity(after) or identity(before) != identity(current):
        raise ValueError('timing seed changed during observation')
      result.update(state='identity_observed', bytes=before.st_size, sha256=h.hexdigest())
  except FileNotFoundError:
    result['state'] = 'absent'
  except (OSError, ValueError):
    result['state'] = 'unreadable_or_unsafe'
  return result


def memory_comparison(before, after, history):
  previews = [baseline.workspace_preview(m) for m in (before, after)]
  valid = [p['input_memavailable_bytes'] for p in previews]
  lowest = min(valid) if all(v is not None for v in valid) else None
  stops = {}
  for name, row in history['profiles'].items():
    if row.get('memory_guard_stop') is True:
      stops[name] = RUNTIME_FLOOR - row['minimum_available_bytes']
  return {'before': before, 'after': after, 'minimum_endpoint_available_bytes': lowest,
          'start_reserve_bytes': START_MIN, 'runtime_floor_bytes': RUNTIME_FLOOR,
          'start_reserve_observed_at_both_endpoints': lowest is not None and lowest >= START_MIN,
          'current_workspace_preview': previews[-1], 'historical_guard_shortfall_bytes': stops,
          'shortfall_is_not_required_extra_ram': True, 'build_memory_fit_proven': False,
          'cache_or_swap_added_to_ram': False, 'continuous_memory_observation': False}


def compare(root, guard):
  """Reuse existing service/Workspace diagnostics, under the established Offroad guard."""
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  release = (root / 'current').resolve(strict=True)
  config = root / 'updates/nexo-ncm.json'
  original = baseline.read_bounded(config)
  import json
  setting = json.loads(original)
  if setting.get('display_only') is not True or setting.get('transport') != 'ncm-tcp':
    raise ValueError('Display Only NCM installation required')
  boot = BOOT_ID.read_text().strip()
  started = time.monotonic()
  before = snapshot()
  services = baseline.service_snapshot()
  seed = timing_seed_identity(root)
  _, spec = candidate('light-speed-2')
  history = whole_build_history(root, spec)
  reset = reset_evidence()
  try:
    source_match = source_digest(SOURCES) == SOURCE_DIGEST
  except (OSError, ValueError):
    source_match = False
  runtime = runtime_source_comparison(release)
  power = power_mode()
  risk = upstream_risk()
  after = snapshot()
  if (getattr(guard, 'live_state', guard)() is not True or BOOT_ID.read_text().strip() != boot
      or (root / 'current').resolve() != release or baseline.read_bounded(config) != original):
    raise RuntimeError('Offroad or installation identity changed during observation')
  memory = memory_comparison(before, after, history)
  boot_services = ('carrot-jetlink.service', 'carrot-jetlink-hud.service')
  inactive = all(services.get(unit, {}).get('active_state') == 'inactive' for unit in boot_services)
  return {'scope': 'light2_read_only_build_environment', 'boot_id': boot,
          'elapsed_s': round(time.monotonic() - started, 3), 'model_sha256': spec['sha256'],
          'carrot_reference': {'commit': CARROT_REFERENCE, 'signed_builder_commit': UPSTREAM,
                               'update_host_blob': '4e21560e1514e26fac9d162d70bd8ef1879ee5de',
                               'probe_release_blob': 'bef60b446896388feac6babfddc63079260ca289',
                               'builder_blob': 'cd750be7aa5fa4639451d03346f1797950458270',
                               'usb_boot_gate_verifies_release_not_engine': True,
                               'normal_server_builds_on_request': True,
                               'legacy_activation_probe_requires_inference_hud_stopped': True,
                               'uses_separate_probe_before_activation': True,
                               'finite_recurrent_probe_frames': 3,
                               'documented_build_seconds': 47.0,
                               'successful_build_available_ram_bytes': None,
                               'successful_build_workspace_bytes': None,
                               'successful_build_timing_cache_hit': None},
          'reviewed_native_source_matches': source_match, 'memory': memory,
          'services': services, 'inference_hud_inactive_observed': inactive,
          'service_memory_is_cgroup_charge_not_reclaimable_ram': True,
          'service_stop_memory_savings_proven': False,
          'timing_seed': seed, 'whole_build_history': history,
          'runtime_source_comparison': runtime,
          'previous_console_evidence': reset,
          'power_mode': power, 'upstream_risk_reference': risk,
          'host_review': next_diagnostic(seed, memory, reset, power),
          'matched_success_environment_verified': False, 'services_changed': False,
          'cache_changed': False, 'engine_build_attempted': False,
          'gpu_build_authorized': False, 'gpu_inference_verified': False,
          'production_activation_allowed': False,
          'next_step': 'review_boot_baseline_and_seed_before_any_new_build'}
