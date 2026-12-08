"""Read-only inventory of the reviewed upstream external models. No device selection."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_registry import hash_matches, load_registry

SNAPSHOT = Path(__file__).with_name('carrot_external_catalog.json')


def read_catalog():
  catalog = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
  n16, _ = load_registry()
  if catalog['contracts'][catalog['models']['n16']['onnx_sha256']] != n16:
    raise ValueError('Upstream N16 differs from the reviewed NEXO research contract')
  return catalog


def inventory():
  from openpilot.tools.jetson.manage import summarize_external_catalog
  return summarize_external_catalog(read_catalog())


def candidate(key):
  catalog = read_catalog()
  item = catalog['models'].get(key)
  if not item or item['retired']:
    raise ValueError('Unknown or retired upstream candidate')
  return catalog, catalog['contracts'][item['onnx_sha256']]


# Only fixed historical receipts of whole-model builds. They never authorize a retry.
WHOLE_BUILD_PROFILES = ('3', '3-tactic128', '3-cache-pair', '3-heap-trim',
                        'workspace-140', 'native-140', 'native-split-140', 'native-seeded-140', 'native-cold512-140', 'native-donor-seeded-140')


def whole_build_history(root, spec):
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  from openpilot.tools.jetson.nexo_n16_trt_trial import MEMORY_FLOOR
  rows = {}
  for name in WHOLE_BUILD_PROFILES:
    result = read_report(root / 'cache' / f'nexo-carrot-light-speed-2-{name}-result.json')
    if not result or result.get('model_sha256') != spec['sha256']:
      rows[name] = {'state': 'unconfirmed'}
      continue
    profile = result.get('builder_profile')
    available = result.get('minimum_memory_available_bytes')
    memory_stop = (result.get('state') == 'failed'
                   and result.get('phase') in ('trt_build', 'trt_cold')
                   and (result.get('stop_reason') == 'host_memory_guard'
                        or result.get('error') == 'RuntimeError: N16 trial memory reserve below 2 GiB; stopping')
                   and type(available) is int and 0 <= available < MEMORY_FLOOR)
    rows[name] = {'state': result.get('state'), 'phase': result.get('phase'),
                  'elapsed_s': result.get('elapsed_s'), 'minimum_available_bytes': available,
                  'memory_guard_stop': memory_stop,
                  'builder_commit': profile.get('upstream') if isinstance(profile, dict) else None,
                  'gpu_inference_verified': result.get('gpu_inference_verified') is True,
                  'historical_only': True}
  count = sum(row.get('memory_guard_stop') is True for row in rows.values())
  return {'profiles': rows, 'memory_guard_stops': count, 'runtime_floor_bytes': MEMORY_FLOOR,
          'native_memory_stop_observed': any(rows[key].get('memory_guard_stop') is True
                                             for key in ('native-140', 'native-split-140', 'native-seeded-140', 'native-cold512-140', 'native-donor-seeded-140')),
          'oom_confirmed': False, 'retry_authorized': False}


def reset_evidence(pstore=Path('/sys/fs/pstore')):
  """Passive prior-console classification, never infer PMU timeout caused reboot."""
  try:
    from openpilot.tools.jetson.nexo_n16_upstream_audit import read_bounded
    raw = read_bounded(pstore / 'console-ramoops-0', limit=1 << 20)
  except (OSError, ValueError):
    return {'available': False, 'reboot_cause_confirmed': False}
  lines = raw.decode(errors='replace').splitlines()
  pmu = [i for i, line in enumerate(lines) if 'nvgpu:' in line and 'PMU wait timeout expired' in line]
  reboot = [i for i, line in enumerate(lines) if 'reboot: Restarting system' in line]
  nvmap = [i for i, line in enumerate(lines) if 'NvMapMemAllocInternalTagged:' in line and re.search(r'\berror 12\b', line)]
  oom = [i for i, line in enumerate(lines) if 'Out of memory: Killed process' in line or 'oom-kill:' in line]
  return {'available': True, 'gpu_pmu_timeout_observed': bool(pmu),
          'nvmap_error_12_observed': bool(nvmap), 'kernel_oom_observed': bool(oom),
          'nvmap_precedes_restart_in_console': bool(nvmap and reboot and nvmap[-1] < reboot[-1]),
          'same_cause_as_upstream_failure_verified': False,
          'kernel_restart_observed': bool(reboot),
          'pmu_precedes_restart_in_console': bool(pmu and reboot and pmu[-1] < reboot[-1]),
          'reboot_cause_confirmed': False, 'raw_console_exported': False}


def upstream_comparison(root):
  """Read-only upstream-first evidence. No network download, CUDA load or activation."""
  from openpilot.tools.jetson.carrot_external_native import UPSTREAM, SOURCES, SOURCE_DIGEST, source_digest
  from openpilot.tools.jetson.carrot_external_plan import inventory
  from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint
  catalog, spec = candidate('light-speed-2')
  model = catalog['models']['light-speed-2']
  descriptor = json.loads((SOURCES.parent / 'light2-release.json').read_text(encoding='utf-8'))
  contract_match = (descriptor['source_commit'] == UPSTREAM == model['runtime_commit']
                    and descriptor['model']['sha256'] == spec['sha256']
                    and descriptor['model']['size'] == spec['nbytes']
                    and descriptor['model']['url'] == model['onnx_url']
                    and descriptor['runtime'] == model['runtime'])
  host = host_fingerprint()
  packages = host.get('system_packages', {})
  l4t = packages.get('nvidia-l4t-core')
  trt = packages.get('libnvinfer10')
  runtime = descriptor['runtime']
  matches = {'arch': host.get('machine') == runtime['arch'],
             'l4t_package': isinstance(l4t, str) and l4t.startswith(runtime['l4t'] + '-'),
             'tensorrt_package': isinstance(trt, str) and (trt == runtime['tensorrt'] or
                                                          trt.startswith(runtime['tensorrt'] + '.')
                                                          or trt.startswith(runtime['tensorrt'] + '-'))}
  try:
    source_match = source_digest(SOURCES) == SOURCE_DIGEST
  except (OSError, ValueError):
    source_match = False
  plans = inventory(root)
  history = whole_build_history(root, spec)
  next_step = ('inspect_independently_attested_plan' if plans.get('claimed_model_matches', 0) else
               'obtain_compatible_verified_producer_plan_or_new_memory_evidence' if history['native_memory_stop_observed'] else
               'review_whole_builder_history')
  return {'strategy': 'upstream_first', 'upstream_model_commit': UPSTREAM,
          'release_descriptor': descriptor, 'descriptor_matches_catalog': contract_match,
          'descriptor_signature_verified_here': False, 'bundle_downloaded_or_inspected': False,
          'reviewed_native_source_matches': source_match, 'host': host, 'runtime_package_matches': matches,
          'existing_plan_inventory': plans, 'whole_build_history': history, 'next_step': next_step,
          'previous_console_evidence': reset_evidence(),
          'runtime_bundle_audit_available': True,
          'native_seeded_research_available': True,
          'native_seeded_research_requires_accepted_private_seed': True,
          'native_cold512_research_available': True,
          'native_cold512_automatic_retry_allowed': False,
          'bundle_audit_command': '--audit-runtime-bundle',
          'recommended_order': ['compare_native_runtime_and_host', 'verify_producer_attested_existing_plan_if_available',
                                'review_native_whole_builder_failure_before_retry',
                                'keep_split_research_as_fallback'],
          'production_activation_allowed': False, 'gpu_build_authorized': False,
          'read_only': True, 'hardware_compatibility_verified': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--candidate')
  parser.add_argument('--verify-model', type=Path)
  args = parser.parse_args()
  if bool(args.candidate) != bool(args.verify_model):
    parser.error('--candidate and --verify-model must be supplied together')
  if not args.candidate:
    print(json.dumps(inventory(), indent=2))
    return 0
  catalog, spec = candidate(args.candidate)
  verified = hash_matches(args.verify_model, sha256=spec['sha256'], nbytes=spec['nbytes'])
  print(json.dumps({'candidate': args.candidate, 'upstream_commit': catalog['commit'], 'expected_sha256': spec['sha256'],
                    'file_verified': verified, 'scope': 'local_file_identity_only'}))
  return int(not verified)


if __name__ == '__main__':
  raise SystemExit(main())
