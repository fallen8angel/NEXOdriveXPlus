"""Read-only N16 build-host comparison. Never imports TensorRT or handles plans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint
from openpilot.tools.jetson.nexo_n16_upstream_audit import audit, read_bounded

GIB = 1024 ** 3
GUARD_FLOOR = 2 * GIB
IDENTITY_FIELDS = (
  ('machine',), ('device_model',), ('device_compatible',),
  ('kernel',), ('l4t',), ('libc',), ('cuda_version',),
  ('python_packages', 'tensorrt'),
  ('system_packages', 'nvidia-l4t-core'),
  ('system_packages', 'libnvinfer10'),
  ('system_packages', 'libnvonnxparsers10'),
  ('system_packages', 'cuda-cudart-12-6'),
)


def field(data, path):
  for key in path:
    if not isinstance(data, dict):
      return None
    data = data.get(key)
  return data


def positive_int(value):
  return value if type(value) is int and value > 0 else None


def identity_comparison(target, candidate):
  matches, different, unknown = [], [], []
  for path in IDENTITY_FIELDS:
    name = '.'.join(path)
    left, right = field(target, path), field(candidate, path)
    if path == ('libc',):
      valid = lambda v: isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) and x.strip() for x in v)
    else:
      valid = lambda v: isinstance(v, str) and bool(v.strip())
    if not valid(left) or not valid(right):
      unknown.append(name)
    elif left == right:
      matches.append(name)
    else:
      different.append(name)
  return {'matches': matches, 'different': different, 'unknown': unknown,
          'identity_fields_match': not different and not unknown}


def memory_evidence(history):
  """A guarded failure is a measured drop, never a completed build peak."""
  drops = []
  for record in history.values() if isinstance(history, dict) else ():
    if not isinstance(record, dict) or record.get('memory_evidence_consistent') is not True:
      continue
    initial = positive_int(record.get('initial_memavailable_bytes'))
    minimum = positive_int(record.get('minimum_memavailable_bytes'))
    drop = positive_int(record.get('observed_shared_memory_drop_bytes'))
    if initial and minimum and drop and initial - minimum == drop:
      drops.append(drop)
  largest = max(drops, default=None)
  return {'largest_observed_available_memory_drop_bytes': largest,
          'observed_drop_plus_existing_guard_bytes': largest + GUARD_FLOOR if largest else None,
          'guard_floor_bytes': GUARD_FLOOR,
          'required_ram_bytes_proven': False,
          'cuda_peak_measured': False,
          'note': 'Historical sampled system-wide drop plus reserve is a comparison threshold, not a build-memory requirement or success prediction.'}


def target_headroom(target, history):
  """Compare current RAM with observed guarded failures, never predict build fit."""
  total = positive_int(field(target, ('memory', 'MemTotal_bytes')))
  available = positive_int(field(target, ('memory', 'MemAvailable_bytes')))
  if total is None or available is None or available > total:
    available = None
  profiles = {}
  for name, record in sorted(history.items()) if isinstance(history, dict) else ():
    evidence = memory_evidence({'profile': record})
    threshold = evidence['observed_drop_plus_existing_guard_bytes']
    if threshold is None:
      continue
    profiles[name] = {
      'observed_drop_bytes': evidence['largest_observed_available_memory_drop_bytes'],
      'observed_drop_plus_guard_bytes': threshold,
      'current_margin_bytes': available - threshold if available is not None else None,
      'total_ram_margin_bytes': total - threshold if total is not None else None,
      'current_shortfall_bytes': max(0, threshold - available) if available is not None else None,
      'current_above_observed_threshold': available > threshold if available is not None else None,
    }
  if available is None:
    status = 'invalid_target_memory_sample'
  elif not profiles:
    status = 'no_verified_memory_history'
  elif not any(p['current_above_observed_threshold'] for p in profiles.values()):
    status = 'below_or_equal_all_observed_thresholds'
  elif all(p['current_above_observed_threshold'] for p in profiles.values()):
    status = 'above_all_observed_thresholds_not_build_fit'
  else:
    status = 'mixed_historical_thresholds_not_build_fit'
  return {'status': status, 'total_ram_bytes': total, 'available_ram_bytes': available,
          'verified_profile_count': len(profiles), 'profiles': profiles,
          'cache_or_swap_counted_as_extra_ram': False,
          'repeat_identical_build_recommended': False,
          'required_ram_bytes_proven': False, 'build_memory_fit_proven': False,
          'automatic_build_allowed': False, 'production_activation_allowed': False}


def compare(target, candidate, history):
  evidence = memory_evidence(history)
  target_ram = positive_int(field(target, ('memory', 'MemTotal_bytes')))
  candidate_ram = positive_int(field(candidate, ('memory', 'MemTotal_bytes')))
  available = positive_int(field(candidate, ('memory', 'MemAvailable_bytes')))
  threshold = evidence['observed_drop_plus_existing_guard_bytes']
  identity = identity_comparison(target, candidate)
  more_ram = candidate_ram > target_ram if candidate_ram and target_ram else None
  above = available > threshold if available and threshold else None
  if candidate_ram is None or (available is not None and available > candidate_ram):
    above = None
    available = None
  if identity['different']:
    status = 'different_environment_no_plan_transfer'
  elif identity['unknown']:
    status = 'incomplete_environment_no_plan_transfer'
  elif more_ram is True and above is True:
    status = 'candidate_for_further_offline_review_only'
  else:
    status = 'no_verified_additional_memory_headroom'
  return {'status': status, 'identity': identity, 'memory_evidence': evidence,
          'target_total_ram_bytes': target_ram, 'candidate_total_ram_bytes': candidate_ram,
          'candidate_available_ram_bytes': available, 'candidate_has_more_total_ram': more_ram,
          'candidate_above_historical_drop_plus_guard': above,
          'gpu_engine_compatibility_verified': False, 'engine_transfer_approved': False,
          'automatic_build_allowed': False, 'production_activation_allowed': False}


def report(candidate=None, *, target=None, diagnostic=None):
  target = host_fingerprint() if target is None else target
  diagnostic = audit() if diagnostic is None else diagnostic
  route = diagnostic.get('native_route_benchmark', {})
  result = {'scope': 'read_only_host_comparison_not_engine_or_vehicle_approval',
            'target': target, 'vendor_reference_verified': diagnostic.get('vendor_reference_verified') is True,
            'parser_heap_reclaim_observed': route.get('parser_memory_probe', {}).get('heap_reclaim_observed'),
            'upstream_documented_evidence': route.get('upstream_documented_evidence'),
            'upstream_success_host_identity_verified': False,
            'memory_evidence': memory_evidence(route.get('whole_model_memory_history', {})),
            'target_headroom': target_headroom(target, route.get('whole_model_memory_history', {})),
            'latest_route_decision': route.get('next_step'),
            'host_allocator_comparison': route.get('host_allocator_comparison'),
            'whole_model_memory_history': route.get('whole_model_memory_history', {}),
            'jetpack_hardware_compatibility_mode_supported': False,
            'candidate': None, 'engine_transfer_approved': False,
            'automatic_build_allowed': False, 'production_activation_allowed': False}
  if candidate is not None:
    result['candidate'] = compare(target, candidate, route.get('whole_model_memory_history', {}))
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--candidate', type=Path,
                    help='Local JSON produced by --fingerprint on a candidate host; no network access')
  mode.add_argument('--fingerprint', action='store_true',
                    help='Print only this host identity and RAM snapshot; no build or audit')
  mode.add_argument('--summary', action='store_true',
                    help='Print a compact local RAM and next-route evidence report')
  mode.add_argument('--environment', action='store_true',
                    help='Read-only Carrot boot vs NEXO trial source and service comparison')
  mode.add_argument('--boot-plan', action='store_true',
                    help='Non-executing Carrot-style boot probe preparation contract')
  args = parser.parse_args()
  if args.boot_plan:
    from openpilot.tools.jetson.nexo_n16_boot_plan import report as boot_report
    print(json.dumps(boot_report(), ensure_ascii=False, indent=2))
    return
  if args.environment:
    from openpilot.tools.jetson.nexo_n16_build_environment import compare_environment
    print(json.dumps(compare_environment(), ensure_ascii=False, indent=2))
    return
  if args.fingerprint:
    print(json.dumps(host_fingerprint(), ensure_ascii=False, indent=2))
    return
  candidate = None
  if args.candidate is not None:
    candidate = json.loads(read_bounded(args.candidate, limit=256 * 1024))
    if not isinstance(candidate, dict):
      parser.error('candidate must be a fingerprint JSON object')
  result = report(candidate)
  if args.summary:
    keys = ('scope', 'vendor_reference_verified', 'memory_evidence', 'target_headroom',
            'latest_route_decision', 'host_allocator_comparison', 'engine_transfer_approved',
            'automatic_build_allowed', 'production_activation_allowed')
    result = {key: result[key] for key in keys}
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
  main()
