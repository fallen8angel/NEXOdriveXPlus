"""Offline analysis of exported Light2 memory timeline and receipt.

Reuses the existing supervisor and sampled TRT phase markers. A marker
indicates the last observed phase start, not the active phase or a CUDA peak.
No device access, builder invocation, environment modification or inference.
"""
import argparse
import json
import math
import os
from pathlib import Path

from openpilot.tools.jetson.carrot_light2_native_evidence import MODEL_SHA, summarize
from openpilot.tools.jetson.carrot_light2_donor_handoff import fingerprint
from openpilot.tools.jetson.nexo_n16_diagnostics import MAX_SAMPLES

LIMIT = 1 << 20
FIELDS = ('MemAvailable_bytes', 'builder_rss_bytes', 'builder_rss_highwater_bytes',
          'builder_RssAnon_bytes', 'builder_RssFile_bytes', 'CmaFree_bytes')


def amount(row, field):
  value = row.get(field)
  if field.startswith('builder_') and row.get('builder_rss_observed') is not True:
    return None
  return value if type(value) is int and 0 <= value < 1 << 64 else None


def timestamp(value):
  return type(value) in (int, float) and 0 <= value < 1e12 and math.isfinite(value)


def marker(value):
  if not isinstance(value, dict):
    return None
  name, parent, stamp = (value.get(k) for k in ('name', 'parent', 'observed_monotonic'))
  if not isinstance(name, str) or not 0 < len(name) <= 160 or not isinstance(parent, str) or len(parent) > 160 or not timestamp(stamp):
    return None
  return name, parent, stamp


def stats(rows):
  result = {}
  for field in FIELDS:
    values = [amount(row, field) for row in rows]
    known = [v for v in values if v is not None]
    result[field] = {'samples': len(known), 'minimum': min(known) if known else None,
                     'maximum': max(known) if known else None,
                     'endpoint_delta': None if values[0] is None or values[-1] is None else values[-1] - values[0]}
  return result


def marker_runs(pairs):
  """Aggregate contiguous samples by marker name, without proving active phase.

  Do not bridge gaps in source sample order. Each pair includes an ordinal
  assigned by the caller, and changes in parent or name break the run.
  """
  runs = []
  current = []
  previous = None
  for m, row in pairs:
    key = (m[0], m[1])
    ordinal = row['_evidence_ordinal']
    if current and (key != previous or ordinal != current[-1]['_evidence_ordinal'] + 1):
      runs.append((previous, current))
      current = []
    current.append(row)
    previous = key
  if current:
    runs.append((previous, current))
  result = []
  for key, rows in runs:
    memory = stats(rows)
    # A simultaneous endpoint difference is descriptive only: shared RAM,
    # RSS and CMA overlap and their deltas cannot be summed.
    result.append({'name': key[0], 'parent': key[1], 'samples': len(rows),
                   'first_wall_sample': rows[0]['elapsed_wall_unix'],
                   'last_wall_sample': rows[-1]['elapsed_wall_unix'],
                   'memory': memory})
  result.sort(key=lambda run: (run['memory']['MemAvailable_bytes']['minimum'] is None,
                               run['memory']['MemAvailable_bytes']['minimum'] or 0))
  return {'runs': result, 'active_phase_verified': False,
          'allocation_cause_confirmed': False}


def analyze(profile, receipt, timeline):
  if profile not in ('workspace-140', 'native-cold512-140'):
    raise ValueError('Only profiles with existing supervisor subphase sampling are supported')
  evidence = summarize(profile, receipt)
  if receipt.get('model_sha256') != MODEL_SHA:
    raise ValueError('Unexpected model')
  if (timeline.get('schema_version') != 1 or timeline.get('scope') != 'read_only_shared_RAM_samples_not_cuda_peak'
      or timeline.get('cuda_memory_peak_verified') is not False):
    raise ValueError('Unexpected timeline scope')
  samples, taken = timeline.get('samples'), timeline.get('samples_taken')
  if (not isinstance(samples, list) or len(samples) > MAX_SAMPLES or type(taken) is not int
      or taken < len(samples) or any(not isinstance(row, dict) for row in samples)):
    raise ValueError('Malformed or oversized timeline')
  # No direct join between wall clock and monotonic clock. The supervisor
  # embedded the marker in each sample itself. Separate disjoint segments.
  history = receipt.get('trt_subphase_history', [])
  if not isinstance(history, list) or len(history) > 128:
    raise ValueError('Malformed subphase history')
  markers = [marker(row) for row in history]
  if any(m is None for m in markers):
    raise ValueError('Malformed subphase marker')
  known = set(markers)
  segments, current, previous, last_wall = [], [], None, None
  unmarked = unmatched = build_rows = 0
  embedded_rows = []
  matched_rows = []
  for ordinal, sample in enumerate(samples):
    row = {**sample, '_evidence_ordinal': ordinal}
    wall = row.get('elapsed_wall_unix')
    if not timestamp(wall) or (last_wall is not None and wall < last_wall):
      raise ValueError('Invalid or nonmonotonic wall samples')
    last_wall = wall
    m = marker(row.get('last_sampled_trt_subphase')) if row.get('phase') == 'trt_build' else None
    if row.get('phase') == 'trt_build':
      build_rows += 1
      unmarked += int(m is None)
      unmatched += int(m is not None and m not in known)
      if m is not None:
        embedded_rows.append((m, row))
        if m in known:
          matched_rows.append((m, row))
    key = m if m in known else None
    if key != previous:
      if current:
        segments.append((previous, current))
      current = []
    if key is not None:
      current.append(row)
    previous = key
  if current:
    segments.append((previous, current))
  intervals = [{'last_observed_start_name': key[0], 'parent': key[1],
                'marker_monotonic': key[2], 'first_wall_sample': rows[0]['elapsed_wall_unix'],
                'last_wall_sample': rows[-1]['elapsed_wall_unix'],
                'sample_count': len(rows), 'memory': stats(rows)} for key, rows in segments]
  measured = [r for r in intervals if r['memory']['MemAvailable_bytes']['minimum'] is not None]
  lowest = min(measured, key=lambda r: r['memory']['MemAvailable_bytes']['minimum']) if measured else None
  return {'scope': 'offline_exported_timeline_and_receipt', 'profile': profile,
          'reported_stop_reason': evidence['stop_reason'],
          'retained_samples': len(samples), 'total_samples': taken,
          'history_truncated': taken > len(samples), 'build_samples': build_rows,
          'unmarked_build_samples': unmarked, 'unmatched_marker_samples': unmatched,
          'intervals': intervals,
          'embedded_marker_only': marker_runs(embedded_rows),
          'history_corroborated_marker_runs': marker_runs(matched_rows),
          'lowest_observed_interval': None if lowest is None else lowest['last_observed_start_name'],
          'lowest_observed_available_bytes': None if lowest is None else lowest['memory']['MemAvailable_bytes']['minimum'],
          'receipt_timeline_same_trial_authenticated': False, 'active_subphase_verified': False,
          'memory_components_additive': False, 'gpu_allocation_peak_verified': False,
          'allocation_cause_confirmed': False, 'gpu_build_authorized': False,
          'automatic_retry_allowed': False, 'production_activation_allowed': False}


def load(path):
  fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
  try:
    return fingerprint(fd, path.name, LIMIT, json_data=True)[1]
  finally:
    os.close(fd)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('profile', choices=('workspace-140', 'native-cold512-140'))
  parser.add_argument('receipt', type=Path)
  parser.add_argument('timeline', type=Path)
  args = parser.parse_args()
  print(json.dumps(analyze(args.profile, load(args.receipt), load(args.timeline)), indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
