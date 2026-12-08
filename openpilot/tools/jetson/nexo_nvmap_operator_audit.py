"""Combine explicit operator debugfs evidence with an unprivileged snapshot.

No sudo invocation, kernel writes, cache clearing, GPU context or model loading.
"""
import json
import os
import re
import sys

MAX_INPUT = 4096
COUNTERS = ('page_pool_available_pages', 'page_pool_pages_to_zero',
            'page_pool_available_big_pages', 'page_pool_big_page_size',
            'total_big_page_allocs', 'total_page_allocs', 'page_pool_allocs',
            'page_pool_fills', 'page_pool_hits', 'page_pool_misses')
NUMERIC = ('page_size', 'client_total_kib') + COUNTERS
BOOT_KEYS = ('boot_before', 'boot_after')
BOOT_PATTERN = r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}'


def parse_capture(raw):
  if len(raw) > MAX_INPUT:
    raise ValueError('Operator capture exceeds size limit')
  data = {}
  for line in raw.decode('ascii').splitlines():
    key, sep, value = line.partition('=')
    if not sep or key in data or key not in BOOT_KEYS + NUMERIC:
      raise ValueError('Unexpected or duplicate operator capture field')
    if key in BOOT_KEYS:
      if re.fullmatch(BOOT_PATTERN, value) is None:
        raise ValueError('Invalid capture boot identity')
      data[key] = value
    elif value == 'unavailable':
      data[key] = None
    elif re.fullmatch(r'[0-9]{1,20}', value) and int(value) <= (1 << 64) - 1:
      data[key] = int(value)
    else:
      raise ValueError('Invalid operator counter')
  if not all(key in data for key in BOOT_KEYS + ('page_size',)):
    raise ValueError('Missing capture identity')
  return data


def combine(local, capture, page_size):
  if (not local.get('boot_id') or capture['boot_before'] != capture['boot_after']
      or capture['boot_after'] != local['boot_id']):
    raise ValueError('Operator capture and snapshot must be from the same boot')
  if page_size not in (4096, 16384, 65536) or capture['page_size'] != page_size:
    raise ValueError('Capture page size does not match this host')
  raw = {key: capture.get(key) for key in COUNTERS}
  configured = local.get('nvmap_configured_pool_pages')

  def bytes_for_pages(value):
    return value * page_size if type(value) is int and 0 <= value <= (1 << 32) - 1 else None

  clients = capture.get('client_total_kib')
  return {'schema_version': 1, 'scope': 'operator_supplied_same_boot_observation',
          'local_snapshot': local, 'operator_pool_raw': raw,
          'operator_missing_pool_fields': [key for key in COUNTERS if raw[key] is None],
          'operator_client_total_bytes': clients * 1024 if clients is not None else None,
          'page_size_bytes': page_size, 'configured_capacity_bytes': bytes_for_pages(configured),
          'available_base_page_bytes': bytes_for_pages(raw['page_pool_available_pages']),
          'pending_zero_base_page_bytes': bytes_for_pages(raw['page_pool_pages_to_zero']),
          'operator_capture_authenticated': False, 'simultaneous_sampling_verified': False,
          'nvmap_pool_occupancy_verified': False, 'root_cause_confirmed': False}


def main():
  from openpilot.tools.jetson.nexo_memory_recovery_audit import snapshot
  try:
    capture = parse_capture(sys.stdin.buffer.read(MAX_INPUT + 1))
    result = combine(snapshot(), capture, os.sysconf('SC_PAGE_SIZE'))
  except (OSError, ValueError) as exc:
    print(f'Operator evidence rejected: {exc}', file=sys.stderr)
    return 2
  print(json.dumps(result, indent=2, sort_keys=True))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
