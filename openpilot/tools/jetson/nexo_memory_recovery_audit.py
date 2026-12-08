"""Explicit read-only Jetson memory evidence; no CUDA context or tuning."""
import json
from pathlib import Path
import re
import time

MEMORY_KEYS = ('MemTotal', 'MemFree', 'MemAvailable', 'Buffers', 'Cached', 'SwapCached',
               'AnonPages', 'Mapped', 'Shmem', 'Slab', 'SReclaimable', 'SUnreclaim',
               'CmaTotal', 'CmaFree', 'Unevictable', 'SwapTotal', 'SwapFree',
               'KernelStack', 'PageTables', 'VmallocUsed', 'Dirty', 'Writeback')
POOL_KEYS = ('page_pool_available_pages', 'page_pool_pages_to_zero',
             'page_pool_available_big_pages', 'page_pool_big_page_size',
             'total_page_allocs', 'total_big_page_allocs', 'page_pool_allocs',
             'page_pool_fills', 'page_pool_hits', 'page_pool_misses')


def read_bounded(path, limit=65536):
  try:
    with path.open('rb') as stream:
      raw = stream.read(limit + 1)
    if len(raw) > limit:
      return None
    return raw.decode('ascii')
  except (OSError, UnicodeError):
    return None


def number(path):
  raw = read_bounded(path, 128)
  if raw is None or re.fullmatch(r'[0-9]{1,20}', raw.strip()) is None:
    return None
  return int(raw.strip())


def parse_meminfo(raw):
  result = {}
  if raw is not None:
    for line in raw.splitlines():
      match = re.fullmatch(r'([A-Za-z_()]+):\s*([0-9]{1,20})\s+kB\s*', line)
      if match and match[1] in MEMORY_KEYS:
        result[match[1] + '_bytes'] = int(match[2]) * 1024
  return result


def parse_client_total(raw):
  # Use the kernel-reported total, never sum potentially shared client rows.
  if raw is None:
    return None
  matches = re.findall(r'^\s*total\s+([0-9]{1,20})K\s*$', raw, re.M)
  return int(matches[0]) * 1024 if len(matches) == 1 else None


def snapshot(proc=Path('/proc'), debug=Path('/sys/kernel/debug/nvmap'),
             params=Path('/sys/module/nvmap/parameters')):
  """Optional observations only; unavailable values remain null, never zero."""
  start = time.monotonic()
  memory = parse_meminfo(read_bounded(proc / 'meminfo'))
  pool = {key: number(debug / 'pagepool' / key) for key in POOL_KEYS}
  configured = number(params / 'pool_size')
  clients = parse_client_total(read_bounded(debug / 'iovmm' / 'clients'))
  boot = read_bounded(proc / 'sys/kernel/random/boot_id', 128)
  boot = boot.strip() if boot is not None else None
  if boot is None or re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', boot) is None:
    boot = None
  return {'schema_version': 1, 'scope': 'host_local_read_only', 'boot_id': boot,
          'sample_mono': start, 'completed_mono': time.monotonic(),
          'meminfo_bytes': memory, 'nvmap_client_total_bytes': clients,
          'nvmap_configured_pool_pages': configured, 'nvmap_pool_raw': pool,
          'nvmap_pool_occupancy_verified': False, 'root_cause_confirmed': False,
          'missing_memory_fields': [key for key in MEMORY_KEYS if key + '_bytes' not in memory],
          'missing_pool_fields': [key for key in POOL_KEYS if pool[key] is None]}


if __name__ == '__main__':
  print(json.dumps(snapshot(), indent=2, sort_keys=True))
