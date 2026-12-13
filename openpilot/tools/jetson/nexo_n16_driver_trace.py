"""Opt-in observations of overlapping Orin memory views. Never create a second CUDA context."""
from __future__ import annotations

from pathlib import Path
import os
import time

from openpilot.tools.jetson.nexo_memory_recovery_audit import number, parse_client_total, read_bounded

EVALUATION = 'Evaluating tactic times'
FIELDS = ('evaluation_depth', 'evaluation_starts', 'between_allocations', 'between_requested_bytes',
          'outside_allocations', 'outside_requested_bytes', 'last_allocate_ns', 'last_free_ns',
          'last_tactic_start_ns', 'last_tactic_finish_ns', 'cuda_attempt_ns', 'cuda_sample_ns',
          'cuda_samples', 'cuda_errors', 'cuda_free_bytes', 'cuda_total_bytes', 'cuda_min_free_bytes')
HOST = ('NvMapMemUsed', 'NvMapMemFree', 'SReclaimable', 'Unevictable', 'Mlocked', 'VmallocUsed', 'KernelStack')
POOL = ('page_pool_available_pages', 'page_pool_fills', 'page_pool_hits', 'page_pool_misses')


def dma_inventory(root=Path('/sys/kernel/dmabuf/buffers')):
  """Optional idle snapshot. Count only nvmap exports. Never report a partial total."""
  try:
    count = size = 0
    with os.scandir(root) as entries:
      for i, entry in enumerate(entries):
        if i >= 512:
          return {'status': 'truncated'}
        if not entry.name.isdecimal() or not entry.is_dir(follow_symlinks=False):
          return {'status': 'unexpected_entry'}
        directory = Path(entry.path)
        exporter = read_bounded(directory / 'exporter_name', 128)
        if not exporter:
          return {'status': 'incomplete'}
        if exporter.strip().lower() != 'nvmap':
          continue
        amount = number(directory / 'size')
        if amount is None:
          return {'status': 'incomplete'}
        count += 1
        size += amount
    return {'status': 'observed', 'nvmap_exports': count, 'nvmap_export_bytes': size}
  except PermissionError:
    return {'status': 'permission_denied'}
  except OSError:
    return {'status': 'unavailable'}


def observe_nvmap(sample, debug=Path('/sys/kernel/debug/nvmap')):
  # No client names, addresses, debugfs mounting, sudo or page-pool changes.
  clients = debug / 'iovmm/clients'
  try:
    clients.stat()
  except PermissionError:
    state = 'permission_denied'
  except FileNotFoundError:
    state = 'missing'
  except OSError:
    state = 'unavailable'
  else:
    state = 'unreadable_or_unrecognized'
    total = parse_client_total(read_bounded(clients))
    if total is not None:
      state = 'observed'
      sample['nvmap_total_bytes'] = total
  sample['nvmap_clients'] = state
  for key in POOL:
    value = number(debug / 'pagepool' / key)
    if value is not None:
      sample[key] = value


def sample_cuda(cuda, shared, values):
  """Only after successful Jetlink malloc/free, on that thread. No calls from TRT progress callbacks."""
  now = time.monotonic_ns()
  with shared:
    if values['cuda_attempt_ns'] and now - values['cuda_attempt_ns'] < 100_000_000:
      return
    values['cuda_attempt_ns'] = now
  try:
    free, total = cuda.check(cuda._rt.cudaMemGetInfo())
    if not 0 <= free <= total < 2**64 or not total:
      raise ValueError('Invalid CUDA memory reading')
    if type(free) is not int or type(total) is not int:
      raise TypeError('Unexpected CUDA memory types')
  except Exception:
    with shared:
      values['cuda_errors'] += 1
    return
  with shared:
    if values['cuda_attempt_ns'] != now:
      return
    values['cuda_min_free_bytes'] = min(free, values['cuda_min_free_bytes']) if values['cuda_samples'] else free
    values['cuda_samples'] += 1
    values.update(cuda_free_bytes=free, cuda_total_bytes=total, cuda_sample_ns=now)


def compare(start, end):
  """Require distinct recent measurements bracketing the same retained host window."""
  x, y = start.get('trt_requests', {}), end.get('trt_requests', {})
  def age(row, req):
    stamp = req.get('cuda_sample_ns')
    if type(stamp) is int and stamp > 0 and stamp == req.get('cuda_attempt_ns'):
      return round(row['observed_monotonic'] * 1e9) - stamp
    return None

  ages = [age(start, x), age(end, y)]
  # Earlier releases sampled /proc before reading the shared counters. Retain a
  # separately labelled estimate for small forward offsets, never a strict result.
  comparable = (all(a is not None and -10_000_000 <= a <= 500_000_000 for a in ages)
           and y['cuda_sample_ns'] > x['cuda_sample_ns']
           and type(x.get('cuda_total_bytes')) is int and x['cuda_total_bytes'] > 0
           and x['cuda_total_bytes'] == y.get('cuda_total_bytes')
           and all(type(v.get('cuda_free_bytes')) is int and 0 <= v['cuda_free_bytes'] <= x['cuda_total_bytes']
                   for v in (x, y)))
  valid = comparable and min(ages) >= 0
  legacy = comparable and not valid and all('cuda_before_ram' not in r for r in (start, end))
  delta = y['cuda_free_bytes'] - x['cuda_free_bytes'] if comparable else None
  keys = ('evaluation_starts', 'between_allocations', 'between_requested_bytes', 'outside_allocations',
          'outside_requested_bytes', 'cuda_samples', 'cuda_errors')
  host = (*POOL, *(k + '_bytes' for k in HOST))
  return {'cuda_endpoint_age_ns': ages, 'cuda_free_delta_bytes': delta if valid else None,
          'legacy_nearby_cuda_delta_bytes': delta if legacy else None,
          'alignment': 'prior_samples' if valid else 'legacy_estimate' if legacy else 'unavailable',
          'nvmap_clients': [r.get('nvmap_clients') for r in (start, end)],
          'host_delta': {k: end[k] - start[k] for k in host if type(start.get(k)) is int and type(end.get(k)) is int},
          'counter_delta': {k: y[k] - x[k] for k in keys if type(x.get(k)) is int and type(y.get(k)) is int},
          'last_event_ns': {k: y[k] for k in ('last_allocate_ns', 'last_free_ns', 'last_tactic_start_ns',
                                             'last_tactic_finish_ns') if y.get(k)},
          'cuda_internal_allocation_proven': False}


def reclaim_supervisor(floor, previous_minimum):
  """At most one trim of the idle supervisor after parsing the previous receipts, before admission."""
  from openpilot.tools.jetson.nexo_n16_host_allocator import glibc_sampler
  from openpilot.tools.jetson.nexo_n16_parser_memory import measure_heap_trim, process_snapshot, trim_glibc_heap
  sample = glibc_sampler()
  arena = sample()['glibc_free_arena_bytes'] if sample else None
  threshold = max(32 * 1024**2, floor - previous_minimum)
  result = {'scope': 'trial_supervisor_only', 'free_arena_bytes': arena,
            'threshold_bytes': threshold, 'attempted': False, 'full_build_memory_savings_proven': False}
  if arena is not None and arena >= threshold:
    def checked():
      row = process_snapshot()
      if row.get('MemAvailable_bytes', 0) < floor:
        raise RuntimeError('N16 trial memory reserve below 2 GiB')
      return row
    result.update(measure_heap_trim(snapshot=checked, trim=trim_glibc_heap), attempted=True)
  return result


def interval_evidence(rows, peak):
  """At most eight adjacent observations within the peak, preserving timing uncertainty."""
  if not peak:
    return []
  inside = [row for row in rows if row.get('phase') == 'tensorrt_engine_build'
            and type(row.get('observed_monotonic')) in (int, float)
            and peak['start_s'] <= row['observed_monotonic'] <= peak['end_s']]
  pairs = []
  for a, b in zip(inside, inside[1:]):
    if any(type(r.get('MemAvailable_bytes')) is not int for r in (a, b)):
      continue
    d = compare(a, b)
    x, y = a.get('trt_requests', {}), b.get('trt_requests', {})
    row = {'start_s': a['observed_monotonic'], 'end_s': b['observed_monotonic'],
           'available_delta_bytes': b['MemAvailable_bytes'] - a['MemAvailable_bytes'],
           'alignment': d['alignment'], 'cuda_free_delta_bytes': d['cuda_free_delta_bytes'],
           'legacy_nearby_cuda_delta_bytes': d['legacy_nearby_cuda_delta_bytes']}
    for k in ('live_bytes', 'tactic_starts', 'between_allocations', 'between_requested_bytes'):
      if type(x.get(k)) is int and type(y.get(k)) is int:
        row[k + '_delta'] = y[k] - x[k]
    pairs.append(row)
  return sorted(pairs, key=lambda r: r['available_delta_bytes'])[:8]
