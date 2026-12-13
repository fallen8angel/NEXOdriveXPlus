"""Opt-in N16 builder accounting. No engine, weight, pointer or CUDA context in the supervisor."""
from __future__ import annotations

from pathlib import Path
import multiprocessing
import time

from openpilot.tools.jetson import nexo_n16_driver_trace as driver
from openpilot.tools.jetson.nexo_memory_recovery_audit import parse_client_total, read_bounded
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes

MIB = 1024 ** 2
FIELDS = ('allocations', 'frees', 'live_bytes', 'peak_bytes', 'largest_request_bytes', 'failures',
          'tactic_depth', 'tactic_allocations', 'tactic_requested_bytes', 'largest_tactic_request_bytes',
          'tactic_peak_live_bytes', 'tactic_starts', 'last_event_ns')
HOST = ('AnonPages', 'Cached', 'Shmem', 'SUnreclaim', 'PageTables', 'Dirty', 'Writeback')
TACTIC = 'Measuring tactic time'


def counters(driver_trace=False):
  return multiprocessing.get_context('spawn').Array('Q', len(FIELDS) + (len(driver.FIELDS) if driver_trace else 0))


def driver_enabled(shared):
  return len(shared.get_obj()) == len(FIELDS) + len(driver.FIELDS)


def fields(shared):
  return FIELDS + driver.FIELDS if driver_enabled(shared) else FIELDS


def read_counts(shared):
  # A killed builder can leave its lock held. Never delay the supervisor or cleanup.
  if not shared.acquire(False):
    return {}
  try:
    return dict(zip(fields(shared), shared.get_obj()[:], strict=True))
  finally:
    shared.release()


def paired_sample(shared, sample_host, *args, **kwargs):
  """Take a nonblocking copy before /proc reads, in the same monotonic clock domain."""
  counts = read_counts(shared)
  stamp = time.monotonic_ns()
  sample = sample_host(*args, **kwargs)
  sample.update(trt_requests=counts, cuda_before_ram=True, observed_monotonic=stamp / 1e9)
  return sample


def observe(sample, shared):
  if 'trt_requests' not in sample:
    sample['trt_requests'] = read_counts(shared)
  if driver_enabled(shared):
    sample.update(meminfo_bytes(fields=HOST + driver.HOST))
    driver.observe_nvmap(sample)
  else:
    sample.update(meminfo_bytes(fields=HOST))
    sample['nvmap_total_bytes'] = parse_client_total(read_bounded(Path('/sys/kernel/debug/nvmap/iovmm/clients')))


def jetlink_runtime():
  from jetlink.server.backends.trt import cudart
  from openpilot.tools.jetson.nexo_n16_upstream_audit import blob_id, read_bounded
  if blob_id(read_bounded(Path(cudart.__file__))) not in (
      'e415fd4167a4caa5e3b94d1154cc4b9509f91840', 'a65152a7448e4d2d0ef4fc401e887a915e70efc8'):
    raise RuntimeError('Unreviewed Jetlink CUDA runtime')
  return cudart


def instrument(vendor, shared, runtime=None):
  """TRT 10.3 synchronous allocator. Track only requests routed through this builder."""
  api = vendor.trt
  if api.__version__ != '10.3.0' or not hasattr(api, 'IGpuAllocator') or not hasattr(api.Builder, 'gpu_allocator'):
    raise RuntimeError('Missing TensorRT 10.3 builder allocator API')
  cuda = runtime if runtime is not None else jetlink_runtime()
  extended = driver_enabled(shared)
  values = dict.fromkeys(fields(shared), 0)
  live = {}

  def publish():
    values['last_event_ns'] = time.monotonic_ns()
    shared.get_obj()[:] = list(values.values())

  def failed():
    with shared:
      values['failures'] += 1
      publish()

  def update_cuda():
    # A failed optional query must never lose a successfully allocated pointer.
    try:
      driver.sample_cuda(cuda, shared, values)
    except Exception:
      with shared:
        values['cuda_errors'] += 1
        values['cuda_sample_ns'] = 0
    with shared:
      publish()

  class Allocator(api.IGpuAllocator):
    def allocate(self, size, alignment, flags):
      if size == 0:
        return 0
      try:
        # Do not hold the counter lock across a CUDA call.
        ptr = int(cuda.malloc(size))
        if not ptr or (alignment and ptr % alignment):
          if ptr:
            cuda.free(ptr)
          failed()
          return 0
        with shared:
          live[ptr] = size
          values['allocations'] += 1
          values['live_bytes'] += size
          values['peak_bytes'] = max(values['peak_bytes'], values['live_bytes'])
          values['largest_request_bytes'] = max(values['largest_request_bytes'], size)
          if values['tactic_depth']:
            values['tactic_allocations'] += 1
            values['tactic_requested_bytes'] += size
            values['largest_tactic_request_bytes'] = max(values['largest_tactic_request_bytes'], size)
            values['tactic_peak_live_bytes'] = max(values['tactic_peak_live_bytes'], values['live_bytes'])
          if extended:
            values['last_allocate_ns'] = time.monotonic_ns()
            if not values['tactic_depth']:
              window = 'between' if values['evaluation_depth'] else 'outside'
              values[window + '_allocations'] += 1
              values[window + '_requested_bytes'] += size
          publish()
        if extended:
          update_cuda()
        return ptr
      except Exception:
        failed()
        return 0

    def reallocate(self, base_addr, alignment, new_size):
      # Documented TensorRT fallback. Never discard the old allocation.
      return 0

    def deallocate(self, memory):
      if not memory:
        return True
      try:
        with shared:
          size = live.pop(memory)
        cuda.free(memory)
        with shared:
          values['live_bytes'] -= size
          values['frees'] += 1
          if extended:
            values['last_free_ns'] = time.monotonic_ns()
          publish()
        if extended:
          update_cuda()
        return True
      except Exception:
        failed()
        return False

  class Monitor(vendor._Monitor):
    def phase_start(self, phase_name, parent_phase, num_steps):
      if phase_name == TACTIC:
        with shared:
          values['tactic_depth'] += 1
          values['tactic_starts'] += 1
          if extended:
            values['last_tactic_start_ns'] = time.monotonic_ns()
          publish()
      elif extended and phase_name == driver.EVALUATION:
        with shared:
          values['evaluation_depth'] += 1
          values['evaluation_starts'] += 1
          publish()
      super().phase_start(phase_name, parent_phase, num_steps)

    def phase_finish(self, phase_name):
      if phase_name == TACTIC:
        with shared:
          if not values['tactic_depth']:
            values['failures'] += 1
          else:
            values['tactic_depth'] -= 1
          if extended:
            values['last_tactic_finish_ns'] = time.monotonic_ns()
          publish()
      elif extended and phase_name == driver.EVALUATION:
        with shared:
          if values['evaluation_depth']:
            values['evaluation_depth'] -= 1
          else:
            values['failures'] += 1
          publish()
      super().phase_finish(phase_name)

  vendor._Monitor = Monitor
  return Allocator()


def largest_drop(rows, *, falling_rss=False, latest_only=False):
  """Retained 0–2.5 s windows only. Report overlapping counters separately, never sum them."""
  best = {}
  recent = []
  for row in rows:
    stamp = row.get('observed_monotonic')
    if (row.get('phase') != 'tensorrt_engine_build' or row.get('builder_rss_observed') is not True
        or type(stamp) not in (float, int) or not 0 < stamp < float('inf')
        or any(type(row.get(k)) is not int or row[k] < 0 for k in ('MemAvailable_bytes', 'builder_rss_bytes'))):
      recent.clear()
      continue
    if recent and stamp <= recent[-1]['observed_monotonic']:
      return {}
    recent = [a for a in recent if stamp - a['observed_monotonic'] <= 2.5]
    if latest_only and row is not rows[-1]:
      recent.append(row)
      continue
    for a in recent:
      drop = a['MemAvailable_bytes'] - row['MemAvailable_bytes']
      if falling_rss and row['builder_rss_bytes'] >= a['builder_rss_bytes']:
        continue
      if drop <= best.get('available_drop_bytes', 0):
        continue
      keys = ('builder_rss_bytes', 'worker_rss_bytes', 'builder_RssAnon_bytes', 'MemFree_bytes',
              'CmaFree_bytes', 'SwapFree_bytes', 'nvmap_total_bytes', *(k + '_bytes' for k in HOST))
      delta = {k: row[k] - a[k] for k in keys if type(a.get(k)) is int and type(row.get(k)) is int}
      x, y = a.get('trt_requests', {}), row.get('trt_requests', {})
      requests = {k: y[k] - x[k] for k in ('live_bytes', 'allocations', 'frees', 'tactic_requested_bytes',
                                            'tactic_allocations', 'tactic_starts')
                  if type(x.get(k)) is int and type(y.get(k)) is int}
      best = {'start_s': a['observed_monotonic'], 'end_s': stamp, 'available_drop_bytes': drop,
              'delta': delta, 'request_delta': requests, 'allocation_cause_confirmed': False}
      if 'nvmap_clients' in a or 'nvmap_clients' in row:
        best['driver'] = driver.compare(a, row)
    recent.append(row)
  return best


def validate_trace(counts):
  if (not isinstance(counts, dict) or any(type(counts.get(k)) is not int or counts[k] < 0 for k in FIELDS)
      or not counts['allocations'] or counts['failures'] or counts['tactic_depth'] or not counts['tactic_starts']):
    raise RuntimeError('Incomplete or failed TensorRT allocation trace')
  if 'evaluation_depth' in counts:
    if (any(type(counts.get(k)) is not int or counts[k] < 0 for k in driver.FIELDS) or counts['evaluation_depth']
        or counts['allocations'] != counts['between_allocations'] + counts['outside_allocations'] + counts['tactic_allocations']):
      raise RuntimeError('Incomplete TensorRT evaluation windows')


def eligible_trim(row):
  event = row.get('last_sampled_trt_subphase', {})
  if not isinstance(event, dict):
    return False
  heap = event.get('host_allocator', {})
  stamp, start = row.get('observed_monotonic'), event.get('observed_monotonic')
  ram = row.get('MemAvailable_bytes')
  return (row.get('phase') == 'tensorrt_engine_build' and row.get('builder_rss_observed') is True
          and type(ram) is int and 2 * 1024**3 <= ram < 3 * 1024**3
          and type(stamp) in (int, float) and type(start) in (int, float) and 0 <= stamp - start <= 0.5
          and event.get('name') == TACTIC and event.get('parent') == 'Evaluating tactic times'
          and isinstance(heap, dict) and type(heap.get('glibc_free_arena_bytes')) is int
          and heap['glibc_free_arena_bytes'] >= 256 * MIB and row.get('trt_requests', {}).get('tactic_depth', 0) > 0)
