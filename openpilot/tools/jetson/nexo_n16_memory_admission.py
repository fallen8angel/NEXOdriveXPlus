"""Bounded read-only N16 preflight; no cache drops, service stops or swap writes."""
from __future__ import annotations

import time

from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes

START_MIN = 6656 * 1024**2
RUNTIME_FLOOR = 2 * 1024**3
MAX_WAIT_S = 120
POLL_S = 5
FIELDS = ('MemTotal', 'MemAvailable', 'Cached', 'SReclaimable', 'SUnreclaim',
          'Shmem', 'CmaTotal', 'CmaFree', 'SwapTotal', 'SwapFree')


def validate_wait(seconds, enabled):
  if type(seconds) is not int or not 0 <= seconds <= MAX_WAIT_S:
    raise ValueError('N16 memory wait must be an integer between 0 and 120 seconds')
  if seconds and enabled is not True:
    raise ValueError('Memory wait is restricted to the isolated compilation-cache experiment')


def snapshot():
  return meminfo_bytes(fields=FIELDS)


def headroom_target(initial, minimum):
  """An experiment threshold, never a prediction of the peak required to finish."""
  if not (type(initial) is int and type(minimum) is int and 0 < minimum < RUNTIME_FLOOR <= initial):
    raise ValueError('Invalid previous guard measurements')
  return max(START_MIN, initial) + max(64 * 1024**2, RUNTIME_FLOOR - minimum)


def wait_for_reserve(guard, seconds=0, *, read=snapshot, clock=time.monotonic, sleep=time.sleep,
                     on_progress=None, target=START_MIN):
  """Wait for naturally available RAM, checking the remote guard before each sample.

  The sampled reserve is not a guarantee of the next allocation or build success.
  No memory is freed by this function. Swap and page cache are not added to
  MemAvailable, which already accounts for reclaimable memory.
  """
  validate_wait(seconds, True)
  if type(target) is not int or target < START_MIN:
    raise ValueError('Cannot reduce the N16 start reserve')
  started = clock()
  deadline = started + seconds
  values = []
  last = {}
  status = 'blocked_memory_start_reserve'
  while True:
    if guard() is not True:
      status = 'blocked_offroad_guard'
      break
    last = read()
    available = last.get('MemAvailable_bytes')
    total = last.get('MemTotal_bytes')
    if (type(available) is not int or type(total) is not int or
        not 0 < available <= total):
      status = 'blocked_memory_sample_invalid'
      break
    values.append(available)
    if on_progress is not None:
      elapsed = max(0.0, clock() - started)
      remaining = max(0.0, deadline - clock())
      shortfall = max(0, target - available)
      on_progress(f'N16 memory admission: {elapsed:.1f}s/{seconds}s, remaining={remaining:.1f}s, '
                  f'available={available / 1024**3:.3f} GiB, shortfall={shortfall / 1024**2:.1f} MiB, '
                  f'sample={len(values)}')
    if available >= target and (target == START_MIN or len(values) >= 2 and values[-2] >= target):
      status = 'start_reserve_observed'
      break
    remaining = deadline - clock()
    if remaining <= 0:
      break
    sleep(min(POLL_S, remaining))
  return {'status': status, 'wait_budget_s': seconds,
          'elapsed_s': round(max(0.0, clock() - started), 3),
          'samples': len(values), 'last_sample': last,
          'minimum_available_bytes': min(values, default=None),
          'maximum_available_bytes': max(values, default=None),
          'shortfall_bytes': max(0, target - values[-1]) if values else None,
          'start_reserve_bytes': target, 'runtime_floor_bytes': RUNTIME_FLOOR,
          'cache_or_swap_counted_as_extra_ram': False,
          'services_changed': False, 'cache_dropped': False, 'swap_changed': False,
          'build_memory_fit_proven': False,
          'production_activation_allowed': False}


def blocked_report(evidence):
  return {'state': 'blocked_preflight', 'phase': 'memory_admission',
          'memory_admission': evidence, 'engine_build_attempted': False,
          'gpu_inference_verified': False, 'gpu_parity_verified': False,
          'production_engine_published': False, 'production_activation_allowed': False,
          'vehicle_control_enabled': False, 'retry_automatically': False}
