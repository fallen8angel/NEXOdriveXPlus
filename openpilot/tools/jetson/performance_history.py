"""Read-only 5-second Jetson CPU/GPU/HUD history, separate from real-time loops."""
from __future__ import annotations

import fcntl
import threading
import time
from collections import deque
from itertools import pairwise

from openpilot.tools.jetson.hud_memory import boot_processes, service_counters
from openpilot.tools.jetson.state import RUNTIME, atomic_json

HISTORY = RUNTIME / 'performance-history.json'
LOCK = RUNTIME / 'performance-history.lock'
MAX_SAMPLES = 48
INTERVAL_S = 5.0
BOOT_RESERVE_KB = 6656 * 1024


def _optional_charges(read):
  # A process or group can vanish while the HUD starts. Keep the independent
  # observations, subject to the same cumulative sampling deadlines.
  try:
    return read()
  except (OSError, ValueError):
    return {}


def boot_point(*, charges=None):
  """Read only RAM and fixed service counters between the normal 5 s samples."""
  from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes
  stamp = time.monotonic()
  if not 0 <= stamp <= 90:
    return None
  # Preserve the file LRUs and reclaimable slab from this same read.
  # They can move independently of AnonPages and are never reserve credit.
  optional = ('Shmem', 'SUnreclaim', 'CmaFree', 'NvMapMemUsed', 'MemFree', 'Active(file)', 'Inactive(file)', 'SReclaimable')
  values = meminfo_bytes(fields=('MemAvailable', 'AnonPages', *optional))
  memory = {}
  for key in ('MemAvailable', 'AnonPages'):
    value = values.get(key + '_bytes')
    if type(value) is not int or not 0 < value <= 16 << 30:
      return None
    memory[key.lower() + '_kb'] = value >> 10
  for key in optional:
    value = values.get(key + '_bytes')
    if type(value) is int and 0 <= value <= 16 << 30:
      memory[key.lower() + '_kb'] = value >> 10
  # All reads share the original budget. A late sample still breaks
  # continuity, but should never start another round of procfs reads.
  end = time.monotonic()
  if not 0 <= end - stamp <= .025 or end > 90:
    return None
  counters = {}
  for read in (service_counters, boot_processes):
    counters.update(_optional_charges(read))
    # A reversal inside the same 25 ms budget can otherwise attach
    # service counters from a different interval to a reserve crossing.
    previous, end = end, time.monotonic()
    if not previous <= end <= 90 or end - stamp > .025:
      return None
  if charges is not None:
    charges.update(counters)
  # Compare raw monotonic times here and on readback. Rounding can turn a
  # gap over 750 ms into a supposedly adjacent pair at the reserve edge.
  return dict(jetson_mono_s=stamp, **memory, **counters)


def boot_peaks(window, pair):
  """Largest observed adjacent drop on each side of the crossing, excluding it."""
  peaks = {}
  if not pair:
    return peaks
  left, right = (row['jetson_mono_s'] for row in pair)
  for a, b in pairwise(window):
    if not a or not b:
      continue
    start, end = a['jetson_mono_s'], b['jetson_mono_s']
    if not 0 < end-start <= .75:
      continue
    if right-5 <= start and end <= left:
      side = 'before'
    elif right <= start and end <= right+5:
      side = 'after'
    else:
      continue
    old = peaks.get(side)
    drop = a['memavailable_kb'] - b['memavailable_kb']
    if drop > 0 and (not old or drop > old[0]['memavailable_kb'] - old[1]['memavailable_kb']):
      peaks[side] = [a, b]
  return peaks


def _observe_boot(pair, previous, window, *, charges=None):
  try:
    current = boot_point() if charges is None else boot_point(charges=charges)
  except Exception:
    current = None  # An unavailable observation must break continuity.
  if window is not None:
    window.append(current)
  if (not pair and previous and current and 0 < current['jetson_mono_s'] - previous['jetson_mono_s'] <= .75
      and previous['memavailable_kb'] >= BOOT_RESERVE_KB > current['memavailable_kb']):
    pair = [previous, current]
  return pair, current


def wait_with_boot_sample(stop, until, pair, previous=None, *, window=None):
  # Only the passive monitor keeps sampling through the following five seconds.
  while not stop.is_set():
    now = time.monotonic()
    if now >= until:
      break
    if (pair and (window is None or now > pair[1]['jetson_mono_s']+5)) or now >= 90 or until - now < .05:
      stop.wait(until - now)
      break
    pair, previous = _observe_boot(pair, previous, window)
    stop.wait(max(0., min(until, now + .5) - time.monotonic()))
  # The full sampler runs between waits. Preserve an adjacent reading
  # across that boundary only when the same 750 ms continuity check passes.
  return pair, previous


def _renderer_fields(performance):
  """Reuse the existing process sample. Do not open procfs or guess missing memory."""
  gc, rows = performance.get('hud_python_gc'), performance.get('processes')
  if not isinstance(gc, dict) or gc.get('available') is not True or not isinstance(rows, list):
    return {}
  pid, age = gc.get('pid'), gc.get('age_s')
  if (type(pid) is not int or not 1 < pid <= 4194304
      or type(age) not in (int, float) or not 0 <= age < 15):
    return {}
  matches = [r for r in rows if isinstance(r, dict) and r.get('service') == 'nexo-hud-renderer']
  if len(matches) != 1 or type(matches[0].get('pid')) is not int or matches[0]['pid'] != pid:
    return {}
  result = {'renderer_pid': pid}
  for name in ('pss_kb', 'private_dirty_kb', 'anonymous_kb'):
    kb = matches[0].get(name)
    if type(kb) is int and 0 <= kb <= 16 << 20:
      result['renderer_' + name] = kb
  return result


def _service_fields(performance):
  # Run only in the existing background sampler, never on the display path.
  # Reject slow collections rather than pairing service charges from a later interval.
  stamp = performance.get('sample_monotonic')
  entered = time.monotonic()
  if type(stamp) not in (int, float) or not -.001 <= entered - stamp <= .25:
    return {}
  counters = _optional_charges(service_counters)
  # Match boot_point's absolute cutoff even when the full sample was
  # taken just before 90 s. Keep the independent service counters.
  start = time.monotonic()
  if not entered <= start or start - stamp > .25:
    return {}
  end = start
  if 0 <= stamp <= 90 and start <= 90 and start - stamp <= .025:
    roles = _optional_charges(boot_processes)
    end = time.monotonic()
    if start <= end <= 90 and end - stamp <= .025:
      counters.update(roles)
  finished = time.monotonic()
  if not max(start, end) <= finished or finished - stamp > .25:
    return {}
  return counters


def _panel_delta(previous, current):
  # Match fe_check's freshness and adjacency bounds. The RAM measurement
  # remains useful even when the HUD trace has expired or restarted.
  if not previous:
    return None
  for row in (previous, current):
    stamp, age, count = (row.get(k) for k in ('jetson_mono_s', 'hud_trace_age_s', 'panel_gap_count'))
    if (type(stamp) not in (int, float) or not stamp >= 0 or type(age) not in (int, float) or not 0 <= age < 2
        or type(count) is not int or not 0 <= count < 1 << 63):
      return None
  if (not 0 < current['jetson_mono_s'] - previous['jetson_mono_s'] <= 7.5
      or previous.get('renderer_pid') != current.get('renderer_pid')):
    return None
  # The boot observer can distinguish two renderers with a reused PID.
  # Require complete, consistent identities if either sample has that data.
  if any('hud_renderer_pid' in r or 'hud_renderer_ticks' in r for r in (previous, current)):
    for row in (previous, current):
      pid, ticks = row.get('hud_renderer_pid'), row.get('hud_renderer_ticks')
      if (type(pid) is not int or not 1 < pid <= 4194304 or type(ticks) is not int or not 0 < ticks <= 16 << 20
          or pid != previous.get('hud_renderer_pid') or ticks != previous.get('hud_renderer_ticks')
          or ('renderer_pid' in row and row['renderer_pid'] != pid)):
        return None
  delta = current['panel_gap_count'] - previous['panel_gap_count']
  return delta if delta >= 0 else None


def compact(sample, previous=None, *, unix_now=None):
  """Each record uses only Jetson-local measurements; no clock mixing."""
  p = sample.get('performance') or {}
  hud = p.get('hud_pipeline') or {}
  # These fields were read with MemAvailable. A later cgroup or process
  # timeout cannot invalidate that same /proc/meminfo snapshot.
  memory = p.get('memory') or {}
  counters = {key: kb for key in ('anonpages_kb', 'shmem_kb', 'sunreclaim_kb', 'cmafree_kb', 'nvmapmemused_kb')
              if type(kb := memory.get(key)) is int and 0 <= kb <= 16 << 20}
  gpu_list = (p.get('clocks') or {}).get('gpu') or []
  gpu = gpu_list[0] if gpu_list and isinstance(gpu_list[0], dict) else {}
  gap_count = hud.get('panel_gap_count')
  threads = p.get('server_scheduler_threads') or []
  waits = [row.get('runqueue_wait_ms') for row in threads[:12] if isinstance(row, dict)]
  waits = [x for x in waits if type(x) in (int, float) and 0 <= x < 100000]
  row = {
    'jetson_mono_s': p.get('sample_monotonic'),
    'jetson_unix_s': round(time.time() if unix_now is None else unix_now, 3),  # noqa: TID251 - Unix metadata only, never used for intervals
    'cpu_busy_pct': (p.get('cpu_busy_pct') or {}).get('cpu'),
    'gpu_clock_mhz': gpu.get('clock_mhz'), 'gpu_load_pct': gpu.get('load_pct'),
    'power_mode': (p.get('power_mode') or {}).get('mode'),
    'memavailable_kb': memory.get('memavailable_kb'), **counters,
    'max_runqueue_wait_ms': max(waits) if waits else None,
    'panel_gap_count': gap_count,
    'panel_gap_max_s': hud.get('panel_gap_max_s'),
    'encoder_expired_count': hud.get('encoder_expired_count'),
    'hud_trace_age_s': p.get('hud_trace_age_s'),
    **_renderer_fields(p),
    'engine_state': (p.get('engine') or {}).get('state'),
  }
  _record_panel_delta(previous, row)
  return row


def _record_panel_delta(previous, row):
  delta = _panel_delta(previous, row)
  row.update(panel_gap_delta=delta, hud_gap_observed_in_interval=None if delta is None else delta > 0)


def correlate(samples):
  gaps = [v for v in samples if v.get('hud_gap_observed_in_interval') is True]
  return {'gap_samples': len(gaps),
          'gap_with_high_cpu': sum(type(v.get('cpu_busy_pct')) in (int, float) and
                                   v['cpu_busy_pct'] >= 85 for v in gaps),
          'gap_with_scheduler_wait': sum(type(v.get('max_runqueue_wait_ms')) in (int, float) and
                                          v['max_runqueue_wait_ms'] >= 50 for v in gaps),
          'causation_proven': False,
          'note': '동일 젯슨 표본의 동시 발생일 뿐, 원인 또는 실제 AI 추론을 증명하지 않습니다.'}


class PerformanceHistoryMonitor:
  """Single writer with a nonblocking process lock. Failure never blocks driving."""
  def __init__(self):
    self.stop = threading.Event()
    self.thread = threading.Thread(target=self.run, name='nexo-perf-history', daemon=True)
    self.lock = None
    self.active = False

  def __enter__(self):
    try:
      RUNTIME.mkdir(parents=True, exist_ok=True)
      self.lock = LOCK.open('a+b')
      fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
      self.active = True
      self.thread.start()
    except (OSError, RuntimeError):
      if self.lock:
        self.lock.close()
      self.lock = None
    return self

  def __exit__(self, *_args):
    self.stop.set()
    if self.active:
      self.thread.join(timeout=1)
    if self.lock:
      self.lock.close()

  def run(self):
    from openpilot.tools.jetson import manage
    samples = []
    boot_pair = previous = None
    window = deque(maxlen=24)
    self.stop.wait(2)
    while not self.stop.is_set():
      started = time.monotonic()
      next_boot_sample = None
      # The full collection itself waits at least 250 ms. Adding the passive
      # sampler's last 500 ms wait can hide a crossing at every 5 s boundary.
      # Even after a missed reading or at startup, this can be the first
      # valid endpoint of a fresh pair. It never counts as a full sample.
      if started < 90 and (not boot_pair or started <= boot_pair[1]['jetson_mono_s']+5):
        boot_pair, previous = _observe_boot(boot_pair, previous, window)
      try:
        units = manage.services()
        sample = manage.performance_sample(units, manage.root_for(units), interval=.25)
        item = compact(sample)
      except Exception:
        # Keep an explicit break even if a delayed poll and the next
        # success happen to be within the reader's continuity bound.
        # Never refresh the published history on a failed collection.
        samples = (samples + [{'jetson_mono_s': started}])[-MAX_SAMPLES:]
      else:
        # Optional cgroup reads and publication can push an otherwise
        # timely pair past 750 ms. Collect independent passive RAM first.
        ready = time.monotonic()
        charges = None
        available = item.get('memavailable_kb')
        # A still-high full reading can be followed by a drop during the
        # optional queries or write. If the 500 ms poll is already due,
        # take it here and schedule the next one from this independent read.
        elapsed = ready - (previous['jetson_mono_s'] if previous else started)
        # After a long collection, start a fresh pair before publication
        # can hide a new drop. Never bridge the 750 ms continuity limit.
        if elapsed > .75:
          previous = None
        valid_ram = type(available) is int and 0 < available <= 16 << 20
        falling = (not boot_pair and previous and valid_ram
                   and available < BOOT_RESERVE_KB <= previous['memavailable_kb'])
        # A missing or still-high full reading can hide a drop during
        # publication. Refresh only the passive timeline, never the full row.
        refresh = not valid_ram or available >= BOOT_RESERVE_KB or falling
        if (elapsed > 0 and (elapsed >= .5 or refresh) and ready < 90
            and (not boot_pair or ready <= boot_pair[1]['jetson_mono_s']+5) and not self.stop.is_set()):
          charges = {}
          boot_pair, previous = _observe_boot(boot_pair, previous, window, charges=charges)
          next_boot_sample = ready + .5
        try:
          # Share only service counters within both observation windows.
          # Waiting for the passive poll cannot legitimize a future stamp.
          stamp = item['jetson_mono_s']
          # Even within 25 ms, never attribute later charges across a
          # missing passive observation or a change of reserve status.
          aligned = charges is None or (previous and valid_ram
                                        and (available >= BOOT_RESERVE_KB) == (previous['memavailable_kb'] >= BOOT_RESERVE_KB))
          if aligned and type(stamp) in (int, float) and -.001 <= ready - stamp <= .25:
            if charges and previous and 0 <= stamp <= 90 and ready - stamp <= time.monotonic() - stamp <= .025:
              item.update(charges)
            else:
              item.update(_service_fields(sample['performance']))
        except Exception:
          pass  # Missing service charges do not invalidate the RAM observation.
        # Boot identities are only available after the optional process read.
        _record_panel_delta(samples[-1] if samples else None, item)
        samples = (samples + [item])[-MAX_SAMPLES:]
        try:
          atomic_json(HISTORY, {'schema_version': 1, 'read_only': True,
                                'updated': time.monotonic(), 'interval_target_s': INTERVAL_S,
                                'samples': samples, 'correlation': correlate(samples), 'boot_pair': boot_pair,
                                'boot_peaks': boot_peaks(window, boot_pair)})
        except Exception:
          pass  # The next write can still include this valid observation.
      until = max(time.monotonic() + 1., started + INTERVAL_S)
      if next_boot_sample is not None:
        self.stop.wait(max(0., next_boot_sample - time.monotonic()))
      boot_pair, previous = wait_with_boot_sample(self.stop, until, boot_pair, previous, window=window)
