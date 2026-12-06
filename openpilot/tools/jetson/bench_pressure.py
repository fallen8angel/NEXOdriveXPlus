"""Read-only Jetson bench evidence. No network, service, APT or inference changes."""
import argparse
import json
import math
import os
from pathlib import Path
import stat
import time

RESERVE = 13 * 1024**3 // 2
MAX_RECORD = 65536


def read_text(path):
  fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
  with os.fdopen(fd, 'rb') as stream:
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
      raise ValueError('Not a regular file')
    raw = stream.read(MAX_RECORD + 1)
    if len(raw) > MAX_RECORD:
      raise ValueError('Record too large')
    return raw.decode('utf-8')


def reject_constant(value):
  raise ValueError('Nonfinite JSON constant')


def record(path, fields, now, ttl):
  try:
    row = json.loads(read_text(path), parse_constant=reject_constant)
    if not isinstance(row, dict):
      raise ValueError('Not a JSON object')
    stamp = row.get('updated')
    if type(stamp) not in (int, float) or not math.isfinite(stamp) or not 0 <= stamp <= now:
      return {'quality': 'unconfirmed', 'age_s': None}
    age = now - stamp
    if age >= ttl:
      return {'quality': 'stale', 'age_s': round(age, 3)}
    selected = {key: row.get(key) for key in fields}
    # Also reject exponent overflows and nonfinite nested values.
    json.dumps(selected, allow_nan=False)
    return {'quality': 'fresh', 'age_s': round(age, 3), **selected}
  except (OSError, ValueError, TypeError, OverflowError):
    return {'quality': 'unavailable', 'age_s': None}


def memory(path):
  try:
    result = {}
    for line in read_text(path).splitlines():
      parts = line.split()
      if len(parts) == 3 and parts[0] in ('MemAvailable:', 'Shmem:', 'CmaFree:') and parts[2] == 'kB':
        value = int(parts[1])
        if value < 0:
          raise ValueError('Negative memory value')
        result[parts[0][:-1]] = value * 1024
    return result
  except (OSError, ValueError):
    return {}


def sample(run=Path('/run'), hud=Path('/dev/shm/nexo-jetson'), mem=Path('/proc/meminfo'), now=None):
  # A record updated during this snapshot is conservatively unconfirmed.
  now = time.monotonic() if now is None else now
  return {
    'mono_s': now,
    'memory_bytes': memory(mem),
    'apt': record(run / 'nexo-apt-pressure.json',
                  ('state', 'available_before', 'available_after', 'removed_bytes'), now, 65),
    'ncm': record(run / 'nexo-ncm-status.json',
                  ('state', 'carrier', 'interface_index', 'first_ready_delay_s', 'boot_wait_observed_s',
                   'carrier_loss_observations', 'interface_changes', 'ready_recoveries', 'data_counters'), now, 8),
    'hud': record(hud / 'hud-recovery.json',
                  ('state', 'renderer_stage', 'input_requested', 'blocked'), now, 2),
    'display': record(hud / 'ncm-display.json',
                      ('transport', 'inference_enabled', 'state', 'hello_complete', 'connection_anomalies',
                       'last_transport_error'), now, 5),
  }


def summarize(rows):
  values = [r['memory_bytes'].get('MemAvailable') for r in rows]
  measured = [v for v in values if type(v) is int]
  counters = {}
  for key in ('carrier_loss_observations', 'interface_changes', 'ready_recoveries'):
    series = [r['ncm'].get(key) for r in rows]
    valid = all(type(v) is int and v >= 0 for v in series)
    counters[key] = (series[-1] - series[0] if valid and len(series) >= 2
                     and all(a <= b for a, b in zip(series, series[1:])) else None)
  return {
    'samples': len(rows),
    'reserve_bytes': RESERVE,
    'minimum_available_bytes': min(measured) if measured else None,
    'all_samples_at_or_above_reserve': bool(rows) and len(measured) == len(rows) and min(measured) >= RESERVE,
    'apt_observed_states': sorted({r['apt']['state'] for r in rows
                                  if r['apt']['quality'] == 'fresh' and isinstance(r['apt'].get('state'), str)}),
    'all_samples_ncm_ready': bool(rows) and all(r['ncm'].get('state') == 'ready' for r in rows),
    'all_samples_display_inference_off': bool(rows) and all(
      r['display'].get('transport') == 'ncm-tcp' and r['display'].get('inference_enabled') is False for r in rows),
    'ncm_counter_delta': counters,
    'observed_rx_error_increase': any(isinstance(r['ncm'].get('data_counters'), dict)
      and r['ncm']['data_counters'].get('state') == 'rx_errors_increasing' for r in rows),
    'physical_hud_verified': False,
    'ai_admission_verified': False,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--samples', type=int, default=21)
  parser.add_argument('--interval', type=float, default=2)
  args = parser.parse_args()
  if not 1 <= args.samples <= 120 or not 0.5 <= args.interval <= 10:
    parser.error('samples must be 1..120 and interval 0.5..10 seconds')
  rows = []
  for i in range(args.samples):
    if i:
      time.sleep(args.interval)
    rows.append(sample())
  print(json.dumps({'read_only': True, 'summary': summarize(rows), 'samples': rows},
                   indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
