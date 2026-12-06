"""Read-only Jetson bench evidence. No network, service, APT or inference changes."""
import argparse
import json
import math
import os
from pathlib import Path
import stat
import socket
import subprocess
import re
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
                       'last_transport_error', 'state_health', 'state_soft_expiries', 'state_late_replies',
                       'hud_clock_reject_count', 'hud_clock_recovery_pending'), now, 5),
  }


def driver_evidence(role):
  """Opt-in, read-only, verified interface; no configfs/driver writes."""
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  try:
    if role == 'comma':
      interface = ncm.comma_interface()
      ncm.require_usb_route(interface)
    else:
      interface = ncm.host_interface('')
      ncm.require_usb_route(interface, ncm.JETSON_ADDR, ncm.COMMA_ADDR, host=True)
    index = socket.if_nametoindex(interface)
    result = {'quality': 'verified', 'interface': interface, 'ifindex': index, 'role': role,
              'mono_s': time.monotonic(), 'totals': {}, 'driver_counters': {}, 'driver_counter_status': 'unavailable', 'gadget': {}}
    for key in ('rx_packets', 'rx_errors', 'rx_dropped', 'rx_bytes', 'rx_length_errors',
                'rx_crc_errors', 'rx_frame_errors', 'rx_fifo_errors', 'rx_over_errors',
                'tx_packets', 'tx_errors', 'tx_dropped', 'tx_bytes'):
      try:
        value = int((ncm.NET_CLASS / interface / 'statistics' / key).read_text())
        if value >= 0:
          result['totals'][key] = value
      except (OSError, ValueError):
        continue
    if role == 'comma':
      for function in ncm.GADGET_ROOT.glob('*/configs/*/ncm.*'):
        if ((function / 'ifname').read_text().strip() != interface
            or not (function.parents[2] / 'UDC').read_text().strip()):
          continue
        for key in ('qmult', 'ntb_input_size', 'ntb_out_size', 'ntb_format'):
          try:
            raw = (function / key).read_text().strip()
            if re.fullmatch(r'[0-9]{1,12}', raw):
              result['gadget'][key] = raw
          except OSError:
            pass
    # ethtool -S is a read-only query. Only numeric counters are retained.
    try:
      output = subprocess.run(['ethtool', '-S', interface], capture_output=True,
                              text=True, timeout=3, check=False)
      result['driver_counter_status'] = 'unsupported_or_denied' if output.returncode else 'no_numeric_counters'
      if output.returncode == 0:
        for line in output.stdout[:32768].splitlines():
          match = re.fullmatch(r'\\s*([a-zA-Z0-9_.-]{1,80}):\\s*([0-9]{1,20})\\s*', line)
          if match:
            result['driver_counters'][match.group(1)] = int(match.group(2))
        if result['driver_counters']:
          result['driver_counter_status'] = 'observed'
    except FileNotFoundError:
      result['driver_counter_status'] = 'ethtool_missing'
    except subprocess.TimeoutExpired:
      result['driver_counter_status'] = 'query_timeout'
    except (OSError, subprocess.SubprocessError):
      result['driver_counter_status'] = 'query_failed'
    if socket.if_nametoindex(interface) != index or (ncm.NET_CLASS / interface / 'carrier').read_text().strip() != '1':
      raise ValueError('Interface changed')
    return result
  except (OSError, ValueError, ncm.LinkError):
    return {'quality': 'unavailable', 'role': role}


def driver_delta(first, last):
  if (first.get('quality') != 'verified' or last.get('quality') != 'verified'
      or any(first.get(k) != last.get(k) for k in ('role', 'interface', 'ifindex'))):
    return {'quality': 'unconfirmed'}
  elapsed = last['mono_s'] - first['mono_s']
  if elapsed <= 0:
    return {'quality': 'unconfirmed'}
  result = {'quality': 'verified', 'elapsed_s': elapsed,
            'driver_counter_status': [first.get('driver_counter_status'), last.get('driver_counter_status')]}
  for group in ('totals', 'driver_counters'):
    before, after = first[group], last[group]
    common = before.keys() & after.keys()
    result[group] = {key: after[key] - before[key] for key in sorted(common) if after[key] >= before[key]}
    result[group + '_reset'] = sorted(key for key in common if after[key] < before[key])
  result['rx_errors_per_s'] = result['totals']['rx_errors'] / elapsed if 'rx_errors' in result['totals'] else None
  return result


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
    'display_sample_quality': {quality: sum(r['display'].get('quality') == quality for r in rows)
                               for quality in ('fresh', 'unconfirmed', 'stale', 'unavailable')},
    'display_connected_samples': sum(r['display'].get('quality') == 'fresh' and r['display'].get('state') == 'connected' for r in rows),
    'display_inference_on_samples': sum(r['display'].get('quality') == 'fresh' and r['display'].get('inference_enabled') is True for r in rows),
    'renderer_waiting_without_input_samples': sum(r.get('hud', {}).get('quality') == 'fresh'
      and r['hud'].get('state') == 'waiting_data' and r['hud'].get('input_requested') is False for r in rows),
    'physical_hud_verified': False,
    'ai_admission_verified': False,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--samples', type=int, default=21)
  parser.add_argument('--interval', type=float, default=2)
  parser.add_argument('--link-role', choices=('comma', 'jetson'), help='Optional verified link driver evidence')
  parser.add_argument('--trial-label', choices=('baseline', 'alternate-cable', 'alternate-port', 'hub-bypass', 'repeat'), default='baseline')
  args = parser.parse_args()
  if not 1 <= args.samples <= 120 or not 0.5 <= args.interval <= 10:
    parser.error('samples must be 1..120 and interval 0.5..10 seconds')
  first = driver_evidence(args.link_role) if args.link_role else None
  rows = []
  for i in range(args.samples):
    if i:
      time.sleep(args.interval)
    rows.append(sample())
  report = {'read_only': True, 'trial_label': args.trial_label, 'summary': summarize(rows), 'samples': rows}
  if first is not None:
    last = driver_evidence(args.link_role)
    report['driver_evidence'] = {'first': first, 'last': last, 'delta': driver_delta(first, last)}
  print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
