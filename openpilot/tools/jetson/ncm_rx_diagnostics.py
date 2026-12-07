"""Bounded read-only USB-NCM evidence; no packet capture, tuning or resets."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time

from openpilot.tools.jetson import protected_ncm as ncm

DRIVER_STATS = ('rx_ntbs', 'rx_overhead', 'tx_ntbs', 'tx_overhead',
                'tx_reason_ntb_full', 'tx_reason_ndp_full', 'tx_reason_timeout',
                'tx_reason_max_datagram', 'rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped')
COUNTERS = ('rx_packets', 'rx_errors', 'rx_dropped', 'rx_length_errors', 'rx_crc_errors',
            'rx_frame_errors', 'rx_fifo_errors', 'rx_over_errors', 'tx_packets', 'tx_errors',
            'tx_dropped', 'rx_bytes', 'tx_bytes')


def parse_driver_stats(raw):
  result = {}
  for line in raw.splitlines():
    match = re.fullmatch(r'\s*([a-z0-9_]+):\s*([0-9]{1,20})\s*', line)
    if match and match[1] in DRIVER_STATS:
      result[match[1]] = int(match[2])
  return result


def optional_command(args):
  try:
    result = subprocess.run(args, capture_output=True, text=True, errors='replace', timeout=2, check=False)
    if result.returncode == 0:
      return 'available', result.stdout[-262144:]
    return 'unavailable', ''
  except (OSError, subprocess.SubprocessError):
    return 'unavailable', ''


def boot_id():
  try:
    value = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return value if re.fullmatch(r'[0-9a-f-]{36}', value) else None
  except OSError:
    return None


def snapshot(role, receipt=None, *, driver=False, kernel=False):
  """Explicit host-local snapshot. Different hosts' monotonic clocks are not comparable."""
  result = {'host': role, 'sample_mono': time.monotonic(), 'clock_domain': role + '_monotonic',
            'boot_id': boot_id(), 'root_cause_confirmed': False, 'read_only': True, 'state': 'unavailable'}
  if role not in ('comma', 'jetson'):
    raise ValueError('Unknown diagnostic host')
  if role == 'comma':
    interface = 'usb0'
    device = None
  else:
    receipt = receipt or {}
    interface = receipt.get('interface')
    if not isinstance(interface, str) or re.fullmatch(r'[a-zA-Z0-9_.:-]{1,15}', interface) is None or interface in ('.', '..'):
      return result
    try:
      device = ncm.usb_device(interface)
    except (OSError, ValueError):
      return result
  base = ncm.NET / interface
  try:
    before = (base / 'ifindex').read_text().strip()
    values = {}
    for key in COUNTERS:
      try:
        val = int((base / 'statistics' / key).read_text())
        if val >= 0:
          values[key] = val
      except (OSError, ValueError):
        pass
    carrier = (base / 'carrier').read_text().strip()
    if before != (base / 'ifindex').read_text().strip() or (device is not None and ncm.usb_device(interface) != device):
      return result
    result.update(state='observed' if {'rx_errors', 'tx_dropped'} <= values.keys() else 'incomplete',
                  interface=interface, interface_index=int(before), carrier=carrier, totals=values)
  except (OSError, ValueError):
    return result
  if device is not None:
    result['usb_topology'] = ncm.usb_topology(device)
    result['usb_device'] = str(device)
  if driver:
    status, raw = optional_command(['ethtool', '-S', interface])
    stats = parse_driver_stats(raw)
    result['driver_stats'] = {'state': 'observed' if stats else 'unsupported_or_unavailable',
                              'command_state': status, 'totals': stats,
                              'missing': sorted(set(DRIVER_STATS) - stats.keys())}
    try:
      if before != (base / 'ifindex').read_text().strip() or (device is not None and ncm.usb_device(interface) != device):
        result['driver_stats'] = {'state': 'device_changed'}
    except (OSError, ValueError):
      result['driver_stats'] = {'state': 'device_changed'}
  if kernel:
    status, raw = optional_command(['dmesg'])
    source = 'dmesg'
    if status != 'available':
      status, raw = optional_command(['journalctl', '-k', '-b', '--no-pager', '-n', '200', '-o', 'short-monotonic'])
      source = 'journalctl_kernel_current_boot'
    node = Path(device).name if device else ''
    pattern = re.compile(r'cdc_ncm|configfs-gadget|usb0:|usb_state=|usb.*(?:reset|disconnect|error)|(?:ntb|urb).*error', re.I)
    matches = [line[:400] for line in raw.splitlines()
               if pattern.search(line) or (node and 'usb ' + node + ':' in line)]
    result['kernel_evidence'] = {'state': status, 'source': source, 'clock_domain': role + '_kernel_boot',
                                 'lines': matches[-60:], 'root_cause_confirmed': False}
  result['completed_mono'] = time.monotonic()
  return result


def counter_delta(before, after):
  """Never subtract counters across device/boot changes or counter resets."""
  same = (before.get('state') == after.get('state') == 'observed'
          and before.get('host') == after.get('host')
          and before.get('carrier') == after.get('carrier') == '1'
          and bool(before.get('boot_id')) and before.get('boot_id') == after.get('boot_id')
          and bool(before.get('interface')) and before.get('interface') == after.get('interface')
          and type(before.get('interface_index')) is int
          and before.get('interface_index') == after.get('interface_index')
          and before.get('usb_device') == after.get('usb_device'))
  a, b = before.get('sample_mono'), after.get('sample_mono')
  if not same or type(a) not in (int, float) or type(b) not in (int, float) or not math.isfinite(a) or not math.isfinite(b) or not 0 < b-a <= 30:
    return {'state': 'not_comparable'}
  def difference(old, new, keys):
    common = [k for k in keys if type(old.get(k)) is int and type(new.get(k)) is int
              and old[k] >= 0 and new[k] >= 0]
    if any(new[k] < old[k] for k in common):
      return None
    return {k: new[k]-old[k] for k in common}
  delta = difference(before.get('totals', {}), after.get('totals', {}), COUNTERS)
  if delta is None:
    return {'state': 'counter_reset'}
  if not {'rx_errors', 'tx_dropped'} <= delta.keys():
    return {'state': 'incomplete', 'delta': delta}
  driver_delta = difference((before.get('driver_stats') or {}).get('totals', {}),
                            (after.get('driver_stats') or {}).get('totals', {}), DRIVER_STATS)
  return {'state': 'observed', 'interval_s': b-a, 'delta': delta,
          'driver_delta': driver_delta, 'root_cause_confirmed': False}


def paired_interval(before, after):
  """Compare adjacent samples in observer order, not cross-host clock time."""
  comma = counter_delta(before.get('comma', {}), after.get('comma', {}))
  jetson = counter_delta(before.get('jetson', {}), after.get('jetson', {}))
  result = {'comma': comma, 'jetson': jetson, 'relation': 'not_comparable',
            'root_cause_confirmed': False, 'packet_loss_rate_verified': False,
            'clock_alignment': 'observer_order_only'}
  if comma['state'] == jetson['state'] == 'observed':
    tx, rx = comma['delta']['tx_dropped'], jetson['delta']['rx_errors']
    result['relation'] = ('both_increased' if tx and rx else 'comma_tx_drop_only' if tx
                          else 'jetson_rx_error_only' if rx else 'neither_increased')
  return result


def session_health(network, display, now=None):
  """Freshness and recovery evidence are independent of carrier, as in Carrot link status.

  Both receipts are Jetson-local. Never align Comma monotonic timestamps with them.
  A current connection after a retry is not proof of stable HUD delivery.
  """
  now = time.monotonic() if now is None else now
  def fresh(row):
    stamp = row.get('updated')
    return type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= now - stamp < 5

  network = network if isinstance(network, dict) else {}
  display = display if isinstance(display, dict) else {}
  result = {'state': 'unconfirmed', 'root_cause_confirmed': False, 'read_only': True,
            'packet_loss_rate_verified': False, 'physical_hud_verified': False}
  if not fresh(network) or not fresh(display) or display.get('transport') != 'ncm-tcp':
    return result
  if network.get('state') != 'ready' or network.get('carrier') != '1':
    return dict(result, state='link_unavailable')
  counters = network.get('data_counters')
  counters = counters if isinstance(counters, dict) else {}
  sample = counters.get('sample_mono')
  data_fresh = type(sample) in (float, int) and math.isfinite(sample) and 0 <= now-sample < 5
  events = display.get('diagnostic_events')
  events = events[-32:] if isinstance(events, list) else []
  recent = []
  for row in events:
    if not isinstance(row, dict) or row.get('state') != 'retrying' or row.get('previous') != 'connected':
      continue
    stamp = row.get('at')
    if type(stamp) not in (int, float) or not math.isfinite(stamp) or not 0 <= now-stamp <= 60:
      continue
    error = str(row.get('error') or '')[:200]
    category = ('idle_timeout' if 'idle timeout' in error.lower() else
                'peer_reset' if 'reset by peer' in error.lower() else
                'peer_disconnected' if 'peer disconnected' in error.lower() else 'other')
    usb = row.get('usb_link')
    recent.append({'category': category, 'age_s': round(now-stamp, 3),
                   'carrier': usb.get('carrier') if isinstance(usb, dict) else None})
  src = display.get('source_state')
  stalled = isinstance(src, dict) and src.get('reason') == 'snapshot_producer_stalled'
  rx = data_fresh and counters.get('state') == 'rx_errors_increasing'
  result.update(state=('degraded' if rx or recent or stalled else
                       'not_connected' if display.get('state') != 'connected' else
                       'observed_without_recent_fault' if data_fresh and counters.get('state') == 'no_new_rx_errors' else 'unconfirmed'),
                display_state=display.get('state'), rx_error_increase=rx,
                recent_retries=recent, recent_retry_count=len(recent),
                connection_anomalies=display.get('connection_anomalies'),
                transport_recoveries=display.get('transport_recoveries'),
                producer_stall_reported=stalled, event_window_s=60,
                inference_enabled=display.get('inference_enabled'))
  return result


def version_relation(comma, jetson):
  def valid(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{40}', value) is not None
  return {'state': ('match' if comma == jetson else 'mismatch') if valid(comma) and valid(jetson) else 'unconfirmed',
          'comma': comma if valid(comma) else None, 'jetson': jetson if valid(jetson) else None,
          'root_cause_confirmed': False}


def quality_summary(receipt):
  """Distinguish link readiness from data integrity and startup wait."""
  receipt = receipt if isinstance(receipt, dict) else {}
  data = receipt.get('data_counters') or {}
  recent = receipt.get('data_error_history') or []
  recent = [r for r in recent[-32:] if isinstance(r, dict)] if isinstance(recent, list) else []
  now = data.get('sample_mono')
  active = data.get('state') == 'rx_errors_increasing'
  age = time.monotonic() - now if type(now) in (int, float) and math.isfinite(now) else None
  fresh = age is not None and 0 <= age < 5
  state = ('unconfirmed' if not fresh or receipt.get('state') != 'ready' else
           'degraded' if active else 'no_new_rx_errors_observed' if data.get('state') == 'no_new_rx_errors' else 'unconfirmed')
  return {'state': state, 'sample_age_s': age, 'recent_error_samples': len(recent),
          'recent_rx_error_delta_sum': sum(r.get('delta', {}).get('rx_errors', 0) for r in recent),
          'startup_wait_observed_s': (receipt.get('boot_wait_observed_s') or {}).get('waiting_usb'),
          'carrier_loss_observations': receipt.get('carrier_loss_observations'),
          'usb_speed_mbps': (data.get('usb_parameters') or {}).get('speed'),
          'root_cause_confirmed': False, 'packet_loss_rate_verified': False}


# Fixed remote script: no user interpolation, no packet contents, no settings writes.
COMMA_SAMPLE = """import json, time, subprocess
from pathlib import Path
def offroad():
  try:
    Path('/data/nexo_jetlink_enabled').lstat()
    return False
  except FileNotFoundError:
    pass
  except OSError:
    return False
  try:
    return (Path('/data/params/d/IsOffroad').read_text().strip() == '1'
            and Path('/data/params/d/IsOnroad').read_text().strip() == '0')
  except OSError:
    return False
r = {'host': 'comma', 'interface': 'usb0', 'state': 'unavailable',
     'sample_mono': time.monotonic(), 'offroad_allowed': False}
try:
  if offroad():
    p = Path('/sys/class/net/usb0')
    idx = int((p/'ifindex').read_text())
    r.update(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
             interface_index=idx, carrier=(p/'carrier').read_text().strip())
    totals = {}
    for k in %s:
      try:
        v = int((p/'statistics'/k).read_text())
        if v >= 0:
          totals[k] = v
      except (OSError, ValueError):
        pass
    udc = []
    for entry in sorted(Path('/sys/class/udc').glob('*'))[:8]:
      item = {'name': entry.name[:80]}
      for key in ('state', 'current_speed', 'maximum_speed'):
        try:
          item[key] = (entry/key).read_text().strip()[:80]
        except OSError:
          pass
      udc.append(item)
    # Same read-only power role/voter nodes as upstream tools/jetlink/usb_power.py.
    # No power vote, USB role or gadget writes; attached-port safety is preserved.
    power = {}
    for key, path in (
        ('power_role', '/sys/class/usbpd/usbpd0/current_pr'),
        ('data_role', '/sys/class/usbpd/usbpd0/current_dr'),
        ('force_active', '/sys/kernel/debug/pmic-votable/USB_ICL/force_active'),
        ('force_val', '/sys/kernel/debug/pmic-votable/USB_ICL/force_val')):
      try:
        power[key] = Path(path).read_text().strip()[:80]
      except OSError:
        power[key] = None
    try:
      version = subprocess.run(['git', '-C', '/data/openpilot', 'rev-parse', 'HEAD'],
                               capture_output=True, text=True, timeout=1, check=False)
      r['source_commit'] = version.stdout.strip()[:40] if version.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
      r['source_commit'] = None
    r['usb_power_readback'] = power
    if idx == int((p/'ifindex').read_text()) and offroad():
      r.update(totals=totals, usb_gadget_udc=udc, offroad_allowed=True,
               state='observed' if {'rx_errors','tx_dropped'} <= totals.keys() else 'incomplete')
except (OSError, ValueError):
  pass
print(json.dumps(r))
""" % (COUNTERS,)


def comma_sample(target, identity_file=None):
  from openpilot.tools.jetson.ssh_preflight import COMMA, JETSON, SSHFailure, ncm_check, ssh_args
  if not target.endswith('@' + COMMA):
    raise ValueError('Only the fixed Comma USB peer is supported')
  args = ssh_args(target, identity_file)
  try:
    route = ncm_check(target)
  except SSHFailure as error:
    return {'host': 'comma', 'state': 'unavailable', 'offroad_allowed': False,
            'code': error.diagnosis.get('code'), 'ncm_reason': error.diagnosis.get('ncm_reason')}
  args[1:1] = ['-S', 'none', '-4', '-b', JETSON, '-o', 'Hostname=' + COMMA,
               '-o', 'ProxyCommand=none', '-o', 'ProxyJump=none', '-o', 'CanonicalizeHostname=no',
               '-o', 'ClearAllForwardings=yes', '-o', 'PermitLocalCommand=no']
  try:
    run = subprocess.run(args + ['python3', '-S', '-'], input=COMMA_SAMPLE,
                         capture_output=True, text=True, timeout=7, check=False)
    value = json.loads(run.stdout) if run.returncode == 0 and len(run.stdout) < 8192 else {}
    if isinstance(value, dict) and value.get('host') == 'comma':
      value['verified_usb_route'] = route.get('interface')
      return value
  except (OSError, ValueError, subprocess.SubprocessError):
    pass
  return {'host': 'comma', 'state': 'unavailable', 'offroad_allowed': False}


def paired_observation(target, identity_file=None, *, samples=5, interval=2):
  """Manual, bounded passive Offroad observation. Never starts load or inference."""
  if type(samples) is not int or not 2 <= samples <= 6 or not 1 <= interval <= 3:
    raise ValueError('Use 2..6 samples and 1..3 seconds interval')
  rows, intervals = [], []
  for i in range(samples):
    start = time.monotonic()
    comma = comma_sample(target, identity_file)
    if comma.get('offroad_allowed') is not True:
      return {'state': 'blocked', 'reason': 'offroad_or_peer_unverified', 'samples': rows,
              'intervals': intervals, 'read_only': True, 'root_cause_confirmed': False}
    receipt = ncm.read_json(Path('/run/nexo-ncm-status.json'), {})
    jetson = snapshot('jetson', receipt, driver=True, kernel=i == samples-1)
    if jetson.get('interface') != comma.get('verified_usb_route'):
      jetson['state'] = 'route_interface_unconfirmed'
    try:
      display = ncm.read_json(Path('/dev/shm/nexo-jetson/ncm-display.json'), {})
    except (OSError, ValueError, RecursionError):
      display = {}
    try:
      installed = Path('/opt/carrot-jetlink/current/SOURCE_COMMIT').read_text().strip()
    except OSError:
      installed = None
    row = {'observer_start_mono': start, 'observer_end_mono': time.monotonic(), 'comma': comma,
           'jetson': jetson, 'quality': quality_summary(receipt),
           'session_health': session_health(receipt, display),
           'version_relation': version_relation(comma.get('source_commit'), installed)}
    if rows:
      intervals.append(paired_interval(rows[-1], row))
    rows.append(row)
    if i < samples-1:
      time.sleep(interval)
  return {'state': 'observed' if any(r['relation'] != 'not_comparable' for r in intervals) else 'inconclusive',
          'samples': rows, 'intervals': intervals,
          'read_only': True, 'load_generated': False, 'root_cause_confirmed': False,
          'packet_loss_rate_verified': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--host', choices=('comma', 'jetson'), required=True)
  parser.add_argument('--peer', help='Optional fixed Comma USB peer for paired passive Jetson observation')
  parser.add_argument('--identity-file')
  parser.add_argument('--samples', type=int, default=5)
  args = parser.parse_args()
  if args.peer:
    if args.host != 'jetson':
      parser.error('Paired observation runs on Jetson only')
    print(json.dumps(paired_observation(args.peer, args.identity_file, samples=args.samples), indent=2, ensure_ascii=False))
    return 0
  receipt = ncm.read_json(Path('/run/nexo-ncm-status.json'), {}) if args.host == 'jetson' else None
  print(json.dumps(snapshot(args.host, receipt, driver=True, kernel=True), indent=2, ensure_ascii=False))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
