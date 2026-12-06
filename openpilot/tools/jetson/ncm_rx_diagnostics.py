"""Bounded read-only USB-NCM evidence; no packet capture, tuning or resets."""
import argparse
import json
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


def snapshot(role, receipt=None, *, driver=False, kernel=False):
  """Explicit host-local snapshot. Different hosts' monotonic clocks are not comparable."""
  result = {'host': role, 'sample_mono': time.monotonic(), 'clock_domain': role + '_monotonic',
            'root_cause_confirmed': False, 'read_only': True, 'state': 'unavailable'}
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
    node = Path(device).name if device else ''
    pattern = re.compile(r'cdc_ncm|configfs-gadget|usb0:|usb_state=|usb.*(?:reset|disconnect|error)|(?:ntb|urb).*error', re.I)
    matches = [line[:400] for line in raw.splitlines()
               if pattern.search(line) or (node and 'usb ' + node + ':' in line)]
    result['kernel_evidence'] = {'state': status, 'clock_domain': role + '_kernel_boot',
                                 'lines': matches[-60:], 'root_cause_confirmed': False}
  result['completed_mono'] = time.monotonic()
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--host', choices=('comma', 'jetson'), required=True)
  args = parser.parse_args()
  receipt = ncm.read_json(Path('/run/nexo-ncm-status.json'), {}) if args.host == 'jetson' else None
  print(json.dumps(snapshot(args.host, receipt, driver=True, kernel=True), indent=2, ensure_ascii=False))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
