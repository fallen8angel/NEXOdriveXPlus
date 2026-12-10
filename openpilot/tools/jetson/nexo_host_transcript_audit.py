"""Offline summary of an operator-exported Jetson diagnostic transcript.

No device access, subprocess, CUDA context, model, service or settings changes.
Missing data is unknown, not zero; no inference or retry authorization.
"""
import argparse
import json
import re
from decimal import Decimal

from openpilot.tools.jetson.nexo_usb_topology_evidence import summarize_usb_tree
from openpilot.tools.jetson.nexo_comma_usb_evidence import summarize_comma_usb

MAX_BYTES = 512 * 1024
HEAD = re.compile(r'^===== \d+\. ([A-Z][A-Z0-9 ]+) =====$')
STAMP = re.compile(r'^\[\s*(\d{1,12}(?:\.\d{1,9})?)\]\s+(.*)$')
VM_KEYS = ('allocstall_dma', 'allocstall_dma32', 'allocstall_normal',
           'allocstall_movable', 'pgmajfault', 'oom_kill',
           'compact_stall', 'compact_fail', 'compact_success')
POOL_KEYS = ('page_pool_available_big_pages', 'page_pool_available_pages',
             'page_pool_big_page_size', 'page_pool_pages_to_zero',
             'total_big_page_allocs', 'total_page_allocs')


def sections(raw):
  found = {}
  name = None
  for line in raw.splitlines():
    match = HEAD.fullmatch(line.strip())
    if match:
      name = match[1]
      if name in found:
        raise ValueError('duplicate diagnostic section')
      found[name] = []
    elif name is not None:
      found[name].append(line)
  return found


def console_summary(lines):
  events = []
  monotonic = True
  previous = None
  for line in lines or ():
    match = STAMP.fullmatch(line.strip())
    if not match:
      continue
    when = Decimal(match[1])
    if previous is not None and when < previous:
      monotonic = False
    previous = when
    msg = match[2]
    if 'nvgpu:' in msg and 'PMU wait timeout expired' in msg:
      events.append(('pmu', when))
    elif 'nvgpu:' in msg and '[ERR]' in msg and 'Pending TOP' in msg:
      events.append(('interrupt', when))
    elif 'reboot: Restarting system' in msg:
      events.append(('restart', when))
    elif 'Kernel panic - not syncing' in msg:
      events.append(('panic', when))
    elif 'Out of memory: Killed process' in msg or 'oom-kill:' in msg:
      events.append(('oom', when))
  counts = {kind: sum(e[0] == kind for e in events)
            for kind in ('pmu', 'interrupt', 'restart', 'panic', 'oom')}
  # A short interval describes ordering in one exported console, not causation.
  gap = None
  if monotonic and counts['restart'] == 1 and counts['pmu']:
    restart = next(t for k, t in events if k == 'restart')
    pmu = [t for k, t in events if k == 'pmu' and t <= restart]
    if pmu:
      gap = float(restart - max(pmu))
  return {'timestamped_lines_observed': previous is not None,
          'monotonic_order_observed': monotonic if previous is not None else None,
          'event_counts': counts if previous is not None else None,
          'last_pmu_before_restart_seconds': gap,
          'near_restart_observed': None if gap is None else gap <= 1.0,
          'reboot_cause_confirmed': False, 'gpu_workload_at_event_verified': False}


def counters(lines, keys, pattern):
  result = {k: None for k in keys}
  seen = set()
  for line in lines or ():
    m = re.fullmatch(pattern, line.strip())
    if m and m[1] in result:
      key = m[1]
      if key in seen:
        raise ValueError('duplicate counter')
      seen.add(key)
      value = int(m[2])
      if value <= (1 << 64) - 1:
        result[key] = value
  return result


def summarize(raw):
  if len(raw) > MAX_BYTES:
    raise ValueError('diagnostic transcript too large')
  s = sections(raw.decode('utf-8', errors='strict'))
  if not s:
    raise ValueError('no diagnostic sections')
  def section(*names):
    matched = [s[name] for name in names if name in s]
    if len(matched) > 1:
      raise ValueError('ambiguous diagnostic section aliases')
    return matched[0] if matched else None

  console = console_summary(section('CRASH CONSOLE', 'PREVIOUS SHUTDOWN GPU EVIDENCE'))
  vm = counters(section('MEMORY ALLOCATION EVENTS', 'MEMORY ALLOCATION'), VM_KEYS, r'([a-z0-9_]+)\s+(\d{1,20})')
  pool = counters(s.get('NVMAP PAGEPOOL'), POOL_KEYS,
                  r'(?:/sys/kernel/debug/nvmap/pagepool/)?([a-z0-9_]+):\s*(\d{1,20})')
  config = {line.strip() for line in s.get('MEMORY PRESSURE SUPPORT', [])}
  enabled = 'CONFIG_PSI=y' in config
  disabled = '# CONFIG_PSI is not set' in config
  psi = 'enabled' if enabled and not disabled else 'disabled' if disabled and not enabled else 'unknown'
  sockets = section('ACTIVE JETLINK CONNECTION', 'JETLINK CONNECTION')
  # An ESTAB socket is transport evidence, not proof of inference or HUD frames.
  established = None if sockets is None else any(
    re.match(r'^ESTAB\s+\d+\s+\d+\s+\S+:5599\s+\S+', line.strip())
    for line in sockets)
  # Empty output may be unavailable, so do not report disconnected.
  return {'schema_version': 1, 'scope': 'offline_operator_transcript',
          'prior_console': console, 'vmstat_cumulative': vm,
          'vmstat_rates_measured': False, 'same_boot_as_console_verified': False,
          'psi_kernel_config': psi, 'nvmap_pool_raw': pool,
          'nvmap_missing_fields': [k for k, v in pool.items() if v is None],
          'nvmap_pool_occupancy_verified': False,
          'jetlink_established_observed': True if established else None,
          'usb_topology': summarize_usb_tree(section('USB SPEED', 'USB TOPOLOGY')),
          'comma_usb': summarize_comma_usb(s) if 'USB CONTROLLER' in s else None,
          'live_inference_verified': False, 'physical_hud_verified': False,
          'root_cause_confirmed': False, 'gpu_build_authorized': False,
          'automatic_retry_allowed': False, 'production_activation_allowed': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('transcript', type=argparse.FileType('rb'))
  args = parser.parse_args()
  with args.transcript as stream:
    try:
      report = summarize(stream.read(MAX_BYTES + 1))
    except (UnicodeError, ValueError) as exc:
      parser.error(str(exc))
  print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
