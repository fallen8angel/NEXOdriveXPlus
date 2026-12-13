"""Explicit, detached-vehicle N16 bench. No persistent unit or boot changes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time

from openpilot.tools.jetson.comma_research_audit import pss_snapshot
from openpilot.tools.jetson.nexo_n16_build_environment import SERVICES
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes, save_json
from openpilot.tools.jetson.nexo_n16_memory_admission import RUNTIME_FLOOR as MEMORY_FLOOR
from openpilot.tools.jetson.nexo_n16_upstream_audit import ROOT
from openpilot.tools.jetson.ssh_preflight import CommaGuard

SERVER, HUD, BOOT, XORG, WIFI, NCM = SERVICES
DISPLAY = (XORG, BOOT, HUD)
UNIT = 'nexo-n16-display-bench'
PROFILE = 'lean-relay-v1'
HISTORY = 'nexo-n16-display-lean'
SERVER_PROFILE = 'pause-jetlink-v2'
SERVER_HISTORY = 'nexo-n16-display-jetlink-v2'
WITH_SERVER = (SERVER, *DISPLAY)
SETTLE_SAMPLES = 7
EXTRA_SAMPLES = 8
EXTRA_MS = 20_000
TRACE_FIELDS = ('MemFree', 'AnonPages', 'Cached', 'CmaFree', 'Shmem', 'SUnreclaim', 'SwapFree', 'Dirty', 'Writeback')
MAX_SPREAD = 4 * 1024**2
ARM = '/run/' + UNIT + '/armed'
MODULE = 'openpilot.tools.jetson.nexo_n16_display_bench'
CONTROL = '/usr/bin/systemctl'
PROPAGATES = ('RequiredBy', 'RequisiteOf', 'BoundBy', 'ConsistsOf', 'PropagatesStopTo')
FIELDS = ('Id', 'LoadState', 'ActiveState', 'SubState', 'MainPID', 'NRestarts', 'Requires', 'After',
          'UnitFileState', 'MemoryCurrent', 'Job', *PROPAGATES)
RECOVERY = f"/bin/sh -c 'if test -f {ARM}; then exec {CONTROL} start {' '.join(DISPLAY)}; fi'"
SERVER_RECOVERY = f"/bin/sh -c 'if test -f {ARM}; then exec {CONTROL} start {' '.join(WITH_SERVER)}; fi'"


def history(pause_server):
  return SERVER_HISTORY if pause_server else HISTORY


def footprint(pid):
  if not pid:
    return {}
  snap = pss_snapshot(pid)
  return {k: snap.get(k + '_bytes') for k in ('Rss', 'Pss', 'Private_Dirty')}


def transient(build, pause_server=False):
  # No caller-supplied command, unit, path, model or SSH target. Only the lock and
  # recovery belong to root. Never execute Python from the DATA partition as root.
  recovery = SERVER_RECOVERY if pause_server else RECOVERY
  return ['sudo', '-n', '/usr/bin/systemd-run', '--collect', '--wait', '--pipe', '--unit=' + UNIT,
          '--property=Type=exec', '--property=KillMode=control-group', '--property=TimeoutStopSec=60',
          '--property=RuntimeMaxSec=' + ('4920' if build else '300'),
          '--property=RuntimeDirectory=' + UNIT, '--property=ExecStopPost=' + recovery,
          '--working-directory=' + str(ROOT / 'current'),
          '/usr/bin/flock', '-n', '/run/carrot-jetlink-update.lock', '/usr/sbin/runuser', '-u', 'jetlink', '--',
          str(ROOT / 'venv/bin/python'), '-B', '-m', MODULE, '--inside', '--confirm-disconnected',
          *(['--pause-jetlink'] if pause_server else []), '--launcher-pid', str(os.getpid()), '--build' if build else '--measure']


def launch(build, pause_server=False):
  # With ssh -T the launcher loses its parent or pipe on disconnect. The
  # system service owns recovery even if the launcher or worker is killed.
  parent = os.getppid()
  script = Path(__file__).with_name('nexo_n16_heartbeat.py').resolve(strict=True)
  print('launcher before exec (bytes)', footprint(os.getpid()), flush=True)
  command = transient(build, True) if pause_server else transient(build)
  with subprocess.Popen(command, stdin=subprocess.PIPE, bufsize=0) as service:
    writer = service.stdin.fileno()
    os.set_inheritable(writer, True)
    os.write(writer, b'%d\n' % time.monotonic_ns())
    # Keep the SSH PID, parent, child, monotonic clock and pipe. Release the
    # imported management code before measuring the real steady-state cost.
    os.execv(sys.executable, [sys.executable, '-I', '-S', '-B', str(script), str(parent), str(service.pid), str(writer)])


def heartbeat():
  try:
    data = os.read(0, 65536)
  except BlockingIOError:
    return
  if not data or not data.endswith(b'\n') or not data.splitlines()[-1].isdigit():
    raise RuntimeError('Operator link closed')
  return int(data.splitlines()[-1])


def units():
  raw = subprocess.run([CONTROL, 'show', '--no-pager', '--all', '--property=' + ','.join(FIELDS), *SERVICES],
                       check=True, capture_output=True, text=True, timeout=2).stdout
  rows = {}
  for block in raw.strip().split('\n\n'):
    row = dict(line.split('=', 1) for line in block.splitlines() if '=' in line)
    if row.get('LoadState') != 'loaded' or row.get('Id') in rows:
      raise RuntimeError('Missing or ambiguous service')
    rows[row['Id']] = row
  if set(rows) != set(SERVICES):
    raise RuntimeError('Incomplete service inventory')
  return rows


def verify_topology(rows, pause_server=False):
  if pause_server:
    server = rows[SERVER]
    if (server['UnitFileState'] != 'enabled' or server.get('Job')
        or NCM not in server['After'].split() or any(server[key] for key in PROPAGATES)):
      raise RuntimeError('Unsafe Jetlink stop dependency, job or startup configuration')
  # Stop propagation to any other unit would invalidate the control group.
  for name in DISPLAY:
    row = rows[name]
    others = {u for field in PROPAGATES for u in row[field].split()} - set(DISPLAY)
    if others or row.get('Job') or (name == BOOT and any(row[k] for k in PROPAGATES)):
      raise RuntimeError(f'Unsafe stop dependency or queued job: {name} {sorted(others)}')
    if row['UnitFileState'] != 'enabled' and not (name == XORG and row['UnitFileState'] == 'static'):
      raise RuntimeError('Persistent startup not established: ' + name)
  if any(XORG not in rows[HUD][key].split() for key in ('Requires', 'After')):
    raise RuntimeError('Missing HUD startup dependency on Xorg')


def matches(rows, paused):
  for name, row in rows.items():
    expected = ('inactive', 'dead') if name in paused else ('active', 'running')
    if (row['ActiveState'], row['SubState']) != expected or row.get('Job'):
      return False
    if (int(row['MainPID']) > 0) != (name not in paused):
      return False
  return True


def retained(rows, pause_server=False):
  names = (WIFI, NCM) if pause_server else (SERVER, WIFI, NCM)
  return {name: (rows[name]['MainPID'], rows[name]['NRestarts']) for name in names}


def verify_server_config():
  raw = subprocess.check_output([CONTROL, 'show', SERVER, '-p', 'Environment', '--value'], text=True, timeout=2)
  env = shlex.split(raw)
  for key, expected in (('NEXO_JETLINK_DISPLAY_ONLY', '1'), ('NEXO_JETLINK_TRANSPORT', 'ncm-tcp')):
    if [item for item in env if item.startswith(key + '=')] != [key + '=' + expected]:
      raise RuntimeError('Live Jetlink unit must be Display Only on USB-NCM')


def network_identity(rows, config):
  from openpilot.tools.jetson.protected_ncm import RUN, signature
  status = json.loads((RUN / 'nexo-ncm-status.json').read_bytes())
  if (status['state'] != 'ready' or status['carrier'] != '1'
      or status['configuration'] != signature(json.loads(config))
      or status['worker_pid'] != int(rows[NCM]['MainPID'])
      or not 0 <= time.monotonic() - status['updated'] < 5):
    raise RuntimeError('Missing, stale or changed USB-NCM status')
  # Do not require a Wi-Fi association at a disconnected bench. Preserve
  # existing links and notice carrier changes without collecting SSIDs.
  wifi = tuple(sorted((p.parent.name, (p.parent / 'ifindex').read_text().strip(),
                       (p.parent / 'operstate').read_text().strip())
                      for p in Path('/sys/class/net').glob('*/wireless')))
  return (status['interface_index'], status['ready_recoveries'], status['interface_changes'],
          status['carrier_loss_observations'], wifi)


def listener_matches(pid):
  # The server has CAP_NET_RAW. An unprivileged ss may omit the owner.
  raw = subprocess.check_output(['sudo', '-n', '/usr/bin/ss', '-H', '-ltnp', 'sport', '=', ':5599'],
                                text=True, timeout=2, stdin=subprocess.DEVNULL)
  if not pid:
    return not raw.strip()
  lines = raw.strip().splitlines()
  return (len(lines) == 1 and len(fields := lines[0].split()) >= 4
          and re.fullmatch(r'192\.168\.100\.250(?:%[A-Za-z0-9_.:-]+)?:5599', fields[3]) is not None
          and f'pid={pid},' in lines[0])


def restored_units(pause_server):
  deadline = time.monotonic() + 30
  while True:
    rows = units()
    if matches(rows, ()) and (not pause_server or listener_matches(int(rows[SERVER]['MainPID']))):
      return rows
    if not pause_server or time.monotonic() >= deadline:
      raise RuntimeError('Recovery unconfirmed (services or TCP 5599). Armed systemd fallback')
    time.sleep(.5)


def identity():
  commit = (ROOT / 'current/SOURCE_COMMIT').read_text().strip()
  if not re.fullmatch('[a-f0-9]{40}', commit):
    raise RuntimeError('Invalid installed commit')
  return {'commit': commit, 'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def privileged(*cmd, timeout=5):
  subprocess.run(['sudo', '-n', *cmd], check=True, timeout=timeout, stdin=subprocess.DEVNULL)


def evaluate(report):
  normal, boot, quiet = (report[k]['available_bytes'] for k in ('before', 'boot_paused', 'display_paused'))
  extra = {}
  if 'server_paused' in report:
    stopped = report['server_paused']['available_bytes']
    extra = {'server_delta_bytes': statistics.median(stopped) - statistics.median(quiet),
             'server_gain_lower_bound_bytes': min(stopped) - max(quiet)}
    quiet = stopped
  # Conservative observed gain over the entire sample range, not MemoryCurrent.
  return {**extra, 'shortfall_bytes': max(0, report['target_bytes'] - min(quiet)),
          'boot_delta_bytes': statistics.median(boot) - statistics.median(normal),
          'hud_xorg_delta_bytes': statistics.median(quiet) - statistics.median(boot),
          'gain_lower_bound_bytes': min(quiet) - max(normal),
          'target_observed': min(quiet) >= report['target_bytes']}


def stability_issue(values):
  # Two overlapping three-sample windows. Bound their union as well.
  tail = values[-4:]
  if max(tail) - min(tail) > MAX_SPREAD:
    return 'spread_over_4MiB'
  if all(a > b for a, b in zip(tail, tail[1:], strict=False)):
    return 'continuous_decline'
  return None


def stability(report, phase):
  pause = report[phase]
  history = pause.get('timeline', [])
  adaptive = report.get('profile') == SERVER_PROFILE
  limit = SETTLE_SAMPLES + (EXTRA_SAMPLES if adaptive else 0)
  if not SETTLE_SAMPLES <= len(history) <= limit:
    return 'sample_count'
  values = [row['available_bytes'] for row in history]
  if not all(type(n) is int and n >= MEMORY_FLOOR for n in values):
    return 'memory_floor'
  if values[-3:] != pause['available_bytes']:
    return 'tail_mismatch'
  if not adaptive:
    return 'spread_over_4MiB' if max(values[-3:]) - min(values[-3:]) > MAX_SPREAD else None
  times = [row['elapsed_ms'] for row in history]
  if any(type(t) is not int or t < 0 for t in times) or times != sorted(times):
    return 'invalid_timestamps'
  if times[-1] - times[SETTLE_SAMPLES - 1] > EXTRA_MS:
    return 'settle_timeout'
  return stability_issue(values)


def admission(report, pause_server):
  result = evaluate(report)
  phases = ('display_paused', 'server_paused') if pause_server else ('display_paused',)
  reasons = [f'{phase}:{issue}' for phase in phases if (issue := stability(report, phase))]
  result['settled'] = not reasons
  if pause_server:
    tail = report['server_paused']['timeline'][-4:]
    if tail:
      result['shortfall_bytes'] = max(0, report['target_bytes'] - min(r['available_bytes'] for r in tail))
      result['target_observed'] = result['shortfall_bytes'] == 0
  result['gain_confirmed'] = (result['gain_lower_bound_bytes'] > 0 and
                              (not pause_server or result['server_gain_lower_bound_bytes'] > 0))
  if not result['target_observed']:
    reasons.append(f"target_shortfall_bytes={result['shortfall_bytes']}")
  if not result['gain_confirmed']:
    reasons.append('gain_unconfirmed')
  result['admission_issues'] = reasons
  return result


def eligible(report, target, pause_server=False):
  if (report.get('identity') != identity() or report.get('mode') != 'measure'
      or report.get('state') != 'restored' or report.get('control_unchanged') is not True
      or report.get('profile') != (SERVER_PROFILE if pause_server else PROFILE) or report.get('target_bytes') != target
      or ('server_paused' in report) != pause_server):
    return False
  if pause_server and (report.get('listener_restored') is not True or report.get('listener_stopped') is not True
                       or report.get('network_unchanged') is not True):
    return False
  for key in ('before', 'boot_paused', 'display_paused', 'after') + (('server_paused',) if pause_server else ()):
    values = report[key]['available_bytes']
    if len(values) != 3 or not all(type(n) is int and n >= MEMORY_FLOOR for n in values):
      return False
  result = admission(report, pause_server)
  return result['settled'] and result['target_observed'] and result['gain_confirmed']


class Bench:
  def __init__(self, build, launcher_pid=None, pause_server=False):
    self.pause_server = pause_server
    self.paused = WITH_SERVER if pause_server else DISPLAY
    self.network = None
    self.server = None
    self.launcher_pid = launcher_pid
    self.build = build
    self.guard = CommaGuard('comma@192.168.100.127', str(ROOT / 'cache/nexo-ai-ssh/id_ed25519'), ROOT)
    self.last_beat = 0
    self.control = None
    self.checked_rows = None
    self.holding = False
    prefix = history(pause_server)
    self.proof = ROOT / 'cache' / (prefix + '-measure.json')
    self.path = ROOT / 'cache' / (prefix + '-build.json') if build else self.proof
    self.report = {'identity': identity(), 'profile': SERVER_PROFILE if pause_server else PROFILE,
                   'mode': 'build' if build else 'measure',
                   'physical_display_verified': False, 'production_activation_allowed': False}

  @property
  def last(self):
    return self.guard.last

  def operator(self):
    self.last_beat = heartbeat() or self.last_beat
    if not 0 <= time.monotonic_ns() - self.last_beat <= 7_000_000_000:
      raise RuntimeError('Operator heartbeat expired')

  def __call__(self):
    self.operator()
    return self.guard()

  def live_state(self):
    self.operator()
    if self.guard.live_state() is not True:
      return False
    self.operator()
    if self.control is not None:
      rows = units()
      self.checked_rows = rows
      if self.pause_server:
        if self.network != network_identity(rows, self.config):
          raise RuntimeError('USB-NCM or Wi-Fi continuity lost')
        if self.server is not None and retained(rows)[SERVER] != self.server:
          raise RuntimeError('Unexpected Jetlink restart')
      if (self.control != retained(rows, self.pause_server) or self.holding and not matches(rows, self.paused)
          or self.report['state'] == 'restored' and not matches(rows, ())):
        raise RuntimeError('Service continuity lost')
      if (ROOT / 'current').resolve() != self.release or (ROOT / 'updates/nexo-ncm.json').read_bytes() != self.config:
        raise RuntimeError('Installation changed during bench')
    return True

  def check(self):
    from openpilot.tools.jetson.nexo_n16_trt_trial import mem_available
    if self.live_state() is not True or mem_available() < MEMORY_FLOOR:
      raise RuntimeError('Live Offroad or memory reserve lost')

  def sample(self, name, paused):
    from openpilot.tools.jetson.nexo_n16_trt_trial import mem_available
    count = SETTLE_SAMPLES if paused else 3
    adaptive = self.pause_server and name in ('display_paused', 'server_paused')
    if adaptive:
      count += EXTRA_SAMPLES
    started = time.monotonic()
    timeline = []
    for index in range(count):
      self.check()
      rows = self.checked_rows
      if not matches(rows, paused):
        raise RuntimeError('Service state not confirmed: ' + name)
      if not paused:
        verify_topology(rows, self.pause_server)
      if self.pause_server and not listener_matches(int(rows[SERVER]['MainPID'])):
        raise RuntimeError('Unexpected TCP 5599 state or listener owner: ' + name)
      available = mem_available()
      if available < MEMORY_FLOOR:
        raise RuntimeError('Memory reserve lost')
      timeline.append({'elapsed_ms': round(1000 * (time.monotonic() - started)), 'available_bytes': available})
      if adaptive:
        timeline[-1]['host_bytes'] = meminfo_bytes(fields=TRACE_FIELDS)
        if len(timeline) >= SETTLE_SAMPLES:
          extra_ms = timeline[-1]['elapsed_ms'] - timeline[SETTLE_SAMPLES - 1]['elapsed_ms']
          issue = stability_issue([r['available_bytes'] for r in timeline])
          if not issue or extra_ms >= EXTRA_MS:
            break
          if len(timeline) == SETTLE_SAMPLES:
            print(f'{name}: {issue}, extending observation by up to {EXTRA_MS // 1000}s', flush=True)
      if index + 1 < count:
        time.sleep(1)
    values = [point['available_bytes'] for point in timeline[-3:]]
    self.report[name] = {'available_bytes': values, 'charges': {k: rows[k]['MemoryCurrent'] for k in self.paused},
                         'process_bytes': {'launcher': footprint(self.launcher_pid), 'supervisor': footprint(os.getpid())}}
    if self.pause_server:
      self.report[name].update(server_pid=int(rows[SERVER]['MainPID']), listener_present=SERVER not in paused)
    if paused:
      self.report[name].update(timeline=timeline, final_spread_bytes=max(values) - min(values),
                               change_since_first_bytes=statistics.median(values) - timeline[0]['available_bytes'])
    if adaptive:
      tail = [r['available_bytes'] for r in timeline[-4:]]
      start, end = timeline[0]['host_bytes'], timeline[-1]['host_bytes']
      self.report[name]['stability'] = {
        'extra_samples': len(timeline) - SETTLE_SAMPLES,
        'spread_bytes': max(tail) - min(tail), 'net_change_bytes': tail[-1] - tail[0],
        'host_delta_bytes': {key: end[key] - start[key] for key in end if key in start},
        'cause_confirmed': False,
      }
    if name in ('before', 'display_paused'):
      self.report[name]['retained_services'] = {
        unit: {'charge_bytes': rows[unit]['MemoryCurrent'], 'main_process_bytes': footprint(int(rows[unit]['MainPID']))}
        for unit in (SERVER, WIFI, NCM)}
    save_json(self.path, self.report)
    print(f'{name}: min MemAvailable {min(values) / 1024**2:.1f} MiB', flush=True)

  @contextmanager
  def window(self, target, release, config):
    self.release, self.config = release, config
    if self.build:
      if self.proof.is_symlink() or not self.proof.is_file():
        raise RuntimeError('Missing safe same-boot measurement. Run --measure first')
      proof = json.loads(self.proof.read_text())
      if not eligible(proof, target, self.pause_server):
        if proof.get('identity') != self.report['identity']:
          raise RuntimeError('Requires same-boot measurement on the current release')
        if proof.get('target_bytes') != target:
          raise RuntimeError('Memory target changed. Repeat measurement')
        if proof.get('state') != 'restored' or proof.get('control_unchanged') is not True:
          raise RuntimeError('Recovery or service continuity unconfirmed')
        if self.pause_server and not all(proof.get(k) is True for k in ('network_unchanged', 'listener_stopped', 'listener_restored')):
          raise RuntimeError('Network continuity or TCP 5599 recovery unconfirmed')
        if (proof.get('profile') != self.report['profile'] or proof.get('mode') != 'measure'
            or ('server_paused' in proof) != self.pause_server):
          raise RuntimeError('Measurement profile mismatch')
        issues = admission(proof, self.pause_server)['admission_issues']
        raise RuntimeError('Invalid measurement: ' + (', '.join(issues) or 'inconsistent samples'))
    self.report.update(target_bytes=target, state='baseline')
    initial = units()
    if self.pause_server:
      verify_server_config()
      self.network = network_identity(initial, config)
      self.server = retained(initial)[SERVER]
      self.report['wifi_links_observed'] = len(self.network[-1])
    self.control = retained(initial, self.pause_server)
    self.sample('before', ())
    self.check()
    current = units()
    verify_topology(current, self.pause_server)
    if not matches(current, ()):
      raise RuntimeError('Display baseline changed')
    privileged('/usr/bin/touch', ARM)
    completed = False
    try:
      self.report['state'] = 'restore_pending'
      save_json(self.path, self.report)
      self.check()
      privileged(CONTROL, 'stop', BOOT)
      self.sample('boot_paused', (BOOT,))
      self.check()
      verify_topology(units(), self.pause_server)
      privileged(CONTROL, 'stop', HUD, XORG)
      self.sample('display_paused', DISPLAY)
      if self.pause_server:
        self.check()
        verify_topology(self.checked_rows, True)
        verify_server_config()
        if not matches(self.checked_rows, DISPLAY) or not listener_matches(int(self.server[0])):
          raise RuntimeError('Jetlink baseline changed')
        self.server = None
        privileged(CONTROL, 'stop', SERVER, timeout=20)
        self.sample('server_paused', WITH_SERVER)
        self.report['listener_stopped'] = True
      self.report.update(admission(self.report, self.pause_server))
      save_json(self.path, self.report)
      self.holding = True
      if self.build and (not self.report['settled'] or not self.report['gain_confirmed'] or not self.report['target_observed']):
        raise RuntimeError('Live memory insufficient or unstable. No build: ' + ', '.join(self.report['admission_issues']))
      self.check()
      yield
      completed = True
    finally:
      # Recovery has no dependency on SSH, measurements or writable DATA.
      self.holding = False
      privileged(CONTROL, 'start', *self.paused, timeout=40)
      rows = restored_units(self.pause_server)
      self.report.update(state='aborted_restored', control_unchanged=self.control == retained(rows, self.pause_server))
      if self.pause_server:
        verify_server_config()
        self.server = retained(rows)[SERVER]
        self.report.update(listener_restored=True, network_unchanged=self.network == network_identity(rows, config))
      save_json(self.path, self.report)
      if completed:
        self.sample('after', ())
        self.report['state'] = 'restored'
        if not self.build:
          self.report['ready_for_build_check'] = eligible(self.report, target, self.pause_server)
        save_json(self.path, self.report)
      # No redundant start after releasing the shared update lock.
      privileged('/usr/bin/unlink', ARM)

  def run(self):
    from openpilot.tools.jetson.nexo_n16_trt_trial import readiness, trial
    if self.build:
      result = trial(self, on_progress=lambda line: print(line, flush=True), workspace_mib=256, optimization_level=3, split_builder=True, tactic_dram_mib=256,
                     whole_carrot_probe=True, no_compilation_cache=True, memory_wait_s=30,
                     reuse_checked_prepatch=True, lean_builder=True, lean_opt3=True, late_trim=True,
                     strip_refit=True, tactic_trace=True, driver_trace=True, headroom=True, display_window=self.window)
      self.report.update(trial_state=result['state'], trial_phase=result['phase'],
                         smoke_verified=result.get('whole_smoke_verified', False),
                         whole_comparison=result.get('whole_comparison'),
                         gpu_ms=result.get('input_copy_and_synchronized_engine_ms'),
                         error=result.get('error'))
      save_json(self.path, self.report)
      return result['state'] == 'passed'
    from openpilot.tools.jetson.nexo_n16_upstream_audit import check_tactic_trace
    release, config, _, _ = readiness(self)
    cache = ROOT / 'cache'
    with os.fdopen(os.open(cache / 'nexo-engine-preparation.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), 'r+b') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      target = check_tactic_trace(cache, driver_trace=True, headroom=True)['target_bytes']
      with self.window(target, release, config):
        pass
    return True


def summary(report):
  # Keep terminal output short. The full series stays in the per-mode receipt.
  out = {key: value for key, value in report.items() if key not in
         ('before', 'boot_paused', 'display_paused', 'server_paused', 'after', 'whole_comparison')}
  comparison = report.get('whole_comparison')
  if comparison:
    out['comparison'] = {key: comparison.get(key) for key in
                         ('frames_completed', 'stateful_140_frames_verified', 'failed_output_count')}
  for name in ('before', 'boot_paused', 'display_paused', 'server_paused', 'after'):
    if name in report:
      stage = report[name]
      out[name] = {'min_mib': round(min(stage['available_bytes']) / 2**20, 2),
                   'pss_mib': {role: round(values['Pss']/2**20, 2) if values.get('Pss') is not None else None
                               for role, values in stage['process_bytes'].items()}}
      if 'stability' in stage:
        out[name]['stability'] = stage['stability']
      if 'listener_present' in stage:
        out[name].update(server_pid=stage['server_pid'], listener_present=stage['listener_present'])
      if 'timeline' in stage:
        out[name]['ms_mib'] = [(r['elapsed_ms'], round(r['available_bytes']/2**20, 2)) for r in stage['timeline']]
  return out


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group(required=True)
  for option in ('measure', 'build', 'status'):
    mode.add_argument('--' + option, action='store_true')
  parser.add_argument('--confirm-disconnected', action='store_true')
  parser.add_argument('--pause-jetlink', action='store_true', help='Also interrupt Jetlink TCP 5599 on a detached bench')
  parser.add_argument('--inside', action='store_true', help=argparse.SUPPRESS)
  parser.add_argument('--launcher-pid', type=int, help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.status:
    current = units()
    reports = {}
    for name in ('measure', 'build'):
      path = ROOT / 'cache' / f'{history(args.pause_jetlink)}-{name}.json'
      if path.is_file() and not path.is_symlink():
        reports[name] = json.loads(path.read_text())
    now = identity()
    print(json.dumps({'current': now, 'running': matches(current, ()),
                      'measurement_current': reports.get('measure', {}).get('identity') == now,
                      'reports': reports}, indent=2))
    return 0
  if not args.confirm_disconnected:
    parser.error('Physically disconnect the vehicle before --confirm-disconnected')
  if not args.inside:
    return launch(args.build, args.pause_jetlink)
  if (Path.cwd() != (ROOT / 'current').resolve(strict=True)
      or not Path(__file__).resolve().is_relative_to(Path.cwd())):
    raise RuntimeError('Selected release changed before lock acquisition')
  if (not any(line.endswith('/system.slice/' + UNIT + '.service') for line in Path('/proc/self/cgroup').read_text().splitlines())
      or Path(ARM).exists() or not Path(ARM).parent.is_dir() or os.geteuid() == 0):
    raise RuntimeError('Requires fresh isolated systemd bench')
  os.set_blocking(0, False)
  bench = Bench(args.build, args.launcher_pid, args.pause_jetlink)
  ok = bench.run()
  print(json.dumps(summary(bench.report)))
  return 0 if ok else 1


if __name__ == '__main__':
  raise SystemExit(main())
