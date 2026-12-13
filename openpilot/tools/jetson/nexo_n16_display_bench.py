"""Explicit, detached-vehicle N16 bench. No persistent unit or boot changes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

from openpilot.tools.jetson.comma_research_audit import pss_snapshot
from openpilot.tools.jetson.nexo_n16_build_environment import SERVICES
from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
from openpilot.tools.jetson.nexo_n16_memory_admission import RUNTIME_FLOOR as MEMORY_FLOOR
from openpilot.tools.jetson.nexo_n16_upstream_audit import ROOT
from openpilot.tools.jetson.ssh_preflight import CommaGuard

SERVER, HUD, BOOT, XORG, WIFI, NCM = SERVICES
DISPLAY = (XORG, BOOT, HUD)
UNIT = 'nexo-n16-display-bench'
PROFILE = 'lean-relay-v1'
HISTORY = 'nexo-n16-display-lean'
SETTLE_SAMPLES = 7
MAX_SPREAD = 4 * 1024**2
ARM = '/run/' + UNIT + '/armed'
MODULE = 'openpilot.tools.jetson.nexo_n16_display_bench'
CONTROL = '/usr/bin/systemctl'
PROPAGATES = ('RequiredBy', 'RequisiteOf', 'BoundBy', 'ConsistsOf', 'PropagatesStopTo')
FIELDS = ('Id', 'LoadState', 'ActiveState', 'SubState', 'MainPID', 'NRestarts', 'Requires', 'After',
          'UnitFileState', 'MemoryCurrent', 'Job', *PROPAGATES)
RECOVERY = f"/bin/sh -c 'if test -f {ARM}; then exec {CONTROL} start {' '.join(DISPLAY)}; fi'"


def footprint(pid):
  if not pid:
    return {}
  snap = pss_snapshot(pid)
  return {k: snap.get(k + '_bytes') for k in ('Rss', 'Pss', 'Private_Dirty')}


def transient(build):
  # No caller-supplied command, unit, path, model or SSH target. Only the lock and
  # recovery belong to root. Never execute Python from the DATA partition as root.
  return ['sudo', '-n', '/usr/bin/systemd-run', '--collect', '--wait', '--pipe', '--unit=' + UNIT,
          '--property=Type=exec', '--property=KillMode=control-group', '--property=TimeoutStopSec=60',
          '--property=RuntimeMaxSec=' + ('4920' if build else '300'),
          '--property=RuntimeDirectory=' + UNIT, '--property=ExecStopPost=' + RECOVERY,
          '--working-directory=' + str(ROOT / 'current'),
          '/usr/bin/flock', '-n', '/run/carrot-jetlink-update.lock', '/usr/sbin/runuser', '-u', 'jetlink', '--',
          str(ROOT / 'venv/bin/python'), '-B', '-m', MODULE, '--inside', '--confirm-disconnected',
          '--launcher-pid', str(os.getpid()), '--build' if build else '--measure']


def launch(build):
  # With ssh -T the launcher loses its parent or pipe on disconnect. The
  # system service owns recovery even if the launcher or worker is killed.
  parent = os.getppid()
  script = Path(__file__).with_name('nexo_n16_heartbeat.py').resolve(strict=True)
  print('launcher before exec (bytes)', footprint(os.getpid()), flush=True)
  with subprocess.Popen(transient(build), stdin=subprocess.PIPE, bufsize=0) as service:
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


def verify_topology(rows):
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


def retained(rows):
  return {name: (rows[name]['MainPID'], rows[name]['NRestarts']) for name in (SERVER, WIFI, NCM)}


def identity():
  commit = (ROOT / 'current/SOURCE_COMMIT').read_text().strip()
  if not re.fullmatch('[a-f0-9]{40}', commit):
    raise RuntimeError('Invalid installed commit')
  return {'commit': commit, 'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def privileged(*cmd, timeout=5):
  subprocess.run(['sudo', '-n', *cmd], check=True, timeout=timeout, stdin=subprocess.DEVNULL)


def evaluate(report):
  normal, boot, quiet = (report[k]['available_bytes'] for k in ('before', 'boot_paused', 'display_paused'))
  # Conservative observed gain over the entire sample range, not MemoryCurrent.
  return {'shortfall_bytes': max(0, report['target_bytes'] - min(quiet)),
          'boot_delta_bytes': statistics.median(boot) - statistics.median(normal),
          'hud_xorg_delta_bytes': statistics.median(quiet) - statistics.median(boot),
          'gain_lower_bound_bytes': min(quiet) - max(normal),
          'target_observed': min(quiet) >= report['target_bytes']}


def settled(report):
  # Fixed final window. No best-of selection or credit for group charges.
  pause = report['display_paused']
  history = pause.get('timeline', [])
  if len(history) != SETTLE_SAMPLES:
    return False
  values = [row['available_bytes'] for row in history]
  return (all(type(n) is int and n >= MEMORY_FLOOR for n in values)
          and values[-3:] == pause['available_bytes']
          and max(values[-3:]) - min(values[-3:]) <= MAX_SPREAD)


def eligible(report, target):
  if (report.get('identity') != identity() or report.get('mode') != 'measure'
      or report.get('state') != 'restored' or report.get('control_unchanged') is not True
      or report.get('profile') != PROFILE or report.get('target_bytes') != target):
    return False
  for key in ('before', 'boot_paused', 'display_paused', 'after'):
    values = report[key]['available_bytes']
    if len(values) != 3 or not all(type(n) is int and n >= MEMORY_FLOOR for n in values):
      return False
  result = evaluate(report)
  return settled(report) and result['target_observed'] and result['gain_lower_bound_bytes'] > 0


class Bench:
  def __init__(self, build, launcher_pid=None):
    self.launcher_pid = launcher_pid
    self.build = build
    self.guard = CommaGuard('comma@192.168.100.127', str(ROOT / 'cache/nexo-ai-ssh/id_ed25519'), ROOT)
    self.last_beat = 0
    self.control = None
    self.checked_rows = None
    self.holding = False
    self.proof = ROOT / 'cache' / (HISTORY + '-measure.json')
    self.path = ROOT / 'cache' / (HISTORY + '-build.json') if build else self.proof
    self.report = {'identity': identity(), 'profile': PROFILE, 'mode': 'build' if build else 'measure',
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
      if (self.control != retained(rows) or self.holding and not matches(rows, DISPLAY)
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
    started = time.monotonic()
    timeline = []
    for index in range(count):
      self.check()
      rows = self.checked_rows
      if not matches(rows, paused):
        raise RuntimeError('Service state not confirmed: ' + name)
      if not paused:
        verify_topology(rows)
      available = mem_available()
      if available < MEMORY_FLOOR:
        raise RuntimeError('Memory reserve lost')
      timeline.append({'elapsed_ms': round(1000 * (time.monotonic() - started)), 'available_bytes': available})
      if index + 1 < count:
        time.sleep(1)
    values = [point['available_bytes'] for point in timeline[-3:]]
    self.report[name] = {'available_bytes': values, 'charges': {k: rows[k]['MemoryCurrent'] for k in DISPLAY},
                         'process_bytes': {'launcher': footprint(self.launcher_pid), 'supervisor': footprint(os.getpid())}}
    if paused:
      self.report[name].update(timeline=timeline, final_spread_bytes=max(values) - min(values),
                               change_since_first_bytes=statistics.median(values) - timeline[0]['available_bytes'])
    if name in ('before', 'display_paused'):
      self.report[name]['retained_services'] = {
        unit: {'charge_bytes': rows[unit]['MemoryCurrent'], 'main_process_bytes': footprint(int(rows[unit]['MainPID']))}
        for unit in (SERVER, WIFI, NCM)}
    save_json(self.path, self.report)
    print(f'{name}: min MemAvailable {min(values) / 1024**2:.1f} MiB', flush=True)

  @contextmanager
  def window(self, target, release, config):
    self.release, self.config = release, config
    if self.build and (self.proof.is_symlink() or not self.proof.is_file() or not eligible(json.loads(self.proof.read_text()), target)):
      raise RuntimeError('Requires same-boot measured headroom and confirmed recovery')
    self.report.update(target_bytes=target, state='baseline')
    self.control = retained(units())
    self.sample('before', ())
    self.check()
    current = units()
    verify_topology(current)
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
      verify_topology(units())
      privileged(CONTROL, 'stop', HUD, XORG)
      self.sample('display_paused', DISPLAY)
      self.report.update(evaluate(self.report), settled=settled(self.report))
      save_json(self.path, self.report)
      self.holding = True
      if self.build and (not self.report['settled'] or self.report['gain_lower_bound_bytes'] <= 0 or not self.report['target_observed']):
        raise RuntimeError('Measured display gain or memory insufficient. No build')
      self.check()
      yield
      completed = True
    finally:
      # Recovery has no dependency on SSH, measurements or writable DATA.
      self.holding = False
      privileged(CONTROL, 'start', *DISPLAY, timeout=40)
      rows = units()
      if not matches(rows, ()):
        raise RuntimeError('Recovery unconfirmed. Armed systemd fallback')
      self.report.update(state='aborted_restored', control_unchanged=self.control == retained(rows))
      save_json(self.path, self.report)
      if completed:
        self.sample('after', ())
        self.report['state'] = 'restored'
        if not self.build:
          self.report['ready_for_build_check'] = eligible(self.report, target)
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
         ('before', 'boot_paused', 'display_paused', 'after', 'whole_comparison')}
  comparison = report.get('whole_comparison')
  if comparison:
    out['comparison'] = {key: comparison.get(key) for key in
                         ('frames_completed', 'stateful_140_frames_verified', 'failed_output_count')}
  for name in ('before', 'boot_paused', 'display_paused', 'after'):
    if name in report:
      stage = report[name]
      out[name] = {'min_mib': round(min(stage['available_bytes']) / 2**20, 2),
                   'pss_mib': {role: round(values['Pss']/2**20, 2) if values.get('Pss') is not None else None
                               for role, values in stage['process_bytes'].items()}}
      if 'timeline' in stage:
        out[name]['ms_mib'] = [(r['elapsed_ms'], round(r['available_bytes']/2**20, 2)) for r in stage['timeline']]
  return out


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group(required=True)
  for option in ('measure', 'build', 'status'):
    mode.add_argument('--' + option, action='store_true')
  parser.add_argument('--confirm-disconnected', action='store_true')
  parser.add_argument('--inside', action='store_true', help=argparse.SUPPRESS)
  parser.add_argument('--launcher-pid', type=int, help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.status:
    current = units()
    reports = {}
    for name in ('measure', 'build'):
      path = ROOT / 'cache' / f'{HISTORY}-{name}.json'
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
    return launch(args.build)
  if (Path.cwd() != (ROOT / 'current').resolve(strict=True)
      or not Path(__file__).resolve().is_relative_to(Path.cwd())):
    raise RuntimeError('Selected release changed before lock acquisition')
  if (not any(line.endswith('/system.slice/' + UNIT + '.service') for line in Path('/proc/self/cgroup').read_text().splitlines())
      or Path(ARM).exists() or not Path(ARM).parent.is_dir() or os.geteuid() == 0):
    raise RuntimeError('Requires fresh isolated systemd bench')
  os.set_blocking(0, False)
  bench = Bench(args.build, args.launcher_pid)
  ok = bench.run()
  print(json.dumps(summary(bench.report)))
  return 0 if ok else 1


if __name__ == '__main__':
  raise SystemExit(main())
