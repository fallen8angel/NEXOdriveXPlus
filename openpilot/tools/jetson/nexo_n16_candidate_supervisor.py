"""Explicit private single-candidate N16 research; never loads an engine.

Use the existing authenticated CommaGuard, protected DATA, shared engine
lock and reserve thresholds. No service, CAN, HUD, DM or production-cache
changes. Do not run on a connected vehicle. CPU tests are not hardware
acceptance. No automatic scheduling or retry.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import threading
import time
import tempfile

from openpilot.tools.jetson import nexo_n16_candidate_cache as study_cache
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR, MAX_WAIT_S, snapshot
from openpilot.tools.jetson.nexo_n16_diagnostics import meminfo_bytes, save_json

POLL_S = 0.2
GUARD_INTERVAL_S = 3
GUARD_LEASE_S = 8
PHASE_TIMEOUT_S = 180
DISK_MIN = 4 << 30
DISK_FLOOR = 1536 << 20
MAX_BASELINE_DIFFERENCE = 32 << 20
WARM_STABLE_SAMPLES = 3
PAIR_REPORT = 'last-candidate-pair.json'


def available():
  sample = meminfo_bytes()
  free, total = sample.get('MemAvailable_bytes'), sample.get('MemTotal_bytes')
  if type(free) is not int or type(total) is not int or not 0 < free <= total:
    raise RuntimeError('Missing valid host memory sample')
  return free


def wait_for_warm_headroom(lease_ok, unchanged, disk_ok, baseline, *,
                           read=snapshot, clock=time.monotonic, sleep=time.sleep, on_progress=None):
  """Bounded natural recovery; never reclaim RAM or relax comparability."""
  if type(baseline) is not int or baseline < START_MIN:
    raise ValueError('Invalid cold memory baseline')
  started = clock()
  deadline = started + MAX_WAIT_S
  first = last = {}
  low = high = None
  count = stable = longest_stable = 0
  next_progress = started
  while True:
    if lease_ok() is not True:
      status = 'blocked_offroad_guard'
      break
    if unchanged() is not True:
      status = 'blocked_installation_changed'
      break
    if disk_ok() is not True:
      status = 'blocked_disk_reserve'
      break
    value = read()
    last = value if isinstance(value, dict) else {}
    if count == 0:
      first = last
    current, total = last.get('MemAvailable_bytes'), last.get('MemTotal_bytes')
    if (type(current) is not int or type(total) is not int
        or not 0 < current <= total):
      status = 'blocked_memory_sample_invalid'
      break
    count += 1
    low = current if low is None else min(low, current)
    high = current if high is None else max(high, current)
    if current < RUNTIME_FLOOR:
      status = 'blocked_memory_runtime_floor'
      break
    matched = current >= START_MIN and abs(current - baseline) <= MAX_BASELINE_DIFFERENCE
    stable = stable + 1 if matched else 0
    longest_stable = max(longest_stable, stable)
    now = clock()
    if on_progress is not None and now >= next_progress:
      on_progress(f'N16 warm recovery: {now-started:.1f}s/{MAX_WAIT_S}s, '
                  f'available={current / 1024**2:.1f} MiB, '
                  f'cold_delta={(current-baseline) / 1024**2:+.1f} MiB, '
                  f'stable={stable}/{WARM_STABLE_SAMPLES}')
      next_progress = now + 10
    if stable >= WARM_STABLE_SAMPLES and now < deadline:
      status = 'warm_headroom_observed'
      break
    if now >= deadline:
      status = ('blocked_memory_start_reserve' if current < START_MIN else
                'blocked_memory_unstable' if matched else 'blocked_memory_baseline_mismatch')
      break
    sleep(min(POLL_S, deadline - now))
  current = last.get('MemAvailable_bytes')
  return {'status': status, 'wait_budget_s': MAX_WAIT_S,
          'elapsed_s': round(max(0.0, clock()-started), 3), 'samples': count,
          'first_sample': first, 'last_sample': last,
          'minimum_available_bytes': low, 'maximum_available_bytes': high,
          'cold_initial_available_bytes': baseline,
          'last_delta_bytes': current-baseline if type(current) is int else None,
          'start_reserve_bytes': START_MIN, 'runtime_floor_bytes': RUNTIME_FLOOR,
          'maximum_baseline_difference_bytes': MAX_BASELINE_DIFFERENCE,
          'stable_samples_required': WARM_STABLE_SAMPLES,
          'longest_stable_samples': longest_stable,
          'services_changed': False, 'cache_dropped': False, 'swap_changed': False,
          'retry_automatically': False}


class GuardLease:
  """Refresh SSH independently of memory polling; a stalled check expires."""
  def __init__(self, check):
    self.check = check
    self.stop = threading.Event()
    self.deadline = 0.0
    self.failure = False
    self.thread = None

  def start(self):
    if self.check() is not True:
      raise RuntimeError('Verified Offroad guard denied')
    self.deadline = time.monotonic() + GUARD_LEASE_S
    self.thread = threading.Thread(target=self.refresh, daemon=True)
    self.thread.start()

  def refresh(self):
    while not self.stop.wait(GUARD_INTERVAL_S):
      try:
        if self.check() is not True:
          raise RuntimeError('Offroad guard denied')
        if self.stop.is_set() or time.monotonic() >= self.deadline:
          self.failure = True
          return
        self.deadline = time.monotonic() + GUARD_LEASE_S
      except Exception:
        self.failure = True
        return

  def allowed(self):
    return not self.failure and not self.stop.is_set() and time.monotonic() < self.deadline

  def close(self):
    self.stop.set()
    if self.thread is not None:
      self.thread.join(timeout=GUARD_LEASE_S)
    return self.thread is None or not self.thread.is_alive()


def child_session(parent):
  """Terminate the isolated worker if its local supervisor disappears."""
  os.setsid()
  libc = ctypes.CDLL(None, use_errno=True)
  if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
    raise RuntimeError('Worker parent-death protection unavailable')


def stop_child(child):
  if child.pid is None:
    return
  if child.is_alive():
    try:
      if os.getpgid(child.pid) == child.pid:
        os.killpg(child.pid, signal.SIGKILL)
      else:
        child.kill()
    except ProcessLookupError:
      pass
  child.join(timeout=8)
  if child.is_alive():
    raise RuntimeError('Private worker cleanup not confirmed')


def supervise(child, check, sample, disk_ok, expected, mode, *, clock=time.monotonic,
              sleep=time.sleep, timeout=PHASE_TIMEOUT_S, baseline=None):
  """Monitor outside the blocking native TensorRT call; fail closed."""
  if check() is not True or disk_ok() is not True:
    raise RuntimeError('Candidate entry guard denied')
  initial = sample()
  if type(initial) is not int or initial < START_MIN:
    raise RuntimeError('Candidate entry below existing 6.5 GiB reserve')
  if baseline is not None and abs(initial - baseline) > MAX_BASELINE_DIFFERENCE:
    raise RuntimeError('Cold/warm initial RAM differs by more than 32 MiB')
  started = clock()
  minimum, count = initial, 1
  try:
    child.start()
    while True:
      current = sample()
      if type(current) is not int or current < RUNTIME_FLOOR:
        raise RuntimeError('Candidate memory below existing 2 GiB reserve')
      minimum, count = min(minimum, current), count + 1
      if check() is not True or disk_ok() is not True:
        raise RuntimeError('Candidate Offroad, installation or disk guard lost')
      if clock() - started >= timeout:
        raise TimeoutError('Private candidate phase deadline reached')
      if not child.is_alive():
        child.join()
        if child.exitcode != 0:
          raise RuntimeError('Private candidate worker failed')
        return {'binding': expected, 'mode': mode, 'complete': True, 'guard_passed': True,
                'samples': count, 'initial_available_bytes': initial,
                'minimum_available_bytes': minimum,
                'elapsed_ms': max(1, round((clock() - started) * 1000))}
      sleep(POLL_S)
  finally:
    stop_child(child)


def worker(parent, release, directory, pin, index, stage, output, runtime, permission, seed_path, seed):
  child_session(parent)
  os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
  os.nice(5)
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor, _vendor_builder
  from openpilot.tools.jetson.carrot_external_plan import runtime_identity
  verify_whole_vendor(release)
  vendor = _vendor_builder(release)
  actual = runtime_identity()
  # Runtime probing is separate from the full graph and cannot authorize
  # a build before the parent grants its independently monitored phase.
  if permission.is_set() is not True:
    raise RuntimeError('Supervisor permission missing')
  expected = actual if runtime is None else runtime
  study = study_cache.prepare(directory, pin, index, expected)
  def allowed():
    return permission.is_set() and os.getppid() == parent
  result = study_cache.build_private_candidate(vendor, directory, study, stage,
    guard=allowed, sample=meminfo_bytes, runtime=lambda: actual, seed_path=seed_path, seed=seed)
  save_json(output, {'study': study, 'result': result})


def read_private_result(path):
  if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 256 << 10:
    raise RuntimeError('Missing bounded private worker receipt')
  with path.open('rb') as stream:
    raw = stream.read((256 << 10) + 1)
  if len(raw) > 256 << 10:
    raise RuntimeError('Oversized private worker receipt')
  return json.loads(raw)


def research_paths(data, root, folder):
  """Keep inputs/scratch outside runtime; use protected SSD, not tmpfs."""
  base = data / 'nexo-n16-candidate-research'
  if data.is_symlink() or base.is_symlink():
    raise ValueError('Unsafe research path')
  if not base.exists():
    raise RuntimeError('Private research DATA not provisioned; verify the protected display-only installer')
  if (not base.is_dir() or base.stat().st_dev != root.stat().st_dev
      or stat.S_IMODE(base.stat().st_mode) != 0o700
      or base.stat().st_uid != os.getuid() or base.stat().st_gid != os.getgid()):
    raise ValueError('Private research directory on protected DATA required')
  directory = base / folder
  if (directory.is_symlink() or not directory.is_dir() or directory.stat().st_dev != base.stat().st_dev
      or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077):
    raise ValueError('Private candidate inventory directory required')
  return base, directory


def run_pair(guard, root, data, folder, pin, index, *, confirm_disconnected=False):
  """One selected candidate; all temporary graphs/plans/cache bytes removed."""
  import re
  from openpilot.tools.jetson.carrot_external_stage import protected_data
  from openpilot.tools.jetson.nexo_n16_trt_trial import verify_whole_vendor
  if confirm_disconnected is not True:
    raise ValueError('Explicit physically disconnected bench confirmation required')
  if not re.fullmatch(r'input-[A-Za-z0-9_-]{1,60}', folder):
    raise ValueError('Select a private input-* candidate directory')
  if guard() is not True:
    raise RuntimeError('Verified Offroad and external AI OFF required')
  protected_data(root)
  release = (root / 'current').resolve(strict=True)
  verify_whole_vendor(release)
  config_path = root / 'updates/nexo-ncm.json'
  config = config_path.read_bytes()
  value = json.loads(config)
  if value.get('display_only') is not True or value.get('transport') != 'ncm-tcp':
    raise RuntimeError('Display-only NCM configuration required')
  cache = root / 'cache'
  if cache.is_symlink() or cache.stat().st_dev != root.stat().st_dev:
    raise ValueError('Unsafe DATA cache')
  fd = os.open(cache / 'nexo-engine-preparation.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
  with os.fdopen(fd, 'r+b') as lock:
    if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
      raise ValueError('Unsafe shared lock')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base, directory = research_paths(data, root, folder)
    report, _ = study_cache.read_inventory(directory, pin)
    if type(index) is not int or sum(row['index'] == index for row in report['candidates']) != 1:
      raise ValueError('Select one reviewed candidate index')
    def unchanged():
      return (root / 'current').resolve() == release and config_path.read_bytes() == config
    def disk_ok():
      return shutil.disk_usage(base).free >= DISK_FLOOR
    if shutil.disk_usage(base).free < DISK_MIN or available() < START_MIN:
      raise RuntimeError('Initial memory/disk reserve not satisfied')
    # The actual runtime is discovered in the cold worker, not imported in
    # the supervisor. Cold monitor binding is completed from that receipt.
    live = getattr(guard, 'live_state', guard)
    lease = GuardLease(lambda: unchanged() and live() is True)
    ctx = multiprocessing.get_context('spawn')
    report_path = base / PAIR_REPORT
    result = {'state': 'in_progress', 'phase': 'initial_guard', 'candidate_index': index,
              'input': folder, 'inventory_sha256': pin,
              'production_activation_allowed': False, 'vehicle_control_enabled': False,
              'full_build_memory_savings_proven': False, 'gpu_parity_verified': False,
              'retry_automatically': False, 'private_report': str(report_path)}
    try:
      lease.start()
      result['phase'] = 'cold_build'
      save_json(report_path, result)
      with tempfile.TemporaryDirectory(prefix='pair-', dir=base) as tmp:
        work = Path(tmp)
        records, monitors = {}, {}
        for mode in ('cold', 'warm'):
          if mode == 'warm':
            result['phase'] = 'warm_recovery'
            save_json(report_path, result)
            recovery = wait_for_warm_headroom(lease.allowed, unchanged, disk_ok,
                monitors['cold']['initial_available_bytes'],
                on_progress=lambda message: print(message, file=sys.stderr, flush=True))
            result['warm_recovery'] = recovery
            if recovery['status'] != 'warm_headroom_observed':
              result['failure_code'] = recovery['status']
              raise RuntimeError('Warm phase comparable headroom not observed: ' + recovery['status'])
          result['phase'] = mode + '_build'
          seed = records['cold']['output_seed'] if mode == 'warm' else None
          runtime = study['runtime'] if mode == 'warm' else None
          permission = ctx.Event()
          permission.set()
          output = work / (mode + '.json')
          child = ctx.Process(target=worker, args=(os.getpid(), release, directory, pin, index,
              work / mode, output, runtime, permission, work / 'cold' / study_cache.NAME if seed else None, seed))
          try:
            monitor = supervise(child, lambda: lease.allowed() and unchanged(), available, disk_ok,
                None, mode, baseline=monitors['cold']['initial_available_bytes'] if mode == 'warm' else None)
          finally:
            permission.clear()
          receipt = read_private_result(output)
          checked = study_cache.prepare(directory, pin, index, receipt['study']['runtime'])
          if receipt['study'] != checked or (mode == 'warm' and checked != study):
            raise ValueError('Worker study identity differs')
          study = checked
          monitor['binding'] = study_cache.binding(study)
          record = receipt['result']
          if (record.get('binding') != monitor['binding'] or record.get('mode') != mode
              or record.get('candidate_build_completed') is not True or record.get('accepted') is not True
              or record.get('production_activation_allowed') is not False):
            raise ValueError('Incomplete candidate build evidence')
          study_cache.validate_seed(study, record.get('output_seed'))
          records[mode], monitors[mode] = record, monitor
          # Metadata only; the temporary directory still owns all cache/plan bytes.
          result.update(study=study, monitors=dict(monitors))
          result[mode] = record
          result['phase'] = mode + '_complete'
          save_json(report_path, result)
        result['phase'] = 'comparison'
        comparison = study_cache.compare_pair(study, records['cold'], records['warm'],
                                               monitors['cold'], monitors['warm'])
        result.update(state='candidate_cache_pair_complete', comparison=comparison)
    except Exception as error:
      result.update(state='failed', error=f'{type(error).__name__}: {error}'[:600])
      result.setdefault('failure_code', result['phase'] + '_failed')
    finally:
      lease_valid = lease.allowed()
      stopped = lease.close()
    if result['state'] == 'candidate_cache_pair_complete':
      result['phase'] = 'final_guard'
      try:
        if not (lease_valid and stopped and unchanged() and live() is True
                and available() >= RUNTIME_FLOOR and disk_ok()):
          raise RuntimeError('Final live guard or resource check failed')
        result['phase'] = 'complete'
      except Exception as error:
        result.update(state='failed', failure_code='final_guard_failed',
                      error=f'{type(error).__name__}: {error}'[:600])
        result.pop('comparison', None)
    try:
      save_json(report_path, result)
    except (OSError, ValueError) as error:
      result.update(state='failed', report_persistence_failed=True,
                    report_error=f'{type(error).__name__}: {error}'[:600])
      result.setdefault('failure_code', 'report_persistence_failed')
      result.pop('comparison', None)
    return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--comma-ssh', required=True)
  parser.add_argument('--identity-file')
  parser.add_argument('--input', required=True, help='Private input-* directory on protected DATA')
  parser.add_argument('--inventory-sha256', required=True)
  parser.add_argument('--index', required=True, type=int)
  parser.add_argument('--confirm-disconnected', action='store_true')
  args = parser.parse_args()
  from openpilot.tools.jetson.protected_install import ROOT, DATA
  from openpilot.tools.jetson.ssh_preflight import CommaGuard
  def interrupt(signum, _frame):
    raise InterruptedError(f'Private candidate supervisor interrupted: {signum}')
  previous = signal.signal(signal.SIGTERM, interrupt)
  try:
    result = run_pair(CommaGuard(args.comma_ssh, args.identity_file, ROOT), ROOT, DATA,
                      args.input, args.inventory_sha256, args.index, confirm_disconnected=args.confirm_disconnected)
  finally:
    signal.signal(signal.SIGTERM, previous)
  print(json.dumps(result, ensure_ascii=False, indent=2))
  return 0 if result['state'] == 'candidate_cache_pair_complete' else 1


if __name__ == '__main__':
  raise SystemExit(main())
